use super::number::{self, Exact};
use bebop_bemu::ball::blink::{
    bank_lines, bank_row_bytes, is_shared_vbank, rs1_b0, rs1_b1, rs1_b2, rs1_iter, rs1_update,
};
use bebop_bemu::ExecContext;

const B0: u64 = 0x3ff;
const B1: u64 = B0 << 10;
const B2: u64 = 0x1ff << 20;
const ITER: u64 = ((1u64 << 33) - 1) << 30;
const UPDATE: u64 = 1 << 63;

#[derive(Default)]
pub(super) struct Cube {
    pub acc: [u16; 16],
    pub initialized: bool,
    pub q: [[u16; 32]; 4],
    pub emax: [u8; 4],
    pub collected: usize,
}

impl Cube {
    pub fn append(&mut self) {
        assert!(self.collected < 8, "cube: Q is full");
        for row in 0..4 {
            self.q[row][4 * self.collected..4 * self.collected + 4]
                .copy_from_slice(&self.acc[row * 4..row * 4 + 4]);
            for value in &self.acc[row * 4..row * 4 + 4] {
                self.emax[row] = self.emax[row].max(((value >> 10) & 31) as u8);
            }
        }
        self.collected += 1;
    }

    pub fn quantized(&self, fp4: bool) -> (Vec<u8>, [u8; 4]) {
        assert_eq!(
            self.collected, 8,
            "cube: QUANTIZE requires eight collected tiles"
        );
        let mut elements = Vec::new();
        let mut scales = [0; 4];
        for ((row, emax), scale) in self.q.iter().zip(self.emax).zip(&mut scales) {
            let (codes, code) = number::quantize(row, emax, fp4);
            elements.extend(codes);
            *scale = code;
        }
        (elements, scales)
    }

    pub fn consume(&mut self) {
        self.collected = 0;
        self.emax.fill(0);
    }
}

fn reserved(xs1: u64, xs2: u64, allowed: u64, bits: u32) {
    assert_eq!(xs1 & !allowed, 0, "cube: reserved rs1 fields");
    assert_eq!(xs2 >> bits, 0, "cube: reserved rs2 fields");
}

fn window(row: usize, rows: usize) {
    assert!(
        rows > 0 && row < bank_lines() && rows <= bank_lines() - row,
        "cube: bank window exceeds capacity"
    );
}

fn group(ctx: &ExecContext, bank: u64, group: usize) -> usize {
    assert!(!is_shared_vbank(bank), "cube: invalid private vbank");
    assert!(group < 256, "cube: group exceeds encoding");
    let config = ctx.config(bank);
    assert!(
        config.allocated && (group as u64) < config.cols,
        "cube: unallocated vbank/group"
    );
    ctx.physical_bank(bank, group as u64)
}

pub(super) fn execute(mnemonic: &str, xs1: u64, xs2: u64, ctx: &mut ExecContext) -> u64 {
    assert_eq!(bank_row_bytes(), 16, "cube: requires 128-bit rows");
    assert!(
        (2..=65536).contains(&bank_lines()),
        "cube: unsupported bank geometry"
    );
    let state = ctx.state::<Cube>();
    let mut state = state.lock().unwrap();
    match mnemonic {
        "CLEAR_PE" => {
            assert_eq!(xs1 | xs2, 0, "cube: CLEAR_PE has no operands");
            state.acc.fill(0);
            state.initialized = true;
        }
        "LOAD_PE" => {
            reserved(xs1, xs2, B0, 24);
            let row = (xs2 & 0xffff) as usize;
            window(row, 2);
            let source = group(ctx, rs1_b0(xs1), ((xs2 >> 16) & 255) as usize);
            let mut values = [0; 16];
            for (index, bits) in values.iter_mut().enumerate() {
                let offset = row * 16 + index * 2;
                *bits =
                    u16::from_le_bytes(ctx.banks[source][offset..offset + 2].try_into().unwrap());
                number::finite(*bits);
            }
            state.acc = values;
            state.initialized = true;
        }
        "MXMM" => {
            reserved(xs1, xs2, B0 | B1 | B2 | ITER | UPDATE, 26);
            assert!(rs1_update(xs1), "cube: MXMM requires UPDATE_WR");
            let (a, b, d) = (rs1_b0(xs1), rs1_b1(xs1), rs1_b2(xs1));
            assert!(a != b && a != d && b != d, "cube: A/B/D vbanks must differ");
            let fp4 = xs2 & (1 << 24) != 0;
            let append = xs2 & (1 << 25) != 0;
            let blocks = usize::try_from(rs1_iter(xs1)).expect("cube: block count");
            assert!(
                blocks > 0 && (!fp4 || blocks % 2 == 0),
                "cube: positive block count and complete FP4 pairs required"
            );
            let d_row = (xs2 & 0xffff) as usize;
            let rows = if fp4 { blocks / 2 } else { blocks };
            window(0, rows);
            window(0, blocks.div_ceil(4));
            window(d_row, 2);
            let pa: [usize; 9] = std::array::from_fn(|g| group(ctx, a, g));
            let pb: [usize; 9] = std::array::from_fn(|g| group(ctx, b, g));
            assert_eq!(ctx.config(a).cols, 9, "cube: A requires nine groups");
            assert_eq!(ctx.config(b).cols, 9, "cube: B requires nine groups");
            let unique: std::collections::BTreeSet<_> = pa.iter().chain(&pb).collect();
            assert_eq!(
                unique.len(),
                18,
                "cube: input groups must occupy distinct physical banks"
            );
            let pd = group(ctx, d, ((xs2 >> 16) & 255) as usize);
            assert!(state.initialized, "cube: ACC requires CLEAR_PE or LOAD_PE");
            for physical in [pa[8], pb[8]] {
                assert!(
                    ctx.banks[physical][..blocks * 4]
                        .iter()
                        .all(|code| *code != 255),
                    "cube: E8M0 NaN input"
                );
            }
            assert!(!append || state.collected < 8, "cube: Q is full");
            let step = if fp4 { 2 } else { 1 };
            for first in (0..blocks).step_by(step) {
                for i in 0..4 {
                    for j in 0..4 {
                        let mut sum = Exact::default();
                        for block in first..first + step {
                            let mut dot = 0i64;
                            for e in 0..32 {
                                let (av, bv) = if fp4 {
                                    let offset_a = block / 2 * 16 + e / 2;
                                    let offset_b = offset_a;
                                    let ac =
                                        ctx.banks[pa[2 * i + block % 2]][offset_a] >> (4 * (e % 2));
                                    let bc =
                                        ctx.banks[pb[2 * j + block % 2]][offset_b] >> (4 * (e % 2));
                                    (number::fp4(ac & 15), number::fp4(bc & 15))
                                } else {
                                    (
                                        i64::from(
                                            ctx.banks[pa[2 * i + e / 16]][block * 16 + e % 16]
                                                as i8,
                                        ),
                                        i64::from(
                                            ctx.banks[pb[2 * j + e / 16]][block * 16 + e % 16]
                                                as i8,
                                        ),
                                    )
                                };
                                dot += av * bv;
                            }
                            let exponent = i32::from(ctx.banks[pa[8]][4 * block + i])
                                + i32::from(ctx.banks[pb[8]][4 * block + j])
                                - if fp4 { 256 } else { 266 };
                            sum.add(dot, exponent);
                        }
                        if fp4 {
                            sum = sum.round20();
                        }
                        sum.add_fp16(state.acc[4 * i + j]);
                        state.acc[4 * i + j] = sum.fp16();
                    }
                }
            }
            for (index, bits) in state.acc.iter().enumerate() {
                let offset = d_row * 16 + index * 2;
                ctx.banks[pd][offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
            }
            if append {
                state.append();
            }
        }
        "QUANTIZE" => {
            reserved(xs1, xs2, B2 | UPDATE, 49);
            assert!(rs1_update(xs1), "cube: QUANTIZE requires UPDATE_WR");
            let fp4 = xs2 & (1 << 48) != 0;
            let e_row = (xs2 & 0xffff) as usize;
            let s_row = ((xs2 >> 16) & 0xffff) as usize;
            let e_group = ((xs2 >> 32) & 255) as usize;
            let s_group = ((xs2 >> 40) & 255) as usize;
            assert_ne!(e_group, s_group, "cube: element/scale groups must differ");
            window(e_row, if fp4 { 4 } else { 8 });
            window(s_row, 1);
            let pe = group(ctx, rs1_b2(xs1), e_group);
            let ps = group(ctx, rs1_b2(xs1), s_group);
            let (elements, scales) = state.quantized(fp4);
            ctx.banks[pe][e_row * 16..e_row * 16 + elements.len()].copy_from_slice(&elements);
            ctx.banks[ps][s_row * 16..s_row * 16 + 4].copy_from_slice(&scales);
            state.consume();
        }
        _ => unreachable!("cube dispatch"),
    }
    0
}
