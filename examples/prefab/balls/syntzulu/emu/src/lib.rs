//! Functional and ideal-bank cycle model for SyntzuluBall.
mod latency;

use bebop_bemu::ball::blink::{mnemonic_for_funct, pbank_group, rs1_b0, rs1_b2};
use bebop_bemu::ball::ExecContext;

const BALL_CLASS: &str = "examples.balls.syntzulu.SyntzuluBall";

#[derive(Clone)]
struct State {
    w12: [u32; 128],
    w34: [u32; 128],
    v: [[i32; 16]; 4],
    due: [u16; 3],
    output_mask: u16,
    last_groups: [u64; 4],
}

impl Default for State {
    fn default() -> Self {
        Self {
            w12: [0; 128],
            w34: [0; 128],
            v: [[0; 16]; 4],
            due: [0; 3],
            output_mask: 0,
            last_groups: [0; 4],
        }
    }
}

fn step_layer(
    v: &mut [i32; 16],
    in_mask: u16,
    w: &[u32; 128],
    base_addr: usize,
    thresh: i32,
    decay_num: i32,
) -> u16 {
    let mut out_mask = 0u16;
    for n in 0..16 {
        let mut acc = 0i32;
        if in_mask != 0 {
            for g in 0..4 {
                let grp = (in_mask >> (g * 4)) & 0xf;
                if grp != 0 {
                    let word = w[base_addr + g * 16 + n];
                    for s in 0..4 {
                        if (grp >> s) & 1 != 0 {
                            let val = ((word >> (s * 4)) & 0xf) as i32;
                            acc += val;
                        }
                    }
                }
            }
        }
        let decayed = (v[n] * decay_num) / 4096;
        let next = decayed + acc;
        if next >= thresh {
            v[n] = 0;
            out_mask |= 1u16 << n;
        } else {
            v[n] = next;
        }
    }
    out_mask
}

fn run_core(st: &mut State, frame: u16) {
    let m1 = step_layer(&mut st.v[0], frame, &st.w12, 0, 1, 3681);
    let m2 = step_layer(&mut st.v[1], m1, &st.w12, 64, 1, 3672);
    let m3 = step_layer(&mut st.v[2], m2, &st.w34, 0, 1, 3681);
    let m4 = step_layer(&mut st.v[3], m3, &st.w34, 64, 1024, 3672);
    st.output_mask = m4;
    st.last_groups = [
        latency::active_groups(frame),
        latency::active_groups(m1),
        latency::active_groups(m2),
        latency::active_groups(m3),
    ];
}

fn read_u128(bank: &[u8], row: usize) -> u128 {
    let off = row * 16;
    u128::from_le_bytes(bank[off..off + 16].try_into().unwrap())
}

fn write_u128(bank: &mut [u8], row: usize, val: u128) {
    let off = row * 16;
    bank[off..off + 16].copy_from_slice(&val.to_le_bytes());
}

fn execute(class: &str, funct: u32, xs1: u64, xs2: u64, ctx: &mut ExecContext) -> Option<u64> {
    if class != BALL_CLASS {
        return None;
    }
    let mnemonic = mnemonic_for_funct(funct)?;
    let st = ctx.state::<State>();

    match mnemonic.as_str() {
        "SYNTZULU_WEIGHT" => {
            let half = ((xs2 >> 39) & 1) as usize;
            let addr = ((xs2 >> 32) & 0x7f) as usize;
            let pair = xs2 as u32;
            let mut s = st.lock().unwrap();
            if half == 0 {
                s.w12[addr] = pair;
            } else {
                s.w34[addr] = pair;
            }
        }
        "SYNTZULU_RUN" => {
            let mut s = st.lock().unwrap();
            let frame = s.due[0] | (xs2 as u16);
            s.due[0] = s.due[1];
            s.due[1] = s.due[2];
            s.due[2] = 0;
            run_core(&mut s, frame);
        }
        "SYNTZULU_READ" => {
            let dst = rs1_b2(xs1);
            assert!(ctx.config(dst).allocated, "syntzulu: dst bank not allocated");
            let pd = pbank_group(ctx, dst, 0);
            let val = {
                let s = st.lock().unwrap();
                if (xs2 & 8) != 0 {
                    s.output_mask as u32
                } else {
                    let pair = (xs2 & 7) as usize;
                    let lo = (s.v[3][2 * pair] as u16) as u32;
                    let hi = (s.v[3][2 * pair + 1] as u16) as u32;
                    lo | (hi << 16)
                }
            };
            write_u128(&mut ctx.banks[pd], 0, val as u128);
        }
        "SYNTZULU_RUN_BANK" => {
            let src = rs1_b0(xs1);
            let dst = rs1_b2(xs1);
            assert!(
                ctx.config(src).allocated && ctx.config(dst).allocated,
                "syntzulu: bank not allocated"
            );
            let ps = pbank_group(ctx, src, 0);
            let pd = pbank_group(ctx, dst, 0);
            let delay = (xs2 & 3) as usize;
            let imm_frame = ((xs2 >> 16) & 0xffff) as u16;
            let from_imm = (xs2 & 8) != 0;
            let in_frame = if from_imm {
                imm_frame
            } else {
                read_u128(&ctx.banks[ps], 0) as u16
            };
            let pairs: [u32; 8] = {
                let mut s = st.lock().unwrap();
                let frame = s.due[0] | if delay == 0 { in_frame } else { 0 };
                s.due[0] = s.due[1] | if delay == 1 { in_frame } else { 0 };
                s.due[1] = s.due[2] | if delay == 2 { in_frame } else { 0 };
                s.due[2] = if delay == 3 { in_frame } else { 0 };
                run_core(&mut s, frame);
                core::array::from_fn(|p| {
                    let lo = (s.v[3][2 * p] as u16) as u32;
                    let hi = (s.v[3][2 * p + 1] as u16) as u32;
                    lo | (hi << 16)
                })
            };
            for (row, &word) in pairs.iter().enumerate() {
                write_u128(&mut ctx.banks[pd], row, word as u128);
            }
        }
        _ => return None,
    }
    Some(0)
}

fn cycles(class: &str, funct: u32, _xs1: u64, xs2: u64, ctx: &bebop_bemu::ExecContext) -> Option<u64> {
    if class != BALL_CLASS {
        return None;
    }
    let groups = ctx.state::<State>().lock().unwrap().last_groups;
    match mnemonic_for_funct(funct).as_deref() {
        Some("SYNTZULU_WEIGHT") => Some(latency::cycles(latency::OP_WEIGHT, xs2, [0; 4])),
        Some("SYNTZULU_READ") => Some(latency::cycles(latency::OP_READ, xs2, [0; 4])),
        Some("SYNTZULU_RUN") => Some(latency::cycles(latency::OP_RUN, xs2, groups)),
        Some("SYNTZULU_RUN_BANK") => Some(latency::cycles(latency::OP_RUN_BANK, xs2, groups)),
        _ => None,
    }
}

#[bebop_bemu::ball::linkme::distributed_slice(bebop_bemu::BALLS)]
#[linkme(crate = bebop_bemu::ball::linkme)]
static BALL: bebop_bemu::Ball = bebop_bemu::Ball { execute, cycles };
