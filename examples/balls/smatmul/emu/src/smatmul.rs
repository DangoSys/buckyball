use super::super::bank::{bank_lines, bank_row_bytes};
use super::decode::{pbank, rs1_b0, rs1_b1, rs1_b2, rs1_iter};
use super::instruction::ExecContext;
use std::cell::RefCell;

const BALL_CLASS: &str = "examples.balls.smatmul.SMatMulBall";

fn tile_rows() -> usize { crate::config::ball_domain::param(BALL_CLASS, "tileRows") }
fn tile_cols() -> usize { crate::config::ball_domain::param(BALL_CLASS, "tileCols") }

#[derive(Default)]
struct State {
    bias: [Option<Vec<i32>>; 2],
    chain: [Option<Chain>; 2],
}

struct Chain {
    rows: usize,
    cols: usize,
    output_bank: u64,
    output_base: usize,
    stride: usize,
    accumulators: Vec<i32>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
}

// DMA addresses use 16-byte rows regardless of physical Blink width.
fn logical_rows() -> usize { bank_lines() * bank_row_bytes() / 16 }

pub(crate) fn exec_bias(xs1: u64, xs2: u64, ctx: &mut ExecContext) -> u64 {
    let bank = rs1_b0(xs1);
    bias_latency(xs1, xs2);
    let input_base = (xs2 & 0x7f) as usize;
    let slot = ((xs2 >> 33) & 1) as usize;
    if !ctx.config(bank).allocated || ctx.config(bank).cols != 1 {
        panic!("smatmul_bias: bias bank must be one allocated column");
    }
    let physical = pbank(ctx, bank);
    let bias = (0..tile_cols()).map(|col| {
        let offset = input_base * 16 + col * 4;
        i32::from_le_bytes(ctx.banks[physical][offset..offset+4].try_into().unwrap())
    }).collect();
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        if state.chain.iter().any(Option::is_some) {
            panic!("smatmul_bias: cannot replace bias during an accumulation chain");
        }
        state.bias[slot] = Some(bias);
    });
    0
}

pub(crate) fn exec_smatmul(xs1: u64, xs2: u64, ctx: &mut ExecContext) -> u64 {
    let m_tile = tile_rows();
    let k_tile = tile_cols();
    let n_tile = tile_cols();
    let a_bank = rs1_b0(xs1);
    let b_bank = rs1_b1(xs1);
    let c_bank = rs1_b2(xs1);
    let rows = (xs2 & 0xfff) as usize;
    let cols = ((xs2 >> 12) & 0xfff) as usize;
    let k = rs1_iter(xs1) as usize;
    let first = (xs2 >> 24) & 1 != 0;
    let last = (xs2 >> 25) & 1 != 0;
    let output_base = ((xs2 >> 26) & 0x3f) as usize;
    latency(xs1, xs2);
    let slot = ((xs2 >> 33) & 1) as usize;
    let stride = 1 + ((xs2 >> 32) & 1) as usize;
    if a_bank == b_bank || a_bank == c_bank || b_bank == c_bank {
        panic!("smatmul: A, B, and C banks must differ");
    }
    if !ctx.config(a_bank).allocated
        || !ctx.config(b_bank).allocated
        || !ctx.config(c_bank).allocated
    {
        panic!("smatmul: bank not allocated");
    }
    if ctx.config(a_bank).cols != 1 || ctx.config(b_bank).cols != 1 || ctx.config(c_bank).cols != 1
    {
        panic!("smatmul: A, B, and C banks must each have one column");
    }

    let row_bytes = k_tile * stride;
    let capacity = logical_rows() * 16;
    if rows * k > capacity || k * row_bytes > capacity {
        panic!("smatmul: bank footprint exceeds bank depth");
    }

    let mut chain = STATE.with(|state| {
        let mut state = state.borrow_mut();
        if let Some(other) = &state.chain[1-slot] {
            assert!(other.stride == 2 && stride == 2, "overlapping accumulators");
        }
        if first {
            if state.chain[slot].is_some() {
                panic!("smatmul: first block issued while another chain is live");
            }
            let bias = state
                .bias[slot]
                .as_ref()
                .unwrap_or_else(|| panic!("smatmul: bias must be preloaded before first block"));
            let mut accumulators = vec![0i32; rows * cols];
            for row in 0..rows {
                accumulators[row * cols..(row + 1) * cols].copy_from_slice(bias);
            }
            Chain {
                rows,
                cols,
                output_bank: c_bank,
                output_base,
                stride,
                accumulators,
            }
        } else {
            state
                .chain[slot]
                .take()
                .unwrap_or_else(|| panic!("smatmul: continuation has no live chain"))
        }
    });
    if chain.rows != rows
        || chain.cols != cols
        || chain.output_bank != c_bank
        || chain.output_base != output_base
        || chain.stride != stride
    {
        panic!("smatmul: continuation changed output shape or destination");
    }

    let pa = pbank(ctx, a_bank);
    let pb = pbank(ctx, b_bank);
    let k_tiles = k / row_bytes;
    for inner in 0..k {
        let b_base = inner * row_bytes + slot * cols;
        let b_row = &ctx.banks[pb][b_base..b_base + cols];
        let mut b_values = vec![0i32; n_tile];
        for col in 0..cols {
            b_values[col] = b_row[col] as i8 as i32;
        }
        for row in 0..rows {
            let a_row = if rows == 1 {
                inner / row_bytes
            } else {
                ((row / m_tile) * k_tiles + inner / row_bytes) * m_tile + row % m_tile
            };
            let a = ctx.banks[pa][a_row * row_bytes + inner % row_bytes] as i8 as i32;
            let acc_base = row * cols;
            let acc_row = &mut chain.accumulators[acc_base..acc_base + cols];
            for col in 0..cols {
                acc_row[col] = acc_row[col].wrapping_add(a.wrapping_mul(b_values[col]));
            }
        }
    }

    if last {
        let pc = pbank(ctx, c_bank);
        for row in 0..rows {
            for col in 0..cols {
                let offset = output_base * 16 + ((row * stride + slot) * cols + col) * 4;
                ctx.banks[pc][offset..offset + 4].copy_from_slice(
                    &chain.accumulators[row * cols + col].to_le_bytes());
            }
        }
    } else {
        STATE.with(|state| state.borrow_mut().chain[slot] = Some(chain));
    }
    0
}

pub(crate) fn bias_latency(xs1: u64, xs2: u64) -> u64 {
    let lines = tile_cols() as u64 / 4;
    if rs1_b1(xs1) != 0 || rs1_b2(xs1) != 0 || rs1_iter(xs1) != lines
        || xs2 & !(0x7f | (1 << 33)) != 0
        || (xs2 & 0x7f) + lines > logical_rows() as u64 {
        panic!("smatmul_bias: illegal inputBase or reserved fields");
    }
    4
}

pub(crate) fn latency(xs1: u64, xs2: u64) -> u64 {
    let m_tile = tile_rows();
    let k_tile = tile_cols();
    let n_tile = tile_cols();
    let rows = xs2 & 0xfff;
    let cols = (xs2 >> 12) & 0xfff;
    let k = rs1_iter(xs1);
    let output_base = (xs2 >> 26) & 0x3f;
    let stride = 1 + ((xs2 >> 32) & 1);
    if xs2 >> 34 != 0 || (stride == 1 && (xs2 >> 33) != 0)
        || (stride == 2 && n_tile != 8)
        || (rows != 1 && (rows == 0 || rows % m_tile as u64 != 0))
        || cols != n_tile as u64
        || k == 0
        || k % (k_tile as u64 * stride) != 0
        || output_base + rows * stride * cols / 4 > logical_rows() as u64
    {
        panic!("smatmul: illegal matrix encoding");
    }
    rows * cols * k / m_tile as u64 + if (xs2 >> 25) & 1 != 0 { rows * 4 } else { 0 }
}
