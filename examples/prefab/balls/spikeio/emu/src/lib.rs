//! Functional and ideal-bank cycle model for SpikeIoBall.
mod latency;

use bebop_bemu::ball::blink::{mnemonic_for_funct, pbank_group, rs1_b0, rs1_b2};
use bebop_bemu::ball::ExecContext;

const BALL_CLASS: &str = "examples.balls.spikeio.SpikeIoBall";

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
    let src = rs1_b0(xs1);
    let dst = rs1_b2(xs1);
    assert!(
        ctx.config(src).allocated && ctx.config(dst).allocated,
        "spikeio: bank not allocated"
    );
    let ps = pbank_group(ctx, src, 0);
    let pd = pbank_group(ctx, dst, 0);

    let result: u16 = match mnemonic.as_str() {
        "SPIKE_ENCODE" => {
            let word = read_u128(&ctx.banks[ps], 0);
            let thresh = (xs2 as u8) as i8;
            let mut mask = 0u16;
            for i in 0..16 {
                let sample = ((word >> (i * 8)) as u8) as i8;
                if sample > thresh {
                    mask |= 1u16 << i;
                }
            }
            mask
        }
        "SPIKE_COUNT" => {
            let word = read_u128(&ctx.banks[ps], 0) as u16;
            word.count_ones() as u16
        }
        "SPIKE_ARGMAX" => {
            let mut best = i16::MIN as i32;
            let mut winner = 0u16;
            for row in 0..8 {
                let word = read_u128(&ctx.banks[ps], row);
                let lo = (word as u16) as i16 as i32;
                let hi = ((word >> 16) as u16) as i16 as i32;
                let (lane, cand) = if hi > lo { (1u16, hi) } else { (0u16, lo) };
                if cand > best {
                    best = cand;
                    winner = ((row as u16) << 1) | lane;
                }
            }
            winner
        }
        _ => return None,
    };

    write_u128(&mut ctx.banks[pd], 0, result as u128);
    Some(0)
}

fn cycles(class: &str, funct: u32, _xs1: u64, _xs2: u64, _ctx: &bebop_bemu::ExecContext) -> Option<u64> {
    if class != BALL_CLASS {
        return None;
    }
    match mnemonic_for_funct(funct).as_deref() {
        Some("SPIKE_ENCODE") => Some(latency::cycles(latency::OP_ENCODE)),
        Some("SPIKE_ARGMAX") => Some(latency::cycles(latency::OP_ARGMAX)),
        Some("SPIKE_COUNT") => Some(latency::cycles(latency::OP_COUNT)),
        _ => None,
    }
}

#[bebop_bemu::ball::linkme::distributed_slice(bebop_bemu::BALLS)]
#[linkme(crate = bebop_bemu::ball::linkme)]
static BALL: bebop_bemu::Ball = bebop_bemu::Ball { execute, cycles };
