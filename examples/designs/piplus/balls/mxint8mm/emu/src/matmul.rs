//! MXINT8MM: C[M,N] (FP32) = A[M,K] . B[N,K]^T, A and B packed MXINT8 rows.
//! Per C element, from +0.0 or the old C (accumulate), plus bias[col] (bias,
//! the n values before C's window in the old destination), in block order
//! b = 0 .. K/32:
//!   p = sum of the 32 INT8 code products of block b (exact INT32)
//!   t = fp32_rne(p * 2^(ea + eb))       ea, eb the block exponents
//!   acc = fp32_rne(acc + t)             acc starts at +0.0, or at the old C
//! Every t and acc must be finite.
use bebop_bemu::ball::blink::{bank_lines, bank_row_bytes};
use bebop_bemu::ball::blink::{pbank, rs1_b0, rs1_b1, rs1_b2, rs1_iter, rs1_read_old};
use bebop_bemu::ExecContext;

fn packed_rows(k: usize) -> usize {
    k / 16 + k.div_ceil(512)
}

pub(crate) fn execute(xs1: u64, xs2: u64, ctx: &mut ExecContext) -> u64 {
    let (a, b, c) = (rs1_b0(xs1), rs1_b1(xs1), rs1_b2(xs1));
    let k = rs1_iter(xs1) as usize;
    let m = (xs2 & 0x3ff) as usize;
    let n = ((xs2 >> 10) & 0x3ff) as usize;
    let a_base = ((xs2 >> 20) & 0x3fff) as usize;
    let c_pitch = ((xs2 >> 34) & 0x3fff) as usize;
    let c_base = ((xs2 >> 48) & 0x3fff) as usize;
    let accumulate = (xs2 >> 62) & 1 == 1;
    let bias = xs2 >> 63 == 1;
    assert_eq!(
        rs1_read_old(xs1),
        accumulate || bias,
        "mxint8mm: rs1[29] must be set exactly with accumulate rs2[62] or bias rs2[63]"
    );
    assert!(
        m > 0 && n > 0 && n % 4 == 0,
        "mxint8mm: M > 0 and N a positive multiple of 4"
    );
    assert!(k > 0 && k % 32 == 0, "mxint8mm: K must be a positive multiple of 32");
    assert!(a != c && b != c && a != b, "mxint8mm: banks must differ");
    for bank in [a, b, c] {
        assert!(
            ctx.config(bank).allocated && ctx.config(bank).cols == 1,
            "mxint8mm: banks must be allocated with one group"
        );
    }
    assert_eq!(bank_row_bytes(), 16, "mxint8mm: bank rows must be 128 bits");
    let stride = packed_rows(k);
    assert!(
        c_pitch >= n / 4
            && a_base + m * stride <= bank_lines()
            && n * stride <= bank_lines()
            && c_base + (m - 1) * c_pitch + n / 4 <= bank_lines()
            && (!bias || c_base >= n / 4),
        "mxint8mm: bank window exceeds capacity"
    );
    let (pa, pb, pc) = (pbank(ctx, a), pbank(ctx, b), pbank(ctx, c));
    let lhs = &ctx.banks[pa][a_base * 16..(a_base + m * stride) * 16];
    let rhs = &ctx.banks[pb][..n * stride * 16];
    // Row r of C: n/4 bank rows from c_base + r * c_pitch.
    let row = |r: usize| (c_base + r * c_pitch) * 16..(c_base + r * c_pitch) * 16 + n * 4;
    let mut result = Vec::with_capacity(m * n);
    if accumulate {
        for r in 0..m {
            let words = ctx.banks[pc][row(r)].as_chunks::<4>().0;
            result.extend(words.iter().map(|word| f32::from_le_bytes(*word)));
        }
        assert!(
            result.iter().all(|value| value.is_finite()),
            "mxint8mm: old C must be finite"
        );
    } else {
        result.resize(m * n, 0.0);
    }
    if bias {
        let at = (c_base - n / 4) * 16;
        let words = ctx.banks[pc][at..at + n * 4].as_chunks::<4>().0;
        assert!(
            words.iter().all(|word| f32::from_le_bytes(*word).is_finite()),
            "mxint8mm: bias must be finite"
        );
        for output in result.chunks_exact_mut(n) {
            for (value, word) in output.iter_mut().zip(words) {
                *value += f32::from_le_bytes(*word);
            }
        }
    }
    bebop_bemu::bank_matrix::mxint8_product(lhs, rhs, stride * 16, k, &mut result, n);
    for (r, values) in result.chunks_exact(n).enumerate() {
        for (dst, value) in ctx.banks[pc][row(r)].chunks_exact_mut(4).zip(values) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
    }
    0
}

/// The cycles of the RTL (latency.rs), on the array of this Ball instance.
pub(crate) fn latency(xs1: u64, xs2: u64, ctx: &ExecContext) -> u64 {
    let p =
        bebop_bemu::ball::blink::parameters::<super::params::Params>("mxint8mm", ctx.ball_id.expect("Ball instance"));
    let steps = 32 / p.lanes.expect("lanes") as u64;
    cached_cycles(
        rs1_iter(xs1),
        xs2,
        p.rows.expect("rows") as u64,
        p.cols.expect("cols") as u64,
        steps,
    )
}

fn cached_cycles(iter: u64, rs2: u64, rows: u64, cols: u64, steps: u64) -> u64 {
    type TimingInputs = (u64, u64, u64, u64, u64);
    thread_local! {
        static RECENT: [std::cell::Cell<Option<(TimingInputs, u64)>>; 64] =
            const { [const { std::cell::Cell::new(None) }; 64] };
    }
    // Bank addresses and pitches do not enter the cycle model. Alternating tiles
    // can reuse the same timing after other shapes have run on this worker.
    let shape = rs2 & (0xfffff | (3 << 62));
    let key = (iter, shape, rows, cols, steps);
    let hash = (iter.rotate_left(23) ^ shape.rotate_left(2)).wrapping_mul(0x9e3779b97f4a7c15);
    RECENT.with(|entries| {
        let slot = &entries[(hash >> 58) as usize];
        if let Some((inputs, cycles)) = slot.get() {
            if inputs == key {
                return cycles;
            }
        }
        let cycles = super::latency::cycles(iter, shape, rows, cols, steps);
        slot.set(Some((key, cycles)));
        cycles
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn cached_cycles_match_the_rtl_model_across_interleaved_shapes_and_arrays() {
        for pitch in [0, 3, 0x3fff] {
            for flags in 0..4 {
                for (m, n, k) in [(1, 4, 32), (32, 32, 768), (27, 24, 1024), (8, 408, 64)] {
                    let rs2 = m | (n << 10) | (pitch << 34) | (flags << 62);
                    // The array geometry shares the lookup slot and still changes the cycle count.
                    for (rows, cols, steps) in [(8, 8, 2), (16, 16, 2), (8, 32, 4), (8, 8, 2)] {
                        assert_eq!(
                            super::cached_cycles(k, rs2, rows, cols, steps),
                            super::super::latency::cycles(k, rs2, rows, cols, steps)
                        );
                    }
                }
            }
        }
    }
}
