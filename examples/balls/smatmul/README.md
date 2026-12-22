# SMatMulBall on Pebble

Pebble uses an 8×8 systolic array. Each input beat carries eight signed INT8
elements. Each output row holds eight INT32 values and takes four 64-bit
bank writes. DMA lengths and base offsets still count 16-byte lines.

## Commands

In `rs1`, bits 9:0 select bank0, bits 19:10 select bank1, bits 29:20 select
bank2 and bits 63:30 hold `iter`.

`SMATMUL_BIAS` reads eight INT32 values from bank0 with `iter=2`. Bits 6:0
of `rs2` give the input base and bit 33 selects the bias context. All other
fields in `rs2` and the two unused bank IDs must be zero.

`SMATMUL_OS` reads A from bank0 and B from bank1 and writes C to bank2.
`iter` is K, a positive multiple of eight. The command uses the following
fields in `rs2`.

| Bits | Meaning |
| --- | --- |
| 11:0 | M, either one or a positive multiple of eight |
| 23:12 | N, always eight |
| 24 | First reduction block, initialize from the preloaded bias |
| 25 | Last reduction block, write the accumulated result |
| 31:26 | Output base in 16-byte lines |
| 32 | Use interleaved storage for packed operands |
| 33 | Select the offset and reduction context in interleaved storage |
| 63:34 | Reserved, zero |

## Layout

The native layout stores A as consecutive 8×8 tiles in M-major, K-minor
order. B is a K×8 matrix in row-major order. Row `r` of C starts at
64-bit bank address `2 * outputBase + 4 * r`.

For a packed 16-column input, the compiler issues two independent N=8
commands with bit 32 set and different offsets `p` in bit 33. A stores pairs
of adjacent K tiles interleaved by row, so K must be a multiple of 16.
B row `k` is at address `2 * k + p`. C row `r` starts at
`2 * outputBase + 4 * (2 * r + p)`. Each command writes its own eight
columns. Preload both bias contexts before starting either reduction.

A continuation may change the A and B banks. Keep the same M, C bank,
output base and addressing mode within each reduction context.
