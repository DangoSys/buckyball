# AerBall

Zero-wMem event-driven Address-Event Representation (AER) SNN accelerator for Buckyball.

## Architecture

- **Shared-Bank First (0 KB Private Weight SRAM)**: Uses `inBW = 2, outBW = 1` (`bankRead(0)` for double-buffered 16-bit AER streams, `bankRead(1)` for pipelined INT4 weight lookups, `bankWrite(0)` for class counters or packed 16-bit AER outputs).
- **32-Lane Parallel LIF**: Each 128-bit weight beat updates 32 signed INT4 synapses in parallel with 12-bit signed saturation (`[-2048, 2047]`) and leak-toward-zero dynamics.
- **Spike Bucketing (`rs2[49] = deferFire`)**: Splits large input layers across Bank-sized K-buckets (analogous to Gemmini K-tiling), accumulating into minimal on-chip `vm` registers without spilling intermediate potentials to Bank, then firing and leaking once on the final bucket.

## Instructions

| Mnemonic | `funct7` | Description |
| :--- | :---: | :--- |
| `AER_RESET` | `43` | Reset membrane potentials and output spike counters |
| `AER_CFG` | `52` | Load 32-bit threshold/leak config words from `op1_bank` |
| `AER_RUN` | `73` | Execute 16-bit AER bucket from `op1_bank` against INT4 weights in `op2_bank` |
