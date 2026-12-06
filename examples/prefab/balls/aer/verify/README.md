# AerBall UVM Verification

Unified Blink UVM testbench for `AerBall` (`inBW = 2, outBW = 1`, zero private `wMem`).

## Tests

- `aer_ball_test`: Functional verification of `AER_RESET`, `AER_CFG`, and 3-bucket `AER_RUN` (`deferFire=1` accumulation followed by `deferFire=0` fire+leak+writeback), checking bank outputs against the golden model.
- `aer_latency_test`: Single-command latency check against `aer_bemu_cycles` (calibrated to Verilator ideal 1-cycle bank).
- `aer_throughput_test`: Throughput check reporting `BBPERF` metrics.
