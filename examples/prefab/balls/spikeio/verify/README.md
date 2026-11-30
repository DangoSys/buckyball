# SpikeIoBall UVM Verification

Verifies `SpikeIoBall` (`SPIKE_ENCODE`, `SPIKE_ARGMAX`, `SPIKE_COUNT`) using the shared Blink UVM framework and BEMU cycle model (`emu/src/latency.rs`).

## Build & Run

```console
cargo build --manifest-path casegen/Cargo.toml
bbdev uvm --run '--ball spikeio'
```
