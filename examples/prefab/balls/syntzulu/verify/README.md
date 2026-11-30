# SyntzuluBall UVM Verification

Verifies `SyntzuluBall` using the shared Blink UVM framework and BEMU cycle model (`emu/src/latency.rs`).

## Build & Run

```console
cargo build --manifest-path casegen/Cargo.toml
bbdev uvm --run '--ball syntzulu'
```
