# Pebble tapeout contract

Layout:
- `config.toml` — design contract (scripts, libs, power workload)
- `area/` — DC (`dc.tcl`, `constraints.sdc`)
- `power/` — RTL activity sim for PTPX (`power_sim.sh`)
- `ip/` — SRAM MDF

`bbdev dc` resolves paths from `config.toml` and injects `RUN_*`. Timing truth is
`area/constraints.sdc`. Pebble main clock is 100 MHz (`10 ns`).
