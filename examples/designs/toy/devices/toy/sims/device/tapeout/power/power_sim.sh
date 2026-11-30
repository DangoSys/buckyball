#!/usr/bin/env bash
# The switching activity of the device: its system (BBSimHarness, the RTL
# of `bbdev bebop-verilator --verilog "--device <d>"`) runs WORKLOAD on VCS,
# which writes the SAIF of the workload's SCU power window. DeviceTop is
# BBSimVcsHarness/dut/soc/system there and the synthesis top itself, so the
# strip path is that instance.
set -euo pipefail

if [[ $# != 1 ]]; then echo "usage: $0 <run.env>" >&2; exit 2; fi
source "$1"
: "${ACTIVITY_FILE:?run.env missing ACTIVITY_FILE}"
: "${ACTIVITY_FORMAT:?run.env missing ACTIVITY_FORMAT}"
: "${OUTPUT_DIR:?run.env missing OUTPUT_DIR}"
: "${WORKLOAD:?run.env missing WORKLOAD; pass --workload <built ELF name>}"
if [[ "$ACTIVITY_FORMAT" != "saif" ]]; then
  echo "device power simulation emits SAIF, got $ACTIVITY_FORMAT" >&2
  exit 2
fi

ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
ENTRY=$(cd "$(dirname "$0")/../.." && pwd)
# The workload is <output>/workloads/..., <output> the simulation's output.
SIMULATION=${WORKLOAD%%/workloads/*}
RTL="$SIMULATION/arch/bebop/BBSimHarness"
if [[ ! -f "$RTL/BBSimHarness.sv" ]]; then
  echo "missing the device system RTL $RTL; run bbdev bebop-verilator --verilog first" >&2
  exit 2
fi
TARGET="$SIMULATION/emu/vcs/target"
BUILD="$OUTPUT_DIR/vcs"
cargo build --release --manifest-path "$ENTRY/emu/Cargo.toml" --target-dir "$TARGET" --bin bebop
"$TARGET/release/bebop" build vcs --rtl-dir "$RTL" --artifact-dir "$BUILD" --jobs 16
mkdir -p "$BUILD/run/dramsim"
(cd "$BUILD/run" && env -u LD_LIBRARY_PATH "$BUILD/simv" +vcs+initreg+0 +permissive "+elf=$WORKLOAD" +batch \
  "+dramsim_ini_dir=$ROOT/result/share/dramsim3/configs" "+dramsim_outdir=$BUILD/run/dramsim" \
  "+saif=$ACTIVITY_FILE" +permissive-off)
