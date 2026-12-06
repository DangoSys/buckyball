//! C-ABI DPI exports consumed by the SystemVerilog UVM testbench.
use crate::latency;

#[no_mangle]
pub extern "C" fn aer_bemu_cycles(op: u32, rs2: u64, fired_spikes: u64) -> u64 {
    latency::cycles(op, rs2, fired_spikes)
}
