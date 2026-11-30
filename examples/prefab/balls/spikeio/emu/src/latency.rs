//! Ideal-bank cycle model for SpikeIoBall, shared with UVM cycle checks.
pub const OP_ENCODE: u32 = 0;
pub const OP_ARGMAX: u32 = 1;
pub const OP_COUNT: u32 = 2;

/// Cycles from command handshake to response valid against an ideal bank:
///   idle -> reading (1) + rows * (reading + receiving) + writing + ack (2).
pub fn cycles(op: u32) -> u64 {
    match op {
        OP_ENCODE | OP_COUNT => 1 + 2 + 2,
        OP_ARGMAX => 1 + 8 * 2 + 2,
        _ => panic!("spikeio: unsupported op={op}"),
    }
}
