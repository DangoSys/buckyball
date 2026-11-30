//! Ideal-bank cycle model for SyntzuluBall, calibrated against Verilator RTL
//! and shared with UVM cycle checks (`bb_blink_cycles`).
pub const OP_WEIGHT: u32 = 0;
pub const OP_RUN: u32 = 1;
pub const OP_READ: u32 = 2;
pub const OP_RUN_BANK: u32 = 3;

/// Count non-zero 4-bit spike groups in a 16-bit frame mask.
pub fn active_groups(mask: u16) -> u64 {
    let mut g = 0u64;
    for i in 0..4 {
        if ((mask >> (i * 4)) & 0xf) != 0 {
            g += 1;
        }
    }
    g
}

/// Exact SyntzuluBridge cycle count for a 4-layer local-weight run given
/// active 4-bit group counts `[g0, g1, g2, g3]` per layer.
pub fn bridge_run_cycles(groups: [u64; 4]) -> u64 {
    let extra: u64 = groups.iter().map(|&g| g.max(1) - 1).sum();
    93 + 8 * extra
}

/// Cycles from command handshake to cmdResp valid against an ideal 1-cycle bank.
pub fn cycles(op: u32, rs2: u64, groups: [u64; 4]) -> u64 {
    match op {
        // idle->executing(1) + writing(1) + waiting(1) + completing(1)
        OP_WEIGHT => 4,
        // idle->executing(2) + writing(1) + waiting(1) + completing(1)
        OP_READ => 5,
        // idle->executing(bridge) + writing(1) + waiting(1) + completing(1)
        OP_RUN => bridge_run_cycles(groups) + 3,
        // idle->(fetch+receive?)->launch->executing(bridge) + 8*(select+collect(2)+write+wait)
        OP_RUN_BANK => {
            let from_imm = (rs2 & 8) != 0;
            let pre = if from_imm { 1 } else { 3 };
            pre + bridge_run_cycles(groups) + 40
        }
        _ => panic!("syntzulu: unsupported op={op}"),
    }
}
