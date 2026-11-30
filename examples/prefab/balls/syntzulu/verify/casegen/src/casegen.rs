use crate::latency::{OP_READ, OP_RUN, OP_RUN_BANK, OP_WEIGHT};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SyntzuluCmd {
    pub op: u32,
    pub rs2_lo: u32,
    pub rs2_hi: u32,
    pub op1_bank: u32,
    pub wr_bank: u32,
    pub rob_id: u32,
    pub expected_writes: u32,
    pub expected_dst_lo: u32,
}

/// Directed cases starting from reset (zero weights, zero membrane potentials),
/// so every case has deterministic zero output words and exact ideal-bank cycles.
pub fn gen_case(index: u32) -> SyntzuluCmd {
    match index % 4 {
        0 => SyntzuluCmd {
            op: OP_WEIGHT,
            rs2_lo: 0,
            rs2_hi: index & 0x7f,
            op1_bank: 0,
            wr_bank: 2,
            rob_id: index & 7,
            expected_writes: 1,
            expected_dst_lo: 0,
        },
        1 => SyntzuluCmd {
            op: OP_RUN,
            rs2_lo: 0x0001,
            rs2_hi: 0,
            op1_bank: 0,
            wr_bank: 2,
            rob_id: index & 7,
            expected_writes: 1,
            expected_dst_lo: 0,
        },
        2 => SyntzuluCmd {
            op: OP_READ,
            rs2_lo: index & 7,
            rs2_hi: 0,
            op1_bank: 0,
            wr_bank: 2,
            rob_id: index & 7,
            expected_writes: 1,
            expected_dst_lo: 0,
        },
        _ => SyntzuluCmd {
            op: OP_RUN_BANK,
            rs2_lo: 0x0001_0008, // imm_frame=1, from_imm=1, shared=0
            rs2_hi: 0,
            op1_bank: 1,
            wr_bank: 2,
            rob_id: index & 7,
            expected_writes: 8,
            expected_dst_lo: 0,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::latency::{active_groups, bridge_run_cycles, cycles};

    #[test]
    fn verilator_calibrated_cycles() {
        assert_eq!(cycles(OP_WEIGHT, 0, [0; 4]), 4);
        assert_eq!(cycles(OP_READ, 0, [0; 4]), 5);
        assert_eq!(bridge_run_cycles([0, 0, 0, 0]), 93);
        assert_eq!(bridge_run_cycles([1, 0, 0, 0]), 93);
        assert_eq!(bridge_run_cycles([2, 0, 0, 0]), 101);
        assert_eq!(bridge_run_cycles([4, 0, 0, 0]), 117);
        assert_eq!(bridge_run_cycles([1, 4, 4, 4]), 165);
        assert_eq!(bridge_run_cycles([4, 4, 4, 4]), 189);
        assert_eq!(active_groups(0x0000), 0);
        assert_eq!(active_groups(0x0001), 1);
        assert_eq!(active_groups(0xffff), 4);
        assert_eq!(cycles(OP_RUN, 0x0001, [1, 0, 0, 0]), 96);
        assert_eq!(cycles(OP_RUN_BANK, 0x0001_0008, [1, 0, 0, 0]), 134);
    }
}
