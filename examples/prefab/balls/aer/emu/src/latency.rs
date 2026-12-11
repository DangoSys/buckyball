//! Ideal 1-cycle bank cycle model for AerBall, calibrated against Verilator RTL
//! and shared with UVM cycle checks (`bb_blink_cycles`).
pub const OP_RESET: u32 = 0;
pub const OP_CFG: u32 = 1;
pub const OP_RUN: u32 = 2;

/// Cycles from cmdReq handshake to cmdResp valid against an ideal 1-cycle bank.
pub fn cycles(op: u32, rs2: u64, fired_spikes: u64) -> u64 {
    match op {
        OP_RESET => 1,
        OP_CFG => {
            let count = (rs2 >> 18) & 0x3f;
            let beats = count.div_ceil(4).max(1);
            beats + 2
        }
        OP_RUN => {
            let nev = rs2 & 0xffff;
            let emit = ((rs2 >> 48) & 1) != 0;
            let defer = ((rs2 >> 49) & 1) != 0;
            if defer {
                return if nev == 0 { 1 } else { nev + 5 };
            }
            let stream = if nev == 0 { 1 } else { nev + 5 };
            let write_beats = if emit {
                fired_spikes.div_ceil(8) + 1
            } else {
                3
            };
            stream + 1 + fired_spikes + 2 * write_beats
        }
        _ => panic!("aer: unsupported op={op}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibrated_against_verilator_ideal_bank() {
        assert_eq!(cycles(OP_RESET, 0, 0), 1);
        assert_eq!(cycles(OP_CFG, 4 | (4 << 18), 0), 3);
        assert_eq!(cycles(OP_CFG, 10 | (10 << 18), 0), 5);
        assert_eq!(cycles(OP_CFG, 32 | (32 << 18), 0), 10);

        // deferFire = 1 (accumulate-only buckets)
        assert_eq!(cycles(OP_RUN, 1 << 49, 0), 1);
        assert_eq!(cycles(OP_RUN, 1 | (1 << 49), 0), 6);
        assert_eq!(cycles(OP_RUN, 8 | (1 << 49), 0), 13);
        assert_eq!(cycles(OP_RUN, 60 | (1 << 49), 0), 65);

        // deferFire = 0 (fire + leak + writeback)
        assert_eq!(cycles(OP_RUN, 0, 0), 8);
        assert_eq!(cycles(OP_RUN, 1, 0), 13);
        assert_eq!(cycles(OP_RUN, 8, 0), 20);
        assert_eq!(cycles(OP_RUN, 8, 10), 30);
        assert_eq!(cycles(OP_RUN, 8 | (1 << 48), 10), 30);
    }
}
