use crate::latency::{OP_ARGMAX, OP_COUNT, OP_ENCODE};
use crate::model::{spike_argmax, spike_count, spike_encode};

pub const MAX_WORDS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpikeIoCmd {
    pub op: u32,
    pub rs2_lo: u32,
    pub op1_bank: u32,
    pub wr_bank: u32,
    pub rob_id: u32,
    pub num_src_words: u32,
    pub num_dst_words: u32,
}

pub struct SpikeIoCase {
    pub cmd: SpikeIoCmd,
    pub src: [u128; MAX_WORDS],
    pub dst: u128,
}

impl SpikeIoCase {
    pub fn src_lo(&self, idx: usize) -> u64 {
        self.src[idx] as u64
    }
    pub fn src_hi(&self, idx: usize) -> u64 {
        (self.src[idx] >> 64) as u64
    }
    pub fn dst_lo(&self) -> u64 {
        self.dst as u64
    }
    pub fn dst_hi(&self) -> u64 {
        (self.dst >> 64) as u64
    }
}

fn lcg(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *state
}

pub fn gen_case(seed: u32, index: u32) -> SpikeIoCase {
    let mut rng = ((seed as u64) << 32) ^ (index as u64).wrapping_mul(0x9e3779b97f4a7c15);
    let op = match index {
        0 => OP_ENCODE,
        1 => OP_ARGMAX,
        2 => OP_COUNT,
        _ => (index % 3) as u32,
    };
    let mut src = [0u128; MAX_WORDS];
    for w in &mut src {
        let lo = lcg(&mut rng) as u128;
        let hi = lcg(&mut rng) as u128;
        *w = lo | (hi << 64);
    }
    let thresh = (lcg(&mut rng) & 0xff) as u8 as i8;
    let (rs2_lo, num_src, result) = match op {
        OP_ENCODE => ((thresh as u8) as u32, 1, spike_encode(src[0], thresh)),
        OP_COUNT => (0, 1, spike_count(src[0])),
        _ => (0, 8, spike_argmax(&src)),
    };
    SpikeIoCase {
        cmd: SpikeIoCmd {
            op,
            rs2_lo,
            op1_bank: 1,
            wr_bank: 2,
            rob_id: index & 7,
            num_src_words: num_src,
            num_dst_words: 1,
        },
        src,
        dst: result as u128,
    }
}
