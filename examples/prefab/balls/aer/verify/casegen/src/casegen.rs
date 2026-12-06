//! Pure-Rust golden reference model and deterministic case generator for AerBall.

pub const LANE_WIDTH: usize = 32;

#[derive(Clone, Debug)]
pub struct AerGolden {
    pub num_neurons: usize,
    pub num_hidden: usize,
    pub vm: [i32; LANE_WIDTH],
    pub thresh: [u16; LANE_WIDTH],
    pub leak: [u8; LANE_WIDTH],
    pub class_counts: [u32; 16],
    pub output_spikes: u32,
    pub last_fired: u64,
}

impl Default for AerGolden {
    fn default() -> Self {
        Self {
            num_neurons: 10,
            num_hidden: 0,
            vm: [0; LANE_WIDTH],
            thresh: [150; LANE_WIDTH],
            leak: [5; LANE_WIDTH],
            class_counts: [0; 16],
            output_spikes: 0,
            last_fired: 0,
        }
    }
}

impl AerGolden {
    pub fn reset(&mut self) {
        self.vm = [0; LANE_WIDTH];
        self.class_counts = [0; 16];
        self.output_spikes = 0;
        self.last_fired = 0;
    }

    pub fn config(&mut self, nn: usize, nh: usize, thresh: u16, leak: u8) {
        self.num_neurons = nn.min(LANE_WIDTH);
        self.num_hidden = nh.min(LANE_WIDTH);
        for i in 0..self.num_neurons {
            self.thresh[i] = thresh;
            self.leak[i] = leak;
            self.vm[i] = 0;
        }
        self.last_fired = 0;
    }

    /// Accumulate `num_events` of weight `w_per_lane` into active lanes.
    pub fn run_uniform_bucket(&mut self, num_events: usize, w_per_lane: i8, defer: bool) -> [u32; 12] {
        for _ in 0..num_events {
            for j in 0..self.num_neurons {
                self.vm[j] = (self.vm[j] + w_per_lane as i32).clamp(-2048, 2047);
            }
        }
        let mut fired = 0u64;
        if !defer {
            for j in 0..self.num_neurons {
                let v = self.vm[j];
                if v >= 0 && v >= self.thresh[j] as i32 {
                    self.vm[j] = 0;
                    fired += 1;
                    if j >= self.num_hidden {
                        let cls = j - self.num_hidden;
                        if cls < 16 {
                            self.class_counts[cls] = self.class_counts[cls].wrapping_add(1);
                        }
                        self.output_spikes = self.output_spikes.wrapping_add(1);
                    }
                } else {
                    let lk = self.leak[j] as i32;
                    self.vm[j] = if v >= 0 { (v - lk).max(0) } else { (v + lk).min(0) };
                }
            }
        }
        self.last_fired = fired;
        let mut out = [0u32; 12];
        out[..10].copy_from_slice(&self.class_counts[..10]);
        out[10] = 0;
        out[11] = self.output_spikes;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::latency;

    #[test]
    fn three_bucket_spike_bucketing_matches_rtl() {
        let mut g = AerGolden::default();
        g.config(10, 0, 150, 5);
        g.run_uniform_bucket(60, 1, true);
        assert_eq!(g.vm[0], 60);
        assert_eq!(g.last_fired, 0);
        g.run_uniform_bucket(60, 1, true);
        assert_eq!(g.vm[0], 120);
        let out = g.run_uniform_bucket(60, 1, false);
        assert_eq!(g.vm[0], 0);
        assert_eq!(g.last_fired, 10);
        assert_eq!(out[0], 1);
        assert_eq!(out[11], 10);
        assert_eq!(latency::cycles(latency::OP_RUN, 60 | (1 << 49), 0), 65);
        assert_eq!(latency::cycles(latency::OP_RUN, 60, 10), 82);
    }
}
