pub fn spike_encode(row0: u128, thresh: i8) -> u16 {
    let mut mask = 0u16;
    for i in 0..16 {
        let sample = ((row0 >> (i * 8)) as u8) as i8;
        if sample > thresh {
            mask |= 1u16 << i;
        }
    }
    mask
}

pub fn spike_count(row0: u128) -> u16 {
    (row0 as u16).count_ones() as u16
}

pub fn spike_argmax(rows: &[u128; 8]) -> u16 {
    let mut best = i16::MIN as i32;
    let mut winner = 0u16;
    for (r, &word) in rows.iter().enumerate() {
        let lo = (word as u16) as i16 as i32;
        let hi = ((word >> 16) as u16) as i16 as i32;
        let (lane, cand) = if hi > lo { (1u16, hi) } else { (0u16, lo) };
        if cand > best {
            best = cand;
            winner = ((r as u16) << 1) | lane;
        }
    }
    winner
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_and_count_basic() {
        let samples: [i8; 16] = [6, 5, 0, -1, -128, 4, 5, 3, 1, 0, 4, 0, 2, 1, 5, 0];
        let mut word = 0u128;
        for (i, &s) in samples.iter().enumerate() {
            word |= ((s as u8) as u128) << (i * 8);
        }
        assert_eq!(spike_encode(word, 5), 1);
        assert_eq!(spike_count(0x8003), 3);
    }

    #[test]
    fn argmax_negative_tie_breaks_lowest() {
        let mut rows = [0x8000_8000u128; 8];
        rows[1] = 0xffff_8000u128; // index 3 = -1
        rows[6] = 0x8000_ffffu128; // index 12 = -1
        assert_eq!(spike_argmax(&rows), 3);
    }
}
