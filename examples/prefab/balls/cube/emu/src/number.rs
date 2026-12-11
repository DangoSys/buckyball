use std::cmp::Ordering;

// Reference arithmetic uses units of 2^-266. Explicit round20() marks the
// FP4 pair's precision boundary before the separate FP16 accumulation.
#[derive(Default)]
pub(super) struct Exact {
    negative: bool,
    words: [u64; 9],
}

impl Exact {
    pub fn add(&mut self, coefficient: i64, exponent: i32) {
        if coefficient == 0 {
            return;
        }
        let shift = usize::try_from(exponent + 266).expect("cube: exact exponent range");
        let mut term = [0u64; 9];
        let magnitude = coefficient.unsigned_abs();
        assert!(
            shift + 64 - magnitude.leading_zeros() as usize <= 576,
            "cube: exact term range"
        );
        term[shift / 64] = magnitude << (shift % 64);
        if shift % 64 != 0 && shift / 64 + 1 < term.len() {
            term[shift / 64 + 1] = magnitude >> (64 - shift % 64);
        }
        let negative = coefficient < 0;
        if negative == self.negative {
            let mut carry = 0u128;
            for (sum, value) in self.words.iter_mut().zip(term) {
                let value = u128::from(*sum) + u128::from(value) + carry;
                *sum = value as u64;
                carry = value >> 64;
            }
            assert_eq!(carry, 0, "cube: exact sum range");
        } else {
            let order = self.words.iter().rev().cmp(term.iter().rev());
            let mut borrow = false;
            for (sum, value) in self.words.iter_mut().zip(term) {
                let (left, right) = if order == Ordering::Less {
                    (value, *sum)
                } else {
                    (*sum, value)
                };
                let (difference, first) = left.overflowing_sub(right);
                let (difference, second) = difference.overflowing_sub(u64::from(borrow));
                *sum = difference;
                borrow = first || second;
            }
            assert!(!borrow, "cube: exact subtraction range");
            if order == Ordering::Less {
                self.negative = negative;
            }
        }
    }

    pub fn add_fp16(&mut self, bits: u16) {
        self.add(finite(bits), -24);
    }

    pub fn round20(self) -> Self {
        let Some(word) = self.words.iter().rposition(|word| *word != 0) else {
            return self;
        };
        let highest = word * 64 + 63 - self.words[word].leading_zeros() as usize;
        if highest <= 19 {
            return self;
        }
        let shift = highest - 19;
        let coefficient = self.rounded(shift) as i64 * if self.negative { -1 } else { 1 };
        let mut rounded = Self::default();
        rounded.add(coefficient, shift as i32 - 266);
        rounded
    }

    fn rounded(&self, shift: usize) -> u64 {
        let word = shift / 64;
        let offset = shift % 64;
        let mut value = self.words[word] >> offset;
        if offset != 0 && word + 1 < self.words.len() {
            value |= self.words[word + 1] << (64 - offset);
        }
        let half = shift - 1;
        let halfway_bit = self.words[half / 64] & (1 << (half % 64)) != 0;
        let sticky = self.words[..half / 64].iter().any(|word| *word != 0)
            || self.words[half / 64] & ((1 << (half % 64)) - 1) != 0;
        value + u64::from(halfway_bit && (sticky || value & 1 != 0))
    }

    pub fn fp16(&self) -> u16 {
        let Some(word) = self.words.iter().rposition(|word| *word != 0) else {
            return 0;
        };
        let highest = word * 64 + 63 - self.words[word].leading_zeros() as usize;
        let sign = if self.negative { 0x8000 } else { 0 };
        if highest < 252 {
            return sign | self.rounded(242) as u16;
        }
        let mut exponent = highest as i32 - 266;
        if exponent > 15 {
            return sign | 0x7bff;
        }
        let mut significand = self.rounded(highest - 10);
        if significand == 2048 {
            significand = 1024;
            exponent += 1;
        }
        if exponent > 15 {
            return sign | 0x7bff;
        }
        sign | ((exponent + 15) as u16) << 10 | (significand as u16 & 1023)
    }
}

pub(super) fn finite(bits: u16) -> i64 {
    let exponent = (bits >> 10) & 31;
    assert!(exponent != 31, "cube: FP16 NaN/Inf input");
    let fraction = i64::from(bits & 1023);
    let value = if exponent == 0 {
        fraction
    } else {
        (1024 + fraction) << (exponent - 1)
    };
    if bits & 0x8000 != 0 {
        -value
    } else {
        value
    }
}

pub(super) fn fp4(code: u8) -> i64 {
    let half_units = [0, 1, 2, 3, 4, 6, 8, 12][usize::from(code & 7)];
    if code & 8 != 0 {
        -half_units
    } else {
        half_units
    }
}

pub(super) fn quantize(values: &[u16; 32], emax: u8, fp4_format: bool) -> (Vec<u8>, u8) {
    assert!(emax <= 30, "cube: FP16 NaN/Inf input");
    let mut output = vec![0u8; if fp4_format { 16 } else { 32 }];
    if emax == 0 {
        return (output, 127);
    }
    let exponent = i32::from(emax) - 15 - if fp4_format { 2 } else { 0 };
    for (index, bits) in values.iter().copied().enumerate() {
        let value = finite(bits);
        if bits & 0x7c00 == 0 {
            continue;
        }
        let magnitude = value.unsigned_abs();
        if fp4_format {
            let unit = 1u64 << (23 + exponent);
            let code = (0..8usize)
                .min_by_key(|code| {
                    let level = [0, 1, 2, 3, 4, 6, 8, 12][*code] * unit;
                    (magnitude.abs_diff(level), code & 1)
                })
                .unwrap() as u8;
            let code = code | if bits & 0x8000 != 0 { 8 } else { 0 };
            output[index / 2] |= code << ((index % 2) * 4);
        } else {
            let shift = (18 + exponent) as u32;
            let quotient = magnitude >> shift;
            let remainder = magnitude & ((1 << shift) - 1);
            let halfway = 1 << (shift - 1);
            let rounded = quotient
                + u64::from(remainder > halfway || (remainder == halfway && quotient & 1 != 0));
            let signed = rounded.min(127) as i16 * if bits & 0x8000 != 0 { -1 } else { 1 };
            output[index] = signed as i8 as u8;
        }
    }
    (output, (exponent + 127) as u8)
}

#[cfg(test)]
#[path = "number_tests.rs"]
mod tests;
