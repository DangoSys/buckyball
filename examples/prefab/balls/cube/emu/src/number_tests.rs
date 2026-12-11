use super::Exact;

fn quantize(values: &[u16; 32], fp4: bool) -> (Vec<u8>, u8) {
    let emax = values
        .iter()
        .map(|bits| ((bits >> 10) & 31) as u8)
        .max()
        .unwrap();
    super::quantize(values, emax, fp4)
}

#[test]
fn intermediate_rounding_is_20_bit_nearest_even_with_sign() {
    for sign in [-1, 1] {
        for (tiny, expected) in [(1, 0), (3, if sign < 0 { 0x8040 } else { 0x0040 })] {
            let mut sum = Exact::default();
            sum.add(sign, 0);
            sum.add(sign * tiny, -20);
            let mut rounded = sum.round20();
            rounded.add(-sign, 0);
            assert_eq!(rounded.fp16(), expected);
        }
    }
}

#[test]
fn intermediate_rounding_handles_carry_into_exponent() {
    let mut sum = Exact::default();
    sum.add((1 << 20) - 1, -19);
    sum.add(1, -20);
    let mut rounded = sum.round20();
    rounded.add(-2, 0);
    assert_eq!(rounded.fp16(), 0);
}

#[test]
fn fp4_pair_rounding_precedes_final_fp16_rounding() {
    let mut sum = Exact::default();
    sum.add(2049, -11);
    sum.add(1, -25);
    assert_eq!(sum.fp16(), 0x3c01);
    assert_eq!(sum.round20().fp16(), 0x3c00);
}

#[test]
fn every_finite_fp16_round_trips_exactly() {
    for bits in 0..=u16::MAX {
        if bits & 0x7c00 == 0x7c00 {
            continue;
        }
        let mut sum = Exact::default();
        sum.add_fp16(bits);
        assert_eq!(
            sum.fp16(),
            if bits & 0x7fff == 0 { 0 } else { bits },
            "{bits:04x}"
        );
    }
}

#[test]
fn fp4_large_cancellation_keeps_acc_and_smallest_product() {
    let mut sum = Exact::default();
    sum.add_fp16(0x0001);
    sum.add(4608, 252);
    sum.add(-4608, 252);
    assert_eq!(sum.fp16(), 0x0001);
    sum.add(-1, -266);
    assert_eq!(sum.fp16(), 0x0001);
}

#[test]
fn rounding_uses_sticky_bits_across_full_scale_range() {
    let mut sum = Exact::default();
    sum.add(1, -25);
    assert_eq!(sum.fp16(), 0);
    sum.add(1, -266);
    assert_eq!(sum.fp16(), 1);
    let mut sum = Exact::default();
    sum.add(3, -25);
    assert_eq!(sum.fp16(), 2);
    let mut sum = Exact::default();
    sum.add(-1, -266);
    assert_eq!(sum.fp16(), 0x8000);
}

#[test]
fn overflow_saturates_with_sign_and_fp4_dots_round_once() {
    for (coefficient, expected) in [(1, 0x7bff), (-1, 0xfbff)] {
        let mut sum = Exact::default();
        sum.add(coefficient, 252);
        assert_eq!(sum.fp16(), expected);
    }
    let mut sum = Exact::default();
    sum.add_fp16(0x3c00);
    sum.add(1, -11);
    sum.add(1, -11);
    assert_eq!(sum.fp16(), 0x3c01);
}

#[test]
fn quantization_keeps_fp4_subnormals_and_flushes_source_subnormals() {
    let mut values = [0x4400; 32]; // Shared scale=1 for FP4.
    values[..6].copy_from_slice(&[0x3800, 0xb800, 0x0001, 0x8001, 0x3400, 0xb400]);
    let (packed, scale) = quantize(&values, true);
    assert_eq!(scale, 127);
    assert_eq!(&packed[..3], &[0x91, 0, 0x80]);
    for fp4 in [false, true] {
        let (codes, scale) = quantize(&[0x83ff; 32], fp4);
        assert_eq!(scale, 127);
        assert!(codes.iter().all(|code| *code == 0));
    }
}

#[test]
fn int8_quantization_has_symmetric_saturation() {
    let mut values = [0x3ff8; 32];
    values[1] = 0xbff8;
    let (codes, scale) = quantize(&values, false);
    assert_eq!(scale, 127);
    assert_eq!(&codes[..2], &[127, (-127i8) as u8]);
}

#[test]
#[should_panic(expected = "NaN/Inf")]
fn nonfinite_quantization_fails() {
    quantize(&[0x7c00; 32], true);
}
