use super::cube::Cube;

#[test]
fn collecting_copies_acc_and_instances_have_private_state() {
    let mut first = Cube::default();
    let second = Cube::default();
    for tile in 0..8 {
        first.acc.fill(0x3c00 + tile);
        first.append();
    }
    first.acc.fill(0);
    for row in &first.q {
        for (index, value) in row.iter().enumerate() {
            assert_eq!(*value, 0x3c00 + (index / 4) as u16);
        }
    }
    assert_eq!(second.collected, 0);
    assert!(!second.initialized);
    assert_eq!(second.emax, [0; 4]);
    assert_eq!(first.emax, [15; 4]);
}

#[test]
fn emax_keeps_each_rows_early_peak_and_resets_on_consumption() {
    let mut cube = Cube::default();
    for tile in 0..8 {
        cube.acc.fill(0);
        for row in 0..4 {
            if tile == row * 2 {
                cube.acc[row * 4] = 0x3c00 + (row as u16) * 0x400;
            }
        }
        cube.append();
    }
    assert_eq!(cube.emax, [15, 16, 17, 18]);
    assert_eq!(cube.quantized(false).1, [127, 128, 129, 130]);
    let saved = cube.q;
    cube.consume();
    assert_eq!(cube.collected, 0);
    assert_eq!(cube.emax, [0; 4]);
    assert_eq!(cube.q, saved);
    cube.acc.fill(0x83ff);
    for _ in 0..8 {
        cube.append();
    }
    let (elements, scales) = cube.quantized(true);
    assert_eq!(scales, [127; 4]);
    assert!(elements.iter().all(|element| *element == 0));
}

#[test]
#[should_panic(expected = "Q is full")]
fn ninth_append_fails() {
    let mut cube = Cube::default();
    for _ in 0..9 {
        cube.append();
    }
}

#[test]
#[should_panic(expected = "requires eight collected tiles")]
fn partial_quantization_fails() {
    Cube::default().quantized(false);
}
