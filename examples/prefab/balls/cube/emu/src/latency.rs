/// Cycles from command acceptance to a valid response with single-cycle bank
/// responses and no external stalls.
pub fn cycles(mnemonic: &str, blocks: u64, rs2: u64) -> Option<u64> {
    match mnemonic {
        "CLEAR_PE" => Some(1),
        "LOAD_PE" => Some(5),
        "MXMM" => {
            let rows = blocks >> ((rs2 >> 24) & 1);
            let append = (rs2 >> 25) & 1;
            Some(rows + 10 + append)
        }
        "QUANTIZE" => Some(if (rs2 >> 48) & 1 == 0 { 19 } else { 11 }),
        _ => None,
    }
}
