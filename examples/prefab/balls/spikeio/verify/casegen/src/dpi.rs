use crate::casegen::{gen_case, SpikeIoCase, SpikeIoCmd, MAX_WORDS};
use std::cell::RefCell;

thread_local! {
    static CURRENT: RefCell<Option<SpikeIoCase>> = const { RefCell::new(None) };
}

#[no_mangle]
pub extern "C" fn spikeio_case_load(seed: u32, index: u32) -> i32 {
    let case = gen_case(seed, index);
    CURRENT.with(|c| *c.borrow_mut() = Some(case));
    0
}

fn with_case<F: FnOnce(&SpikeIoCase) -> R, R>(f: F) -> R {
    CURRENT.with(|c| f(c.borrow().as_ref().expect("spikeio_case_load not called")))
}

#[no_mangle]
pub extern "C" fn spikeio_case_cmd(out_ptr: *mut SpikeIoCmd) {
    with_case(|case| unsafe {
        assert!(!out_ptr.is_null());
        *out_ptr = case.cmd;
    });
}

#[no_mangle]
pub extern "C" fn spikeio_case_src_word_lo(word_index: u32) -> u64 {
    assert!((word_index as usize) < MAX_WORDS);
    with_case(|case| case.src_lo(word_index as usize))
}

#[no_mangle]
pub extern "C" fn spikeio_case_src_word_hi(word_index: u32) -> u64 {
    assert!((word_index as usize) < MAX_WORDS);
    with_case(|case| case.src_hi(word_index as usize))
}

#[no_mangle]
pub extern "C" fn spikeio_case_dst_word_lo(_word_index: u32) -> u64 {
    with_case(|case| case.dst_lo())
}

#[no_mangle]
pub extern "C" fn spikeio_case_dst_word_hi(_word_index: u32) -> u64 {
    with_case(|case| case.dst_hi())
}

#[no_mangle]
pub extern "C" fn spikeio_bemu_cycles(op: u32) -> u64 {
    crate::latency::cycles(op)
}
