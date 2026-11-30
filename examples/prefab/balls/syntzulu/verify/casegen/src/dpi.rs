use crate::casegen::{gen_case, SyntzuluCmd};
use crate::latency::{active_groups, cycles, OP_RUN, OP_RUN_BANK};
use std::cell::RefCell;

thread_local! {
    static CURRENT: RefCell<Option<SyntzuluCmd>> = const { RefCell::new(None) };
}

#[no_mangle]
pub extern "C" fn syntzulu_case_load(_seed: u32, index: u32) -> i32 {
    CURRENT.with(|c| *c.borrow_mut() = Some(gen_case(index)));
    0
}

#[no_mangle]
pub extern "C" fn syntzulu_case_cmd(out_ptr: *mut SyntzuluCmd) {
    CURRENT.with(|c| unsafe {
        assert!(!out_ptr.is_null());
        *out_ptr = *c.borrow().as_ref().expect("syntzulu_case_load not called");
    });
}

#[no_mangle]
pub extern "C" fn syntzulu_bemu_cycles(op: u32, rs2: u64) -> u64 {
    let g0 = match op {
        OP_RUN => active_groups((rs2 & 0xffff) as u16),
        OP_RUN_BANK => {
            let from_imm = (rs2 & 8) != 0;
            let frame = if from_imm { ((rs2 >> 16) & 0xffff) as u16 } else { 1 };
            active_groups(frame)
        }
        _ => 0,
    };
    cycles(op, rs2, [g0, 0, 0, 0])
}
