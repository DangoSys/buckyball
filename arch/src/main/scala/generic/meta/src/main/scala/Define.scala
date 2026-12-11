package framework.generic.meta

import chisel3._
import chisel3.util._

// The definitions of the RISC-V instruction set the meta hart is written against.

/** The addresses of the control and status registers. */
object CSR {
  val FFLAGS     = "h001".U(12.W)
  val FRM        = "h002".U(12.W)
  val FCSR       = "h003".U(12.W)
  val SSTATUS    = "h100".U(12.W)
  val SIE        = "h104".U(12.W)
  val STVEC      = "h105".U(12.W)
  val SCOUNTEREN = "h106".U(12.W)
  val SSCRATCH   = "h140".U(12.W)
  val SEPC       = "h141".U(12.W)
  val SCAUSE     = "h142".U(12.W)
  val STVAL      = "h143".U(12.W)
  val SIP        = "h144".U(12.W)
  val SATP       = "h180".U(12.W)
  val MSTATUS    = "h300".U(12.W)
  val MISA       = "h301".U(12.W)
  val MEDELEG    = "h302".U(12.W)
  val MIDELEG    = "h303".U(12.W)
  val MIE        = "h304".U(12.W)
  val MTVEC      = "h305".U(12.W)
  val MCOUNTEREN = "h306".U(12.W)
  val MSCRATCH   = "h340".U(12.W)
  val MEPC       = "h341".U(12.W)
  val MCAUSE     = "h342".U(12.W)
  val MTVAL      = "h343".U(12.W)
  val MIP        = "h344".U(12.W)
  val MCYCLE     = "hb00".U(12.W)
  val MINSTRET   = "hb02".U(12.W)
  val CYCLE      = "hc00".U(12.W)
  val TIME       = "hc01".U(12.W)
  val INSTRET    = "hc02".U(12.W)
  val MVENDORID  = "hf11".U(12.W)
  val MARCHID    = "hf12".U(12.W)
  val MIMPID     = "hf13".U(12.W)
  val MHARTID    = "hf14".U(12.W)
}

/** The privilege levels. */
object Privilege {
  val USER       = "b00".U(2.W)
  val SUPERVISOR = "b01".U(2.W)
  val MACHINE    = "b11".U(2.W)
}

/** The causes of the exceptions. */
object Cause {
  val INSTRUCTION_ACCESS_FAULT = 1.U(6.W)
  val ILLEGAL_INSTRUCTION      = 2.U(6.W)
  val BREAKPOINT               = 3.U(6.W)
  val LOAD_MISALIGNED          = 4.U(6.W)
  val LOAD_ACCESS_FAULT        = 5.U(6.W)
  val STORE_MISALIGNED         = 6.U(6.W)
  val STORE_ACCESS_FAULT       = 7.U(6.W)
  val ECALL_FROM_USER          = 8.U(6.W)
  val ECALL_FROM_SUPERVISOR    = 9.U(6.W)
  val ECALL_FROM_MACHINE       = 11.U(6.W)
  val INSTRUCTION_PAGE_FAULT   = 12.U(6.W)
  val LOAD_PAGE_FAULT          = 13.U(6.W)
  val STORE_PAGE_FAULT         = 15.U(6.W)
}

/** The causes of the interrupts. */
object Interrupt {
  val SUPERVISOR_SOFTWARE = 1.U(6.W)
  val MACHINE_SOFTWARE    = 3.U(6.W)
  val SUPERVISOR_TIMER    = 5.U(6.W)
  val MACHINE_TIMER       = 7.U(6.W)
  val SUPERVISOR_EXTERNAL = 9.U(6.W)
  val MACHINE_EXTERNAL    = 11.U(6.W)
}

/** The state of the floating-point registers in mstatus.FS. */
object FloatState {
  val OFF   = 0.U(2.W)
  val DIRTY = 3.U(2.W)
}

/** The XLEN fields of misa and mstatus. */
object Xlen {
  val RV64 = 2.U(2.W)
}

/** The log2 of the bytes of a memory access. */
object AccessSize {
  val BYTE   = 0.U(2.W)
  val HALF   = 1.U(2.W)
  val WORD   = 2.U(2.W)
  val DOUBLE = 3.U(2.W)
}

/** The levels of an Sv39 page table: a leaf maps a gigapage, a megapage or a page. */
object Level {
  val GIGA = 2.U(2.W)
  val MEGA = 1.U(2.W)
  val PAGE = 0.U(2.W)
}
