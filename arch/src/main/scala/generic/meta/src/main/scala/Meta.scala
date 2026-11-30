package framework.generic.meta

import chisel3._
import chisel3.experimental.hierarchy.{instantiable, public, Instance, Instantiate}
import chisel3.util._
import framework.generic.contract.hlink.HartInterrupts
import framework.generic.decoder._
import Instructions._
import UOp._

case class MetaParam(hartId: Int, resetVector: BigInt)

/** mstatus, field by field from bit 63 down to bit 0. */
class Mstatus extends Bundle {
  val sd        = Bool()
  val reserved4 = UInt(25.W)
  val mbe       = Bool()
  val sbe       = Bool()
  val sxl       = UInt(2.W)
  val uxl       = UInt(2.W)
  val reserved3 = UInt(9.W)
  val tsr       = Bool()
  val tw        = Bool()
  val tvm       = Bool()
  val mxr       = Bool()
  val sum       = Bool()
  val mprv      = Bool()
  val xs        = UInt(2.W)
  val fs        = UInt(2.W)
  val mpp       = UInt(2.W)
  val vs        = UInt(2.W)
  val spp       = Bool()
  val mpie      = Bool()
  val ube       = Bool()
  val spie      = Bool()
  val reserved2 = Bool()
  val mie       = Bool()
  val reserved1 = Bool()
  val sie       = Bool()
  val reserved0 = Bool()
}

/** mip, mie and mideleg, field by field from bit 63 down to bit 0. */
class InterruptBits extends Bundle {
  val reserved6          = UInt(52.W)
  val machineExternal    = Bool()
  val reserved5          = Bool()
  val supervisorExternal = Bool()
  val reserved4          = Bool()
  val machineTimer       = Bool()
  val reserved3          = Bool()
  val supervisorTimer    = Bool()
  val reserved2          = Bool()
  val machineSoftware    = Bool()
  val reserved1          = Bool()
  val supervisorSoftware = Bool()
  val reserved0          = Bool()
}

class CounterEnable extends Bundle {
  val reserved = UInt(61.W)
  val instret  = Bool()
  val time     = Bool()
  val cycle    = Bool()
}

class Fcsr extends Bundle {
  val reserved = UInt(56.W)
  val rounding = UInt(3.W)
  val flags    = UInt(5.W)
}

class Satp extends Bundle {

  class SatpMode extends Bundle {
    val bits   = UInt(4.W)
    def isBare = bits === 0.U
    def isSv39 = bits === 8.U
  }

  val mode = new SatpMode
  val asid = UInt(16.W)
  val ppn  = UInt(44.W)
}

class Retirement extends Bundle {
  val pc          = UInt(64.W)
  val instruction = UInt(32.W)
  val integer     = Bool()
  val floating    = Bool()
  val destination = UInt(5.W)
  val data        = UInt(64.W)
}

/**
 * The meta hart: a complete RISC-V hart (RV64GC, M/S/U, Sv39) in which every kind of
 * concurrency is one.
 *
 *   ILP     one instruction at a time: `fetch`.
 *   MLP     one memory access outstanding: `access`.
 *   TLP     one context: `pc`, `gpr`, `fpr` and the privileged registers.
 *   SIMT    one thread per instruction: it executes on the one `gpr` and the one `fpr`.
 *   SIMD    one value per instruction: the other standard instructions leave through `simd`.
 *   custom  no custom instruction: they leave through `custom`.
 */
@instantiable
class Meta(mp: MetaParam) extends Module {

  @public
  val io = IO(new Bundle {
    val interrupts = Input(new HartInterrupts)
    val mtime      = Input(UInt(64.W))
    val fetch      = new Fetch
    val access     = new Access
    val custom     = new Extension
    val simd       = new Extension
    val retire     = Valid(new Retirement)
  })

  val decoder:    Instance[Decoder]    = Instantiate(new Decoder)
  val integer:    Instance[Integer]    = Instantiate(new Integer)
  val multiplier: Instance[Multiplier] = Instantiate(new Multiplier)
  val divider:    Instance[Divider]    = Instantiate(new Divider)
  val loadStore:  Instance[LoadStore]  = Instantiate(new LoadStore)
  val fpu:        Instance[Floating]   = Instantiate(new Floating)

//===--------------------------------------------------------------------------------===//
// Context Regs
//===--------------------------------------------------------------------------------===//
  val pc         = RegInit(mp.resetVector.U(64.W))
  val gpr        = RegInit(VecInit(Seq.fill(32)(0.U(64.W))))
  val fpr        = RegInit(VecInit(Seq.fill(32)(0.U(64.W))))
  val privilege  = RegInit(Privilege.MACHINE)
  val mstatus    = RegInit(0.U.asTypeOf(new Mstatus))
  val mie        = RegInit(0.U.asTypeOf(new InterruptBits))
  val mip        = RegInit(0.U.asTypeOf(new InterruptBits))
  val mideleg    = RegInit(0.U.asTypeOf(new InterruptBits))
  val medeleg    = RegInit(0.U(64.W))
  val mcounteren = RegInit(0.U.asTypeOf(new CounterEnable))
  val scounteren = RegInit(0.U.asTypeOf(new CounterEnable))
  val satp       = RegInit(0.U.asTypeOf(new Satp))
  val fcsr       = RegInit(0.U.asTypeOf(new Fcsr))
  val mcycle     = RegInit(0.U(64.W))
  val minstret   = RegInit(0.U(64.W))
  val mtvec      = RegInit(0.U(64.W))
  val mscratch   = RegInit(0.U(64.W))
  val mepc       = RegInit(0.U(64.W))
  val mcause     = RegInit(0.U(64.W))
  val mtval      = RegInit(0.U(64.W))
  val stvec      = RegInit(0.U(64.W))
  val sscratch   = RegInit(0.U(64.W))
  val sepc       = RegInit(0.U(64.W))
  val scause     = RegInit(0.U(64.W))
  val stval      = RegInit(0.U(64.W))

//===--------------------------------------------------------------------------------===//
//
//===--------------------------------------------------------------------------------===//
  val begin :: fetching :: execute :: Nil = Enum(3)
  val state                               = RegInit(begin)
  val rawInst                             = RegInit(0.U(32.W))
  val fetched                             = io.fetch.response
  val reply                               = io.access.response
  val data                                = reply.bits.data

  decoder.io.instruction := rawInst
  val uop        = decoder.io.uop
  val compressed = uop.compressed
  val inst       = uop.instruction
  val known      = uop.known
  val rdWrite    = uop.rdWrite
  val memRead    = uop.memRead
  val memWrite   = uop.memWrite
  val rdAddr     = uop.rdAddr
  val rs1Addr    = uop.rs1Addr
  val rs2Addr    = uop.rs2Addr
  val rs3Addr    = uop.rs3Addr
  val imm        = uop.imm
  val funct3     = inst(14, 12)
  val csrAddr    = inst(31, 20)
  val isFloat    = uop.unit === FloatingUnit
  // x0 is never written, so it reads as zero.
  val rs1        = MuxLookup(uop.rs1Read, 0.U(64.W))(Seq(GprRead -> gpr(rs1Addr), FprRead -> fpr(rs1Addr)))
  val rs2        = MuxLookup(uop.rs2Read, 0.U(64.W))(Seq(GprRead -> gpr(rs2Addr), FprRead -> fpr(rs2Addr)))
  val rs3        = MuxLookup(uop.rs3Read, 0.U(64.W))(Seq(GprRead -> gpr(rs3Addr), FprRead -> fpr(rs3Addr)))
  val sequential = pc + Mux(compressed, 2.U, 4.U)

  integer.io.uop := uop
  integer.io.pc  := pc
  integer.io.rs1 := rs1
  integer.io.rs2 := rs2
  val jump     = integer.io.jump
  val jumpAddr = integer.io.jumpAddr

  multiplier.io.uop := uop
  multiplier.io.rs1 := rs1
  multiplier.io.rs2 := rs2

  divider.io.uop := uop
  divider.io.rs1 := rs1
  divider.io.rs2 := rs2

  // An atomic reads and then writes; `storing` is its second half.
  val storing = RegInit(false.B)
  val loaded  = RegInit(0.U(64.W))
  loadStore.io.uop    := uop
  loadStore.io.rs1    := rs1
  loadStore.io.rs2    := rs2
  loadStore.io.loaded := Mux(storing, loaded, data)
  val memAddr = loadStore.io.address
  val memData = loadStore.io.store

  fpu.io.uop      := uop
  fpu.io.start    := state === execute && isFloat && mstatus.fs =/= FloatState.OFF
  fpu.io.rs1      := rs1
  fpu.io.rs2      := rs2
  fpu.io.rs3      := rs3
  fpu.io.rounding := fcsr.rounding

  val rdData = MuxLookup(uop.unit, 0.U(64.W))(Seq(
    IntegerUnit    -> integer.io.data,
    MultiplierUnit -> multiplier.io.data,
    DividerUnit    -> divider.io.data,
    LoadStoreUnit  -> loadStore.io.data,
    FloatingUnit   -> fpu.io.data
  ))

  val CsrWrite   = true.B
  val NoCsrWrite = false.B
  // What a control and status register instruction reads, before it writes.
  val csrOld     = Wire(UInt(64.W))

  // format: off
  val csrWrite :: csrData :: Nil = ListLookup(inst, List(NoCsrWrite, 0.U(64.W)), Array(
    //             csr write                  csr data
    CSRRW  -> List(CsrWrite,                  rs1),
    CSRRS  -> List(rs1Addr =/= Register.ZERO, csrOld | rs1),
    CSRRC  -> List(rs1Addr =/= Register.ZERO, csrOld & ~rs1),
    CSRRWI -> List(CsrWrite,                  imm),
    CSRRSI -> List(rs1Addr =/= Register.ZERO, csrOld | imm),
    CSRRCI -> List(rs1Addr =/= Register.ZERO, csrOld & ~imm)
  ))
  // format: on

  // ---- How the instruction ends: it is done, or it traps. Unless said otherwise below, a
  //      done instruction writes what its row says and continues where its row says.
  val done      = WireDefault(false.B)
  val next      = WireDefault(Mux(jump.asBool, jumpAddr, sequential))
  val writeGpr  = WireDefault(rdWrite === GprWrite)
  val writeFpr  = WireDefault(rdWrite === FprWrite)
  val result    = WireDefault(rdData)
  val trap      = WireDefault(false.B)
  val interrupt = WireDefault(false.B)
  val cause     = WireDefault(Cause.ILLEGAL_INSTRUCTION)
  val about     = WireDefault(ZEXT(rawInst))
  def raise(code: UInt, address: UInt): Unit = { trap := true.B; cause := code; about := address }
  def illegal(): Unit = trap := true.B

  // ---- Memory: the load and the store of the instruction.
  val reservation     = RegInit(0.U.asTypeOf(Valid(UInt(64.W))))
  val isLr            = LR === inst
  val isSc            = SC === inst
  val isFloatMem      = FLW === inst || FLD === inst || FSW === inst || FSD === inst
  val accessing       = WireDefault(false.B)
  val reading         = memRead.asBool && !storing
  // The two low bits of funct3 are the log2 of the bytes a load, a store or an atomic accesses.
  val size            = funct3(1, 0)
  val bytes           = 1.U(4.W) << size
  val misaligned      = (memAddr & (bytes - 1.U)) =/= 0.U
  val reserved        = reservation.valid && reservation.bits === memAddr
  // Only an instruction that just loads reports the faults of a load.
  val loadFaults      = memRead.asBool && !memWrite.asBool
  val misalignedCause = Mux(loadFaults, Cause.LOAD_MISALIGNED, Cause.STORE_MISALIGNED)
  val accessCause     = Mux(loadFaults, Cause.LOAD_ACCESS_FAULT, Cause.STORE_ACCESS_FAULT)
  val pageCause       = Mux(loadFaults, Cause.LOAD_PAGE_FAULT, Cause.STORE_PAGE_FAULT)
  io.access.flush                          := false.B
  io.access.request.valid                  := accessing
  io.access.request.bits.kind              := Mux(reading, AccessKind.load, AccessKind.store)
  io.access.request.bits.address           := memAddr
  io.access.request.bits.size              := size
  io.access.request.bits.data              := memData
  io.access.request.bits.context.privilege := Mux(
    mstatus.mprv && privilege === Privilege.MACHINE,
    mstatus.mpp,
    privilege
  )
  io.access.request.bits.context.satp      := satp
  io.access.request.bits.context.sum       := mstatus.sum
  io.access.request.bits.context.mxr       := mstatus.mxr

  io.fetch.request.valid                  := state === fetching
  io.fetch.request.bits.pc                := pc
  io.fetch.request.bits.context.privilege := privilege
  io.fetch.request.bits.context.satp      := satp
  io.fetch.request.bits.context.sum       := mstatus.sum
  io.fetch.request.bits.context.mxr       := mstatus.mxr

  // ---- The control and status registers.
  // mstatus as software reads it: SD summarises FS, and both XLENs are 64.
  val mstatusRead = WireDefault(mstatus)
  mstatusRead.sd  := mstatus.fs === FloatState.DIRTY
  mstatusRead.sxl := Xlen.RV64
  mstatusRead.uxl := Xlen.RV64
  // sstatus is the part of mstatus that S mode sees.
  val sstatusRead = WireDefault(0.U.asTypeOf(new Mstatus))
  sstatusRead.sd   := mstatusRead.sd
  sstatusRead.uxl  := mstatusRead.uxl
  sstatusRead.mxr  := mstatus.mxr
  sstatusRead.sum  := mstatus.sum
  sstatusRead.fs   := mstatus.fs
  sstatusRead.spp  := mstatus.spp
  sstatusRead.spie := mstatus.spie
  sstatusRead.sie  := mstatus.sie
  // The pending interrupts: the lines of the machine level, and what software raised.
  val pending = WireDefault(mip)
  pending.machineExternal    := io.interrupts.external
  pending.machineTimer       := io.interrupts.timer
  pending.machineSoftware    := io.interrupts.software
  pending.supervisorExternal := io.interrupts.supervisorExternal || mip.supervisorExternal
  // misa: RV64 with these extensions, one bit per letter.
  val extensions = "IMAFDCSU".map(letter => BigInt(1) << (letter - 'A')).sum.U(26.W)
  val misa       = Cat(Xlen.RV64, 0.U(36.W), extensions)

  val registers = Seq(
    CSR.FFLAGS     -> fcsr.flags,
    CSR.FRM        -> fcsr.rounding,
    CSR.FCSR       -> fcsr.asUInt,
    CSR.SSTATUS    -> sstatusRead.asUInt,
    CSR.SIE        -> (mie.asUInt & mideleg.asUInt),
    CSR.STVEC      -> stvec,
    CSR.SCOUNTEREN -> scounteren.asUInt,
    CSR.SSCRATCH   -> sscratch,
    CSR.SEPC       -> sepc,
    CSR.SCAUSE     -> scause,
    CSR.STVAL      -> stval,
    CSR.SIP        -> (pending.asUInt & mideleg.asUInt),
    CSR.SATP       -> satp.asUInt,
    CSR.MSTATUS    -> mstatusRead.asUInt,
    CSR.MISA       -> misa,
    CSR.MEDELEG    -> medeleg,
    CSR.MIDELEG    -> mideleg.asUInt,
    CSR.MIE        -> mie.asUInt,
    CSR.MTVEC      -> mtvec,
    CSR.MCOUNTEREN -> mcounteren.asUInt,
    CSR.MSCRATCH   -> mscratch,
    CSR.MEPC       -> mepc,
    CSR.MCAUSE     -> mcause,
    CSR.MTVAL      -> mtval,
    CSR.MIP        -> pending.asUInt,
    CSR.MCYCLE     -> mcycle,
    CSR.MINSTRET   -> minstret,
    CSR.CYCLE      -> mcycle,
    CSR.TIME       -> io.mtime,
    CSR.INSTRET    -> minstret,
    CSR.MVENDORID  -> 0.U,
    CSR.MARCHID    -> 0.U,
    CSR.MIMPID     -> 0.U,
    CSR.MHARTID    -> mp.hartId.U
  )

  csrOld := MuxLookup(csrAddr, 0.U(64.W))(registers)

  // An access is refused when the register does not exist, needs a higher privilege, is
  // read-only and written, or is hidden from this mode.
  val csrExists     = registers.map { case (address, _) => csrAddr === address }.reduce(_ || _)
  val csrPrivilege  = csrAddr(9, 8)
  val csrReadOnly   = csrAddr(11, 10).andR
  val isCsr         = CSRRW === inst || CSRRS === inst || CSRRC === inst ||
    CSRRWI === inst || CSRRSI === inst || CSRRCI === inst
  val csrIsFloat    = csrAddr === CSR.FFLAGS || csrAddr === CSR.FRM || csrAddr === CSR.FCSR
  val cycleHidden   = privilege =/= Privilege.MACHINE && !mcounteren.cycle ||
    privilege === Privilege.USER && !scounteren.cycle
  val timeHidden    = privilege =/= Privilege.MACHINE && !mcounteren.time ||
    privilege === Privilege.USER && !scounteren.time
  val instretHidden = privilege =/= Privilege.MACHINE && !mcounteren.instret ||
    privilege === Privilege.USER && !scounteren.instret

  val csrRefused = !csrExists || csrPrivilege > privilege || csrReadOnly && csrWrite.asBool ||
    csrIsFloat && mstatus.fs === FloatState.OFF ||
    csrAddr === CSR.SATP && privilege === Privilege.SUPERVISOR && mstatus.tvm ||
    csrAddr === CSR.CYCLE && cycleHidden || csrAddr === CSR.TIME && timeHidden ||
    csrAddr === CSR.INSTRET && instretHidden

  mcycle              := mcycle + 1.U
  when(done)(minstret := minstret + 1.U)
  // The write of a control and status register instruction that was accepted.
  val csrUpdate = WireDefault(false.B)
  when(csrUpdate) {
    val status = csrData.asTypeOf(new Mstatus)
    val bits   = csrData.asTypeOf(new InterruptBits)
    val enable = csrData.asTypeOf(new CounterEnable)
    val float  = csrData.asTypeOf(new Fcsr)
    switch(csrAddr) {
      is(CSR.FFLAGS) { fcsr.flags := float.flags; mstatus.fs := FloatState.DIRTY }
      is(CSR.FRM) { fcsr.rounding := csrData(2, 0); mstatus.fs := FloatState.DIRTY }
      is(CSR.FCSR) { fcsr.flags := float.flags; fcsr.rounding := float.rounding; mstatus.fs := FloatState.DIRTY }
      is(CSR.SSTATUS) {
        mstatus.sie  := status.sie
        mstatus.spie := status.spie
        mstatus.spp  := status.spp
        mstatus.fs   := status.fs
        mstatus.sum  := status.sum
        mstatus.mxr  := status.mxr
      }
      is(CSR.MSTATUS) {
        mstatus.sie  := status.sie
        mstatus.spie := status.spie
        mstatus.spp  := status.spp
        mstatus.fs   := status.fs
        mstatus.sum  := status.sum
        mstatus.mxr  := status.mxr
        mstatus.mie  := status.mie
        mstatus.mpie := status.mpie
        mstatus.mprv := status.mprv
        mstatus.tvm  := status.tvm
        mstatus.tw   := status.tw
        mstatus.tsr  := status.tsr
        val legal =
          status.mpp === Privilege.USER || status.mpp === Privilege.SUPERVISOR || status.mpp === Privilege.MACHINE
        when(legal)(mstatus.mpp := status.mpp)
      }
      // S mode sees and changes only the interrupts delegated to it.
      is(CSR.SIE) {
        when(mideleg.supervisorExternal)(mie.supervisorExternal := bits.supervisorExternal)
        when(mideleg.supervisorTimer)(mie.supervisorTimer       := bits.supervisorTimer)
        when(mideleg.supervisorSoftware)(mie.supervisorSoftware := bits.supervisorSoftware)
      }
      is(CSR.SIP)(when(mideleg.supervisorSoftware)(mip.supervisorSoftware := bits.supervisorSoftware))
      is(CSR.MIE) {
        mie.machineExternal    := bits.machineExternal
        mie.machineTimer       := bits.machineTimer
        mie.machineSoftware    := bits.machineSoftware
        mie.supervisorExternal := bits.supervisorExternal
        mie.supervisorTimer    := bits.supervisorTimer
        mie.supervisorSoftware := bits.supervisorSoftware
      }
      is(CSR.MIP) {
        mip.supervisorExternal := bits.supervisorExternal
        mip.supervisorTimer    := bits.supervisorTimer
        mip.supervisorSoftware := bits.supervisorSoftware
      }
      is(CSR.MIDELEG) {
        mideleg.supervisorExternal := bits.supervisorExternal
        mideleg.supervisorTimer    := bits.supervisorTimer
        mideleg.supervisorSoftware := bits.supervisorSoftware
      }
      is(CSR.MEDELEG)(medeleg   := csrData)
      is(CSR.SCOUNTEREN) {
        scounteren.cycle   := enable.cycle
        scounteren.time    := enable.time
        scounteren.instret := enable.instret
      }
      is(CSR.MCOUNTEREN) {
        mcounteren.cycle   := enable.cycle
        mcounteren.time    := enable.time
        mcounteren.instret := enable.instret
      }
      // A write of a translation mode this hart does not have changes nothing.
      is(CSR.SATP) {
        val table = csrData.asTypeOf(new Satp)
        when(table.mode.isBare || table.mode.isSv39) {
          satp.mode := table.mode
          satp.ppn  := table.ppn
        }
      }
      // The low bit of a trap vector selects the vectored mode; the next bit is reserved.
      is(CSR.STVEC)(stvec       := Cat(csrData(63, 2), 0.U(1.W), csrData(0)))
      is(CSR.MTVEC)(mtvec       := Cat(csrData(63, 2), 0.U(1.W), csrData(0)))
      // An instruction address is even.
      is(CSR.SEPC)(sepc         := Cat(csrData(63, 1), 0.U(1.W)))
      is(CSR.MEPC)(mepc         := Cat(csrData(63, 1), 0.U(1.W)))
      is(CSR.SSCRATCH)(sscratch := csrData)
      is(CSR.MSCRATCH)(mscratch := csrData)
      is(CSR.SCAUSE)(scause     := csrData)
      is(CSR.MCAUSE)(mcause     := csrData)
      is(CSR.STVAL)(stval       := csrData)
      is(CSR.MTVAL)(mtval       := csrData)
      is(CSR.MCYCLE)(mcycle     := csrData)
      is(CSR.MINSTRET)(minstret := csrData)
    }
  }

  // ---- Interrupts. M mode takes an interrupt unless it is delegated to S mode; each mode can
  //      mask only its own, and a lower mode never masks a higher one's.
  val machineOpen    = privilege =/= Privilege.MACHINE || mstatus.mie
  val supervisorOpen = privilege === Privilege.USER || privilege === Privilege.SUPERVISOR && mstatus.sie

  // Each source: its cause, whether it is pending and enabled, whether S mode takes it.
  // The highest priority is first.
  val sources = Seq(
    (Interrupt.MACHINE_EXTERNAL, pending.machineExternal && mie.machineExternal, false.B),
    (Interrupt.MACHINE_SOFTWARE, pending.machineSoftware && mie.machineSoftware, false.B),
    (Interrupt.MACHINE_TIMER, pending.machineTimer && mie.machineTimer, false.B),
    (Interrupt.SUPERVISOR_EXTERNAL, pending.supervisorExternal && mie.supervisorExternal, mideleg.supervisorExternal),
    (Interrupt.SUPERVISOR_SOFTWARE, pending.supervisorSoftware && mie.supervisorSoftware, mideleg.supervisorSoftware),
    (Interrupt.SUPERVISOR_TIMER, pending.supervisorTimer && mie.supervisorTimer, mideleg.supervisorTimer)
  )

  val taken          = sources.map { case (_, ready, delegated) => ready && Mux(delegated, supervisorOpen, machineOpen) }
  val interruptCause = PriorityMux(taken, sources.map { case (code, _, _) => code })
  val interruptTaken = taken.reduce(_ || _)
  val interruptReady = sources.map { case (_, ready, _) => ready }.reduce(_ || _)

  // ---- custom and SIMD: an instruction the decoder does not know leaves, and comes back done
  //      or refused. The custom opcodes go to `custom`, everything else to `simd`.
  val leaves    = !known
  val rawOpcode = rawInst(6, 0)
  val isCustom  = rawOpcode === Opcode.CUSTOM_0 || rawOpcode === Opcode.CUSTOM_1 ||
    rawOpcode === Opcode.CUSTOM_2 || rawOpcode === Opcode.CUSTOM_3
  val answer    = Mux(isCustom, io.custom.response, io.simd.response)
  for ((port, selected) <- Seq(io.custom -> isCustom, io.simd -> !isCustom)) {
    port.request.valid            := state === execute && leaves && selected
    port.request.bits.instruction := rawInst
    port.request.bits.pc          := pc
    port.request.bits.rs1         := rs1
    port.request.bits.rs2         := rs2
    port.request.bits.context     := io.access.request.bits.context
  }

  // ---- The order of things.
  switch(state) {
    is(begin) {
      when(interruptTaken) { raise(interruptCause, 0.U); interrupt := true.B }
        .otherwise(state := fetching)
    }
    is(fetching) {
      when(fetched.valid) {
        when(fetched.bits.fault === Fault.access)(raise(Cause.INSTRUCTION_ACCESS_FAULT, fetched.bits.address))
          .elsewhen(fetched.bits.fault === Fault.page)(raise(Cause.INSTRUCTION_PAGE_FAULT, fetched.bits.address))
          .otherwise { rawInst := fetched.bits.instruction; state := execute }
      }
    }
    is(execute) {
      when(leaves) {
        // Not an instruction of this hart: whoever takes it gives the result, or refuses it.
        when(answer.valid) {
          when(answer.bits.illegal)(illegal()).otherwise {
            done := true.B; writeGpr := answer.bits.write; result := answer.bits.data
          }
        }
      }.elsewhen(isFloat) {
        when(mstatus.fs === FloatState.OFF || fpu.io.done && fpu.io.illegal)(illegal())
          .elsewhen(fpu.io.done)(done := true.B)
      }.elsewhen(ECALL === inst) {
        raise(
          MuxLookup(privilege, Cause.ECALL_FROM_MACHINE)(Seq(
            Privilege.USER       -> Cause.ECALL_FROM_USER,
            Privilege.SUPERVISOR -> Cause.ECALL_FROM_SUPERVISOR
          )),
          0.U
        )
      }.elsewhen(EBREAK === inst) {
        raise(Cause.BREAKPOINT, pc)
      }.elsewhen(MRET === inst) {
        when(privilege =/= Privilege.MACHINE)(illegal()).otherwise {
          done                                                 := true.B
          next                                                 := mepc
          privilege                                            := mstatus.mpp
          mstatus.mie                                          := mstatus.mpie
          mstatus.mpie                                         := true.B
          mstatus.mpp                                          := Privilege.USER
          when(mstatus.mpp =/= Privilege.MACHINE)(mstatus.mprv := false.B)
        }
      }.elsewhen(SRET === inst) {
        when(privilege === Privilege.USER || privilege === Privilege.SUPERVISOR && mstatus.tsr)(illegal()).otherwise {
          done         := true.B
          next         := sepc
          privilege    := Mux(mstatus.spp, Privilege.SUPERVISOR, Privilege.USER)
          mstatus.sie  := mstatus.spie
          mstatus.spie := true.B
          mstatus.spp  := false.B
          mstatus.mprv := false.B
        }
      }.elsewhen(WFI === inst) {
        // A wfi is done once an interrupt is pending and enabled, which the hart then takes or not.
        when(privilege =/= Privilege.MACHINE && mstatus.tw)(illegal()).otherwise(done := interruptReady)
      }.elsewhen(SFENCE_VMA === inst) {
        when(privilege === Privilege.USER || privilege === Privilege.SUPERVISOR && mstatus.tvm)(illegal())
          .otherwise { done := true.B; io.access.flush := true.B }
      }.elsewhen(FENCE === inst) {
        done := true.B; io.access.flush := true.B
      }.elsewhen(isCsr) {
        when(csrRefused)(illegal()).otherwise { done := true.B; result := csrOld; csrUpdate := csrWrite }
      }.elsewhen(memRead.asBool || memWrite.asBool) {
        when(isFloatMem && mstatus.fs === FloatState.OFF)(illegal())
          .elsewhen(misaligned)(raise(misalignedCause, memAddr))
          .elsewhen(isSc && !reserved) { done := true.B; result := StoreConditional.FAILED }
          .otherwise {
            accessing := true.B
            when(reply.valid) {
              when(reply.bits.fault === Fault.access)(raise(accessCause, memAddr))
                .elsewhen(reply.bits.fault === Fault.page)(raise(pageCause, memAddr))
                .elsewhen(memRead.asBool && memWrite.asBool && !storing) { loaded := data; storing := true.B }
                .otherwise(done := true.B)
            }
          }
      }.otherwise {
        // Everything else is done in this cycle with what its row says.
        done := true.B
      }
    }
  }

  // ---- The instruction is done.
  when(done) {
    pc                                                     := next
    state                                                  := begin
    storing                                                := false.B
    when(writeGpr && rdAddr =/= Register.ZERO)(gpr(rdAddr) := result)
    when(writeFpr)(fpr(rdAddr)                             := result)
    when(writeFpr || isFloat)(mstatus.fs                   := FloatState.DIRTY)
    when(isFloat)(fcsr.flags                               := fcsr.flags | fpu.io.flags)
    when(isLr) { reservation.valid := true.B; reservation.bits := memAddr }
    when(isSc)(reservation.valid                           := false.B)
  }

  // ---- The instruction traps. The trap goes to S mode when it is delegated and comes from
  //      S or U mode, to M mode otherwise.
  val delegated = privilege =/= Privilege.MACHINE && Mux(interrupt, mideleg.asUInt, medeleg)(cause)
  val vector    = Mux(delegated, stvec, mtvec)
  val base      = Cat(vector(63, 2), 0.U(2.W))
  val vectored  = vector(0)
  val code      = Cat(interrupt, ZEXT(cause, 63))
  when(trap) {
    when(delegated) {
      sepc         := pc
      scause       := code
      stval        := about
      mstatus.spie := mstatus.sie
      mstatus.sie  := false.B
      mstatus.spp  := privilege === Privilege.SUPERVISOR
      privilege    := Privilege.SUPERVISOR
    }.otherwise {
      mepc         := pc
      mcause       := code
      mtval        := about
      mstatus.mpie := mstatus.mie
      mstatus.mie  := false.B
      mstatus.mpp  := privilege
      privilege    := Privilege.MACHINE
    }
    // In the vectored mode, an interrupt enters four bytes further for each cause.
    pc                := Mux(vectored && interrupt, base + Cat(cause, 0.U(2.W)), base)
    state             := begin
    storing           := false.B
    reservation.valid := false.B
  }

  io.retire.valid            := done
  io.retire.bits.pc          := pc
  io.retire.bits.instruction := inst
  io.retire.bits.integer     := writeGpr && rdAddr =/= Register.ZERO
  io.retire.bits.floating    := writeFpr
  io.retire.bits.destination := rdAddr
  io.retire.bits.data        := result
}

/** A page table entry of Sv39, field by field from bit 63 down to bit 0. */
class PageTableEntry extends Bundle {
  val reserved = UInt(10.W)
  val ppn2     = UInt(26.W)
  val ppn1     = UInt(9.W)
  val ppn0     = UInt(9.W)
  val software = UInt(2.W)
  val dirty    = Bool()
  val accessed = Bool()
  val global   = Bool()
  val user     = Bool()
  val execute  = Bool()
  val write    = Bool()
  val read     = Bool()
  val valid    = Bool()
}

/** A virtual address of Sv39: three table indices and the offset in the page. */
class VirtualAddress extends Bundle {
  val upper  = UInt(25.W)
  val vpn2   = UInt(9.W)
  val vpn1   = UInt(9.W)
  val vpn0   = UInt(9.W)
  val offset = UInt(12.W)
}

/**
 * ILP of degree one. The instruction is fetched when it is asked for, 16 bits and then the other
 * 16 if it has them: nothing is fetched ahead and nothing is kept.
 */
@instantiable
class Fetcher extends Module {

  @public
  val io = IO(new Bundle {
    val fetch  = Flipped(new Fetch)
    val access = new Access
  })

  val low :: high :: Nil = Enum(2)
  val state              = RegInit(low)
  val lowHalf            = RegInit(0.U(16.W))
  val reply              = io.access.response
  val half               = reply.bits.data(15, 0)
  val address            = io.fetch.request.bits.pc + Mux(state === low, 0.U, 2.U)
  // A fault ends the fetch at the half that has it.
  val last               = state === high || half(1, 0) =/= Length.LONG || reply.bits.fault =/= Fault.none

  io.access.flush                := false.B
  io.access.request.valid        := io.fetch.request.valid
  io.access.request.bits.kind    := AccessKind.fetch
  io.access.request.bits.address := address
  io.access.request.bits.size    := AccessSize.HALF
  io.access.request.bits.data    := 0.U
  io.access.request.bits.context := io.fetch.request.bits.context

  io.fetch.response.valid            := reply.valid && last
  io.fetch.response.bits.instruction := Mux(state === low, half, Cat(half, lowHalf))
  io.fetch.response.bits.fault       := reply.bits.fault
  io.fetch.response.bits.address     := address

  when(reply.valid) {
    lowHalf := half
    state   := Mux(last, low, high)
  }
}

/**
 * MLP of degree one. An access is translated by walking the page table, every time, and then
 * performed: one bus transaction after another, nothing kept in between.
 */
@instantiable
class Direct extends Module {

  @public
  val io = IO(new Bundle {
    val access = Flipped(new Access)
    val bus    = new Bus
  })

  val request = io.access.request.bits
  val context = request.context
  val virtual = request.address.asTypeOf(new VirtualAddress)
  val reply   = io.bus.response
  val entry   = reply.bits.data.asTypeOf(new PageTableEntry)

  val idle :: walk :: data :: Nil = Enum(3)
  val state                       = RegInit(idle)
  val level                       = RegInit(0.U(2.W))
  val table                       = RegInit(0.U(44.W))
  val physical                    = RegInit(0.U(56.W))

  // M mode is never translated, and the others only when satp says Sv39.
  val translated = context.satp.mode.isSv39 && context.privilege =/= Privilege.MACHINE
  // The bits above a 39-bit virtual address must all equal its top bit.
  val canonical  = virtual.upper === Fill(25, virtual.vpn2(8))
  val index      = MuxLookup(level, virtual.vpn0)(Seq(Level.GIGA -> virtual.vpn2, Level.MEGA -> virtual.vpn1))

  // Whether the entry lets this access through.
  val leaf      = entry.read || entry.execute
  val malformed = !entry.valid || !entry.read && entry.write || entry.reserved =/= 0.U
  val isUser    = context.privilege === Privilege.USER

  val permitted = MuxLookup(request.kind, false.B)(Seq(
    AccessKind.fetch -> entry.execute,
    AccessKind.load  -> (entry.read || context.mxr && entry.execute),
    AccessKind.store -> entry.write
  ))

  // A user page is for U mode, and for S mode's data when SUM is set; any other page is not for U mode.
  val reachable = Mux(entry.user, isUser || context.sum && request.kind =/= AccessKind.fetch, !isUser)
  // This hart does not set the accessed and dirty bits: an access that would is a page fault.
  val recorded  = entry.accessed && (entry.dirty || request.kind =/= AccessKind.store)

  // A leaf above the last level maps a large page, whose low page numbers must be zero.
  val aligned = MuxLookup(level, true.B)(Seq(
    Level.GIGA -> (entry.ppn1 === 0.U && entry.ppn0 === 0.U),
    Level.MEGA -> (entry.ppn0 === 0.U)
  ))

  val allowed = permitted && reachable && recorded && aligned

  io.bus.request.valid        := state === walk && canonical || state === data
  io.bus.request.bits.write   := state === data && request.kind === AccessKind.store
  io.bus.request.bits.address := Mux(state === walk, Cat(table, index, 0.U(3.W)), physical)
  io.bus.request.bits.size    := Mux(state === walk, AccessSize.DOUBLE, request.size)
  io.bus.request.bits.data    := request.data

  io.access.response.valid      := false.B
  io.access.response.bits.data  := reply.bits.data
  io.access.response.bits.fault := Fault.none

  def respond(fault: Fault.Type): Unit = {
    io.access.response.valid := true.B; io.access.response.bits.fault := fault; state := idle
  }

  switch(state) {
    is(idle) {
      when(io.access.request.valid) {
        level    := Level.GIGA
        table    := context.satp.ppn
        physical := request.address
        state    := Mux(translated, walk, data)
      }
    }
    is(walk) {
      when(!canonical)(respond(Fault.page))
      when(reply.valid) {
        when(reply.bits.error)(respond(Fault.access))
          .elsewhen(malformed)(respond(Fault.page))
          .elsewhen(leaf && !allowed)(respond(Fault.page))
          .elsewhen(!leaf && level === Level.PAGE)(respond(Fault.page))
          .elsewhen(leaf) {
            // The address supplies the page numbers below the level of the leaf.
            physical := Cat(
              entry.ppn2,
              Mux(level === Level.GIGA, virtual.vpn1, entry.ppn1),
              Mux(level === Level.PAGE, entry.ppn0, virtual.vpn0),
              virtual.offset
            )
            state    := data
          }
          .otherwise {
            table := Cat(entry.ppn2, entry.ppn1, entry.ppn0)
            level := level - 1.U
          }
      }
    }
    is(data) {
      when(reply.valid)(respond(Mux(reply.bits.error, Fault.access, Fault.none)))
    }
  }
}

/** The meta hart with nothing attached: degree-one fetch and memory, no custom block, no SIMD block. */
@instantiable
class Hart(mp: MetaParam) extends Module {

  @public
  val io = IO(new Bundle {
    val interrupts = Input(new HartInterrupts)
    val mtime      = Input(UInt(64.W))
    val bus        = new Bus
    val retire     = Valid(new Retirement)
  })

  val meta:    Instance[Meta]    = Instantiate(new Meta(mp))
  val fetcher: Instance[Fetcher] = Instantiate(new Fetcher)
  val memory:  Instance[Direct]  = Instantiate(new Direct)
  meta.io.interrupts := io.interrupts
  meta.io.mtime      := io.mtime
  fetcher.io.fetch <> meta.io.fetch
  io.bus <> memory.io.bus
  io.retire          := meta.io.retire

  // The fetch and the access of the instruction are never at the same time: they share `memory`.
  val fetching = fetcher.io.access.request.valid
  memory.io.access.request         := Mux(fetching, fetcher.io.access.request, meta.io.access.request)
  memory.io.access.flush           := meta.io.access.flush
  fetcher.io.access.response.valid := memory.io.access.response.valid && fetching
  fetcher.io.access.response.bits  := memory.io.access.response.bits
  meta.io.access.response.valid    := memory.io.access.response.valid && !fetching
  meta.io.access.response.bits     := memory.io.access.response.bits

  // Nobody takes the instructions the meta hart hands out: they are illegal.
  for (port <- Seq(meta.io.custom, meta.io.simd)) {
    port.response.valid        := port.request.valid
    port.response.bits.illegal := true.B
    port.response.bits.write   := false.B
    port.response.bits.data    := 0.U
  }
}

// The interfaces. Every one works the same way: the request is held, unchanged, until its response.

/** Whose access it is: the privilege it runs at and the page table it goes through. */
class Context extends Bundle {
  val privilege = UInt(2.W)
  val satp      = new Satp
  val sum       = Bool()
  val mxr       = Bool()
}

object AccessKind extends ChiselEnum {
  val fetch, load, store = Value
}

object Fault extends ChiselEnum {
  val none, access, page = Value
}

class AccessRequest extends Bundle {
  val kind    = AccessKind()
  val address = UInt(64.W)
  val size    = UInt(2.W)
  val data    = UInt(64.W)
  val context = new Context
}

class AccessResponse extends Bundle {
  val data  = UInt(64.W)
  val fault = Fault()
}

class FetchRequest extends Bundle {
  val pc      = UInt(64.W)
  val context = new Context
}

class FetchResponse extends Bundle {
  // As fetched: a 16-bit instruction is the low half.
  val instruction = UInt(32.W)
  val fault       = Fault()
  // Where the fault is: an instruction can lie across two pages.
  val address     = UInt(64.W)
}

/** ILP: the instruction at `pc`. The meta hart asks for one at a time. */
class Fetch extends Bundle {
  val request  = Valid(new FetchRequest)
  val response = Flipped(Valid(new FetchResponse))
}

/** MLP: one memory access by virtual address. The meta hart has one outstanding at a time. */
class Access extends Bundle {
  val request  = Valid(new AccessRequest)
  val response = Flipped(Valid(new AccessResponse))
  // The program changed what addresses mean or hold (sfence.vma, fence, fence.i).
  val flush    = Output(Bool())
}

class ExtensionRequest extends Bundle {
  val instruction = UInt(32.W)
  val pc          = UInt(64.W)
  val rs1         = UInt(64.W)
  val rs2         = UInt(64.W)
  val context     = new Context
}

class ExtensionResponse extends Bundle {
  val illegal = Bool()
  val write   = Bool()
  val data    = UInt(64.W)
}

/**
 * custom and SIMD: an instruction the meta hart does not have, handed out in program order.
 * `custom` gets the custom opcodes, `simd` every other one: the standard extensions.
 */
class Extension extends Bundle {
  val request  = Valid(new ExtensionRequest)
  val response = Flipped(Valid(new ExtensionResponse))
}

class BusRequest extends Bundle {
  val write   = Bool()
  val address = UInt(56.W)
  val size    = UInt(2.W)
  val data    = UInt(64.W)
}

class BusResponse extends Bundle {
  val data  = UInt(64.W)
  val error = Bool()
}

/** One physical read or write of up to eight bytes; the data is in the low bytes. */
class Bus extends Bundle {
  val request  = Valid(new BusRequest)
  val response = Flipped(Valid(new BusResponse))
}
