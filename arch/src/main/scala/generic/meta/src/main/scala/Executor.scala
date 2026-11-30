package framework.generic.meta

import chisel3._
import chisel3.experimental.hierarchy.{instantiable, public}
import chisel3.util._
import framework.generic.decoder._
import Instructions._

// The units that compute what an instruction gives. Each takes the uOp and the registers the uOp
// says the instruction reads, and has one row for each instruction it computes. None keeps
// anything from one instruction to the next, so whoever executes several instructions at once has
// as many of each unit as it wants.

/** The rounding modes; DYNAMIC takes the mode from fcsr. */
object Rounding {
  val LAST    = "b100".U(3.W)
  val DYNAMIC = "b111".U(3.W)
}

/** What a store-conditional writes to rd. */
object StoreConditional {
  val SUCCEEDED = 0.U(64.W)
  val FAILED    = 1.U(64.W)
}

@instantiable
class Integer extends Module {

  @public
  val io = IO(new Bundle {
    val uop      = Input(new UOp)
    val pc       = Input(UInt(64.W))
    val rs1      = Input(UInt(64.W))
    val rs2      = Input(UInt(64.W))
    val data     = Output(UInt(64.W))
    val jump     = Output(Bool())
    val jumpAddr = Output(UInt(64.W))
  })

  val inst       = io.uop.instruction
  val imm        = io.uop.imm
  val pc         = io.pc
  val rs1        = io.rs1
  val rs2        = io.rs2
  val sequential = pc + Mux(io.uop.compressed, 2.U, 4.U)

  def word(a: UInt): UInt = SEXT(a(31, 0))
  def less(a: UInt, b: UInt): Bool = a.asSInt < b.asSInt
  def sll(a:  UInt, b: UInt): UInt = (a << b)(63, 0)
  def srl(a:  UInt, b: UInt): UInt = a >> b
  def sra(a:  UInt, b: UInt): UInt = (a.asSInt >> b).asUInt

  val rs1w       = SEXT(rs1(31, 0))
  val rs1u       = ZEXT(rs1(31, 0))
  // A jalr drops the low bit of its target.
  val jalrTarget = Cat((rs1 + imm)(63, 1), 0.U(1.W))
  val Jump       = true.B
  val NoJump     = false.B

  // format: off
  val nothing = List(0.U(64.W), NoJump, 0.U(64.W))
  val data :: jump :: jumpAddr :: Nil = ListLookup(inst, nothing, Array(
    //            data                        jump             jump address
    LUI   -> List(imm,                        NoJump,          0.U),
    AUIPC -> List(pc + imm,                   NoJump,          0.U),
    JAL   -> List(sequential,                 Jump,            pc + imm),
    JALR  -> List(sequential,                 Jump,            jalrTarget),
    BEQ   -> List(0.U,                        rs1 === rs2,     pc + imm),
    BNE   -> List(0.U,                        rs1 =/= rs2,     pc + imm),
    BLT   -> List(0.U,                        less(rs1, rs2),  pc + imm),
    BGE   -> List(0.U,                        !less(rs1, rs2), pc + imm),
    BLTU  -> List(0.U,                        rs1 < rs2,       pc + imm),
    BGEU  -> List(0.U,                        rs1 >= rs2,      pc + imm),
    ADDI  -> List(rs1 + imm,                  NoJump,          0.U),
    SLTI  -> List(less(rs1, imm),             NoJump,          0.U),
    SLTIU -> List(rs1 < imm,                  NoJump,          0.U),
    XORI  -> List(rs1 ^ imm,                  NoJump,          0.U),
    ORI   -> List(rs1 | imm,                  NoJump,          0.U),
    ANDI  -> List(rs1 & imm,                  NoJump,          0.U),
    SLLI  -> List(sll(rs1, imm(5, 0)),        NoJump,          0.U),
    SRLI  -> List(srl(rs1, imm(5, 0)),        NoJump,          0.U),
    SRAI  -> List(sra(rs1, imm(5, 0)),        NoJump,          0.U),
    ADD   -> List(rs1 + rs2,                  NoJump,          0.U),
    SUB   -> List(rs1 - rs2,                  NoJump,          0.U),
    SLL   -> List(sll(rs1, rs2(5, 0)),        NoJump,          0.U),
    SLT   -> List(less(rs1, rs2),             NoJump,          0.U),
    SLTU  -> List(rs1 < rs2,                  NoJump,          0.U),
    XOR   -> List(rs1 ^ rs2,                  NoJump,          0.U),
    SRL   -> List(srl(rs1, rs2(5, 0)),        NoJump,          0.U),
    SRA   -> List(sra(rs1, rs2(5, 0)),        NoJump,          0.U),
    OR    -> List(rs1 | rs2,                  NoJump,          0.U),
    AND   -> List(rs1 & rs2,                  NoJump,          0.U),
    ADDIW -> List(word(rs1 + imm),            NoJump,          0.U),
    SLLIW -> List(word(sll(rs1, imm(4, 0))),  NoJump,          0.U),
    SRLIW -> List(word(srl(rs1u, imm(4, 0))), NoJump,          0.U),
    SRAIW -> List(word(sra(rs1w, imm(4, 0))), NoJump,          0.U),
    ADDW  -> List(word(rs1 + rs2),            NoJump,          0.U),
    SUBW  -> List(word(rs1 - rs2),            NoJump,          0.U),
    SLLW  -> List(word(sll(rs1, rs2(4, 0))),  NoJump,          0.U),
    SRLW  -> List(word(srl(rs1u, rs2(4, 0))), NoJump,          0.U),
    SRAW  -> List(word(sra(rs1w, rs2(4, 0))), NoJump,          0.U)
  ))
  // format: on

  io.data     := data
  io.jump     := jump.asBool
  io.jumpAddr := jumpAddr
}

@instantiable
class Multiplier extends Module {

  @public
  val io = IO(new Bundle {
    val uop  = Input(new UOp)
    val rs1  = Input(UInt(64.W))
    val rs2  = Input(UInt(64.W))
    val data = Output(UInt(64.W))
  })

  val inst = io.uop.instruction
  val rs1  = io.rs1
  val rs2  = io.rs2

  def word(a:   UInt): UInt = SEXT(a(31, 0))
  def mul(a:    UInt, b: UInt): UInt = (a * b)(63, 0)
  def mulh(a:   UInt, b: UInt): UInt = (a.asSInt * b.asSInt).asUInt(127, 64)
  def mulhsu(a: UInt, b: UInt): UInt = (a.asSInt * Cat(0.U(1.W), b).asSInt).asUInt(127, 64)
  def mulhu(a:  UInt, b: UInt): UInt = (a * b)(127, 64)

  // format: off
  io.data := Lookup(inst, 0.U(64.W), Seq(
    MUL    -> mul(rs1, rs2),
    MULH   -> mulh(rs1, rs2),
    MULHSU -> mulhsu(rs1, rs2),
    MULHU  -> mulhu(rs1, rs2),
    MULW   -> word(mul(rs1, rs2))
  ))
  // format: on
}

@instantiable
class Divider extends Module {

  @public
  val io = IO(new Bundle {
    val uop  = Input(new UOp)
    val rs1  = Input(UInt(64.W))
    val rs2  = Input(UInt(64.W))
    val data = Output(UInt(64.W))
  })

  val inst = io.uop.instruction
  val rs1  = io.rs1
  val rs2  = io.rs2

  def word(a: UInt): UInt = SEXT(a(31, 0))
  // Division by zero gives all ones, and the remainder the dividend.
  def div(a:  UInt, b: UInt): UInt = Mux(b === 0.U, ~0.U(64.W), (a.asSInt / b.asSInt).asUInt(63, 0))
  def divu(a: UInt, b: UInt): UInt = Mux(b === 0.U, ~0.U(64.W), a / b)
  def remu(a: UInt, b: UInt): UInt = Mux(b === 0.U, a, a % b)

  // The signed remainder takes the sign of the dividend; it is formed from the magnitudes.
  def rem(a: UInt, b: UInt): UInt = {
    val magnitude = Mux(a(63), 0.U - a, a) % Mux(b(63), 0.U - b, b)
    Mux(b === 0.U, a, Mux(a(63), 0.U - magnitude, magnitude))
  }

  // The operands of a 32-bit form, sign- and zero-extended.
  val rs1w = SEXT(rs1(31, 0))
  val rs2w = SEXT(rs2(31, 0))
  val rs1u = ZEXT(rs1(31, 0))
  val rs2u = ZEXT(rs2(31, 0))

  // format: off
  io.data := Lookup(inst, 0.U(64.W), Seq(
    DIV   -> div(rs1, rs2),
    DIVU  -> divu(rs1, rs2),
    REM   -> rem(rs1, rs2),
    REMU  -> remu(rs1, rs2),
    DIVW  -> word(div(rs1w, rs2w)),
    DIVUW -> word(divu(rs1u, rs2u)),
    REMW  -> word(rem(rs1w, rs2w)),
    REMUW -> word(remu(rs1u, rs2u))
  ))
  // format: on
}

/** Only the address and the data: the access itself is made by whoever has the unit. */
@instantiable
class LoadStore extends Module {

  @public
  val io = IO(new Bundle {
    val uop     = Input(new UOp)
    val rs1     = Input(UInt(64.W))
    val rs2     = Input(UInt(64.W))
    val loaded  = Input(UInt(64.W))
    val address = Output(UInt(64.W))
    val store   = Output(UInt(64.W))
    val data    = Output(UInt(64.W))
  })

  val inst   = io.uop.instruction
  val imm    = io.uop.imm
  val rs1    = io.rs1
  val rs2    = io.rs2
  val loaded = io.loaded

  def less(a: UInt, b: UInt): Bool = a.asSInt < b.asSInt

  // An atomic works on what it loaded and on rs2, both of the width of the instruction.
  val isWord  = inst(14, 12) === Funct3.WORD
  val before  = Mux(isWord, SEXT(loaded(31, 0)), loaded)
  val source  = Mux(isWord, SEXT(rs2(31, 0)), rs2)
  val beforeU = Mux(isWord, ZEXT(loaded(31, 0)), loaded)
  val sourceU = Mux(isWord, ZEXT(rs2(31, 0)), rs2)

  // format: off
  val nothing = List(0.U(64.W), 0.U(64.W), 0.U(64.W))
  val data :: address :: store :: Nil = ListLookup(inst, nothing, Array(
    //              data                        address    store
    LB      -> List(SEXT(loaded(7, 0)),         rs1 + imm, 0.U),
    LH      -> List(SEXT(loaded(15, 0)),        rs1 + imm, 0.U),
    LW      -> List(SEXT(loaded(31, 0)),        rs1 + imm, 0.U),
    LD      -> List(loaded,                     rs1 + imm, 0.U),
    LBU     -> List(ZEXT(loaded(7, 0)),         rs1 + imm, 0.U),
    LHU     -> List(ZEXT(loaded(15, 0)),        rs1 + imm, 0.U),
    LWU     -> List(ZEXT(loaded(31, 0)),        rs1 + imm, 0.U),
    SB      -> List(0.U,                        rs1 + imm, rs2),
    SH      -> List(0.U,                        rs1 + imm, rs2),
    SW      -> List(0.U,                        rs1 + imm, rs2),
    SD      -> List(0.U,                        rs1 + imm, rs2),
    LR      -> List(before,                     rs1,       0.U),
    SC      -> List(StoreConditional.SUCCEEDED, rs1,       rs2),
    AMOSWAP -> List(before,                     rs1,       source),
    AMOADD  -> List(before,                     rs1,       before + source),
    AMOXOR  -> List(before,                     rs1,       before ^ source),
    AMOAND  -> List(before,                     rs1,       before & source),
    AMOOR   -> List(before,                     rs1,       before | source),
    AMOMIN  -> List(before,                     rs1,       Mux(less(before, source), before, source)),
    AMOMAX  -> List(before,                     rs1,       Mux(less(before, source), source, before)),
    AMOMINU -> List(before,                     rs1,       Mux(beforeU < sourceU, before, source)),
    AMOMAXU -> List(before,                     rs1,       Mux(beforeU < sourceU, source, before)),
    FLW     -> List(Floating.box(loaded),       rs1 + imm, 0.U),
    FLD     -> List(loaded,                     rs1 + imm, 0.U),
    FSW     -> List(0.U,                        rs1 + imm, rs2),
    FSD     -> List(0.U,                        rs1 + imm, rs2)
  ))
  // format: on

  io.data    := data
  io.address := address
  io.store   := store
}

/** IEEE 754 formats: the widths of the exponent and of the significand with its hidden bit. */
object FloatFormat {
  val singleExponent    = 8
  val singleSignificand = 24
  val doubleExponent    = 11
  val doubleSignificand = 53
}

/** Every result one floating-point format can give, each formed by its own hardfloat unit. */
class FloatUnits(
  exponent:    Int,
  significand: Int,
  a:           UInt,
  b:           UInt,
  c:           UInt,
  integer:     UInt,
  mode:        UInt,
  divide:      Bool,
  root:        Bool) {
  import hardfloat._

  val width    = exponent + significand
  val tininess = consts.tininess_afterRounding
  def recode(value: UInt): UInt = recFNFromFN(exponent, significand, value)
  def ieee(value:   UInt): UInt = fNFromRecFN(exponent, significand, value)
  def sign(value:   UInt): Bool = value(width - 1)
  def isNan(value:  UInt): Bool = value(width - 2, significand - 1).andR && value(significand - 2, 0).orR
  val ra = recode(a)
  val rb = recode(b)
  val rc = recode(c)

  // a + b and a - b.
  def add(subtract: Boolean): (UInt, UInt) = {
    val unit = Module(new AddRecFN(exponent, significand))
    unit.io.subOp          := subtract.B
    unit.io.a              := ra
    unit.io.b              := rb
    unit.io.roundingMode   := mode
    unit.io.detectTininess := tininess
    (ieee(unit.io.out), unit.io.exceptionFlags)
  }

  val (sum, sumFlags)               = add(subtract = false)
  val (difference, differenceFlags) = add(subtract = true)

  // a * b.
  val multiplier = Module(new MulRecFN(exponent, significand))
  multiplier.io.a              := ra
  multiplier.io.b              := rb
  multiplier.io.roundingMode   := mode
  multiplier.io.detectTininess := tininess
  val product      = ieee(multiplier.io.out)
  val productFlags = multiplier.io.exceptionFlags

  // a * b + c, with the product negated or c subtracted.
  def fused(negateProduct: Boolean, subtract: Boolean): (UInt, UInt) = {
    val unit = Module(new MulAddRecFN(exponent, significand))
    unit.io.op             := Cat(negateProduct.B, subtract.B)
    unit.io.a              := ra
    unit.io.b              := rb
    unit.io.c              := rc
    unit.io.roundingMode   := mode
    unit.io.detectTininess := tininess
    (ieee(unit.io.out), unit.io.exceptionFlags)
  }

  val (madd, maddFlags)   = fused(negateProduct = false, subtract = false)
  val (msub, msubFlags)   = fused(negateProduct = false, subtract = true)
  val (nmsub, nmsubFlags) = fused(negateProduct = true, subtract = false)
  val (nmadd, nmaddFlags) = fused(negateProduct = true, subtract = true)

  // a / b and the square root of a: several cycles, `divided` when the result is there.
  val divider = Module(new DivSqrtRecFN_small(exponent, significand, 0))
  divider.io.inValid        := divide || root
  divider.io.sqrtOp         := root
  divider.io.a              := ra
  divider.io.b              := rb
  divider.io.roundingMode   := mode
  divider.io.detectTininess := tininess
  val quotient      = ieee(divider.io.out)
  val quotientFlags = divider.io.exceptionFlags
  val divided       = divider.io.outValid_div || divider.io.outValid_sqrt

  // Comparisons: `<` and `<=` signal on any NaN, `==`, the minimum and the maximum only on a
  // signaling one.
  def compare(signaling: Boolean): CompareRecFN = {
    val unit = Module(new CompareRecFN(exponent, significand))
    unit.io.a         := ra
    unit.io.b         := rb
    unit.io.signaling := signaling.B
    unit
  }

  val ordered      = compare(signaling = true)
  val quiet        = compare(signaling = false)
  val lessThan     = ordered.io.lt
  val lessOrEqual  = ordered.io.lt || ordered.io.eq
  val orderedFlags = ordered.io.exceptionFlags
  val equal        = quiet.io.eq
  val quietFlags   = quiet.io.exceptionFlags
  // The canonical NaN: the exponent all ones and the top bit of the fraction.
  val nan          = Cat(0.U(1.W), Fill(exponent, 1.U(1.W)), 1.U(1.W), 0.U((significand - 2).W))
  // Of two equal zeros the negative one is the smaller; one NaN gives the other operand.
  val aIsSmaller   = quiet.io.lt || quiet.io.eq && sign(a)
  val aIsLarger    = quiet.io.gt || quiet.io.eq && !sign(a)
  val minimum      = Mux(isNan(a) && isNan(b), nan, Mux(isNan(a), b, Mux(isNan(b), a, Mux(aIsSmaller, a, b))))
  val maximum      = Mux(isNan(a) && isNan(b), nan, Mux(isNan(a), b, Mux(isNan(b), a, Mux(aIsLarger, a, b))))

  // a with the sign of b, with the opposite sign, and with the two signs exclusive-ored.
  val magnitude   = a(width - 2, 0)
  val signCopied  = Cat(sign(b), magnitude)
  val signNegated = Cat(!sign(b), magnitude)
  val signXored   = Cat(sign(a) ^ sign(b), magnitude)

  // To an integer of 32 or 64 bits, signed or unsigned; the 32-bit ones are sign-extended.
  // An invalid or an overflowing conversion raises the invalid flag, an inexact one the inexact.
  def toInteger(bits: Int, signed: Boolean): (UInt, UInt) = {
    val unit = Module(new RecFNToIN(exponent, significand, bits))
    unit.io.in           := ra
    unit.io.roundingMode := mode
    unit.io.signedOut    := signed.B
    val invalid :: overflow :: inexact :: Nil = unit.io.intExceptionFlags.asBools.reverse.toList
    (SEXT(unit.io.out), Cat(invalid || overflow, false.B, false.B, false.B, inexact))
  }

  val (toW, toWFlags)   = toInteger(bits = 32, signed = true)
  val (toWU, toWUFlags) = toInteger(bits = 32, signed = false)
  val (toL, toLFlags)   = toInteger(bits = 64, signed = true)
  val (toLU, toLUFlags) = toInteger(bits = 64, signed = false)

  // From an integer of 32 or 64 bits, signed or unsigned.
  def fromInteger(value: UInt, signed: Boolean): (UInt, UInt) = {
    val unit = Module(new INToRecFN(64, exponent, significand))
    unit.io.signedIn       := signed.B
    unit.io.in             := value
    unit.io.roundingMode   := mode
    unit.io.detectTininess := tininess
    (ieee(unit.io.out), unit.io.exceptionFlags)
  }

  val (fromW, fromWFlags)   = fromInteger(SEXT(integer(31, 0)), signed = true)
  val (fromWU, fromWUFlags) = fromInteger(ZEXT(integer(31, 0)), signed = false)
  val (fromL, fromLFlags)   = fromInteger(integer, signed = true)
  val (fromLU, fromLUFlags) = fromInteger(integer, signed = false)

  // The class of a, one bit each: from bit 0, negative infinity, normal, subnormal and zero,
  // then positive zero, subnormal, normal and infinity, then signaling and quiet NaN.
  val exponentField = a(width - 2, significand - 1)
  val fraction      = a(significand - 2, 0)
  val isZero        = !exponentField.orR && !fraction.orR
  val isSubnormal   = !exponentField.orR && fraction.orR
  val isNormal      = exponentField.orR && !exponentField.andR
  val isInfinity    = exponentField.andR && !fraction.orR
  val isQuiet       = isNan(a) && fraction(significand - 2)
  val isSignaling   = isNan(a) && !fraction(significand - 2)

  val classes = ZEXT(Cat(
    isQuiet,
    isSignaling,
    !sign(a) && isInfinity,
    !sign(a) && isNormal,
    !sign(a) && isSubnormal,
    !sign(a) && isZero,
    sign(a) && isZero,
    sign(a) && isSubnormal,
    sign(a) && isNormal,
    sign(a) && isInfinity
  ))

}

object Floating {
  import FloatFormat._

  // A single-precision value sits in the low half of an f register, under 32 ones.
  def box(value: UInt): UInt = Cat(Fill(32, 1.U(1.W)), value(31, 0))

  // An f register that does not hold a boxed value reads as the canonical NaN.
  def unbox(value: UInt): UInt = {
    val nan = Cat(0.U(1.W), Fill(singleExponent, 1.U(1.W)), 1.U(1.W), 0.U((singleSignificand - 2).W))
    Mux(value(63, 32).andR, value(31, 0), nan)
  }

}

/** The F and D computations. Division and square root take several cycles; the rest take one. */
@instantiable
class Floating extends Module {
  import FloatFormat._
  import Floating.{box, unbox}
  import hardfloat._

  @public
  val io = IO(new Bundle {
    val uop      = Input(new UOp)
    // Held while the instruction executes, until `done`.
    val start    = Input(Bool())
    val rs1      = Input(UInt(64.W))
    val rs2      = Input(UInt(64.W))
    val rs3      = Input(UInt(64.W))
    val rounding = Input(UInt(3.W))
    val done     = Output(Bool())
    val illegal  = Output(Bool())
    val data     = Output(UInt(64.W))
    val flags    = Output(UInt(5.W))
  })

  val inst  = io.uop.instruction
  // The rounding mode is in the instruction, or in fcsr when the instruction says DYNAMIC.
  val field = inst(14, 12)
  val mode  = Mux(field === Rounding.DYNAMIC, io.rounding, field)

  // A division or a square root is started once and then waited for.
  val busy    = RegInit(false.B)
  val begin   = io.start && !busy && !io.illegal
  val divideS = FDIV_S === inst
  val rootS   = FSQRT_S === inst
  val divideD = FDIV_D === inst
  val rootD   = FSQRT_D === inst
  val isSlow  = divideS || rootS || divideD || rootD

  val single = new FloatUnits(
    singleExponent,
    singleSignificand,
    unbox(io.rs1),
    unbox(io.rs2),
    unbox(io.rs3),
    io.rs1,
    mode,
    begin && divideS,
    begin && rootS
  )

  val double = new FloatUnits(
    doubleExponent,
    doubleSignificand,
    io.rs1,
    io.rs2,
    io.rs3,
    io.rs1,
    mode,
    begin && divideD,
    begin && rootD
  )

  val finished = single.divided || double.divided
  when(begin && isSlow)(busy := true.B)
  when(finished)(busy        := false.B)

  // Between the two formats.
  val widen  = Module(new RecFNToRecFN(singleExponent, singleSignificand, doubleExponent, doubleSignificand))
  val narrow = Module(new RecFNToRecFN(doubleExponent, doubleSignificand, singleExponent, singleSignificand))
  widen.io.in              := single.ra
  widen.io.roundingMode    := mode
  widen.io.detectTininess  := single.tininess
  narrow.io.in             := double.ra
  narrow.io.roundingMode   := mode
  narrow.io.detectTininess := single.tininess
  val widened       = fNFromRecFN(doubleExponent, doubleSignificand, widen.io.out)
  val widenedFlags  = widen.io.exceptionFlags
  val narrowed      = fNFromRecFN(singleExponent, singleSignificand, narrow.io.out)
  val narrowedFlags = narrow.io.exceptionFlags

  // What each instruction gives: its result, the flags it raises, and whether it rounds (Y) or
  // not (N).
  val Y    = true.B
  val N    = false.B
  val none = 0.U(5.W)

  val data :: flags :: rounds :: Nil = ListLookup(
    inst,
    List(0.U(64.W), none, N),
    Array(
      FMADD_S   -> List(box(single.madd), single.maddFlags, Y),
      FMSUB_S   -> List(box(single.msub), single.msubFlags, Y),
      FNMSUB_S  -> List(box(single.nmsub), single.nmsubFlags, Y),
      FNMADD_S  -> List(box(single.nmadd), single.nmaddFlags, Y),
      FADD_S    -> List(box(single.sum), single.sumFlags, Y),
      FSUB_S    -> List(box(single.difference), single.differenceFlags, Y),
      FMUL_S    -> List(box(single.product), single.productFlags, Y),
      FDIV_S    -> List(box(single.quotient), single.quotientFlags, Y),
      FSQRT_S   -> List(box(single.quotient), single.quotientFlags, Y),
      FSGNJ_S   -> List(box(single.signCopied), none, N),
      FSGNJN_S  -> List(box(single.signNegated), none, N),
      FSGNJX_S  -> List(box(single.signXored), none, N),
      FMIN_S    -> List(box(single.minimum), single.quietFlags, N),
      FMAX_S    -> List(box(single.maximum), single.quietFlags, N),
      FLE_S     -> List(single.lessOrEqual, single.orderedFlags, N),
      FLT_S     -> List(single.lessThan, single.orderedFlags, N),
      FEQ_S     -> List(single.equal, single.quietFlags, N),
      FCVT_W_S  -> List(single.toW, single.toWFlags, Y),
      FCVT_WU_S -> List(single.toWU, single.toWUFlags, Y),
      FCVT_L_S  -> List(single.toL, single.toLFlags, Y),
      FCVT_LU_S -> List(single.toLU, single.toLUFlags, Y),
      FCVT_S_W  -> List(box(single.fromW), single.fromWFlags, Y),
      FCVT_S_WU -> List(box(single.fromWU), single.fromWUFlags, Y),
      FCVT_S_L  -> List(box(single.fromL), single.fromLFlags, Y),
      FCVT_S_LU -> List(box(single.fromLU), single.fromLUFlags, Y),
      FCLASS_S  -> List(single.classes, none, N),
      FMV_X_W   -> List(SEXT(io.rs1(31, 0)), none, N),
      FMV_W_X   -> List(box(io.rs1), none, N),
      FMADD_D   -> List(double.madd, double.maddFlags, Y),
      FMSUB_D   -> List(double.msub, double.msubFlags, Y),
      FNMSUB_D  -> List(double.nmsub, double.nmsubFlags, Y),
      FNMADD_D  -> List(double.nmadd, double.nmaddFlags, Y),
      FADD_D    -> List(double.sum, double.sumFlags, Y),
      FSUB_D    -> List(double.difference, double.differenceFlags, Y),
      FMUL_D    -> List(double.product, double.productFlags, Y),
      FDIV_D    -> List(double.quotient, double.quotientFlags, Y),
      FSQRT_D   -> List(double.quotient, double.quotientFlags, Y),
      FSGNJ_D   -> List(double.signCopied, none, N),
      FSGNJN_D  -> List(double.signNegated, none, N),
      FSGNJX_D  -> List(double.signXored, none, N),
      FMIN_D    -> List(double.minimum, double.quietFlags, N),
      FMAX_D    -> List(double.maximum, double.quietFlags, N),
      FLE_D     -> List(double.lessOrEqual, double.orderedFlags, N),
      FLT_D     -> List(double.lessThan, double.orderedFlags, N),
      FEQ_D     -> List(double.equal, double.quietFlags, N),
      FCVT_W_D  -> List(double.toW, double.toWFlags, Y),
      FCVT_WU_D -> List(double.toWU, double.toWUFlags, Y),
      FCVT_L_D  -> List(double.toL, double.toLFlags, Y),
      FCVT_LU_D -> List(double.toLU, double.toLUFlags, Y),
      FCVT_D_W  -> List(double.fromW, double.fromWFlags, Y),
      FCVT_D_WU -> List(double.fromWU, double.fromWUFlags, Y),
      FCVT_D_L  -> List(double.fromL, double.fromLFlags, Y),
      FCVT_D_LU -> List(double.fromLU, double.fromLUFlags, Y),
      FCLASS_D  -> List(double.classes, none, N),
      FMV_X_D   -> List(io.rs1, none, N),
      FMV_D_X   -> List(io.rs1, none, N),
      FCVT_S_D  -> List(box(narrowed), narrowedFlags, Y),
      FCVT_D_S  -> List(widened, widenedFlags, Y)
    )
  )

  io.illegal := rounds.asBool && mode > Rounding.LAST
  io.data    := data
  io.flags   := flags
  io.done    := Mux(isSlow && !io.illegal, finished, io.start)
}
