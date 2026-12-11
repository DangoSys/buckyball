package framework.generic.decoder

import chisel3._
import chisel3.experimental.hierarchy.{instantiable, public}
import chisel3.util._
import Instructions._

object SEXT {
  def apply(value: UInt, width: Int = 64): UInt =
    if (value.getWidth == width) value else Cat(Fill(width - value.getWidth, value(value.getWidth - 1)), value)
}

object ZEXT {
  def apply(value: UInt, width: Int = 64): UInt = value.pad(width)
}

/** The words of the decoder's table. */
object UOp {
  val Known          = true.B
  val Unknown        = false.B
  val NoRead         = 0.U(2.W)
  val GprRead        = 1.U(2.W)
  val FprRead        = 2.U(2.W)
  val NoRdWrite      = 0.U(2.W)
  val GprWrite       = 1.U(2.W)
  val FprWrite       = 2.U(2.W)
  val MemRead        = true.B
  val NoMemRead      = false.B
  val MemWrite       = true.B
  val NoMemWrite     = false.B
  val NoUnit         = 0.U(3.W)
  val IntegerUnit    = 1.U(3.W)
  val MultiplierUnit = 2.U(3.W)
  val DividerUnit    = 3.U(3.W)
  val LoadStoreUnit  = 4.U(3.W)
  val FloatingUnit   = 5.U(3.W)
}

class UOp extends Bundle {
  // The instruction as 32 bits: a 16-bit one is given as the 32-bit one it stands for.
  val instruction = UInt(32.W)
  val compressed  = Bool()
  // It is in the table. One that is not is a custom instruction or a standard extension.
  val known       = Bool()
  // The unit that computes what it gives. NoUnit: there is nothing to compute, the hart does
  // the instruction itself (privileged ones, control and status registers, fences).
  val unit        = UInt(3.W)
  val rs1Read     = UInt(2.W)
  val rs2Read     = UInt(2.W)
  val rs3Read     = UInt(2.W)
  val rdWrite     = UInt(2.W)
  val rs1Addr     = UInt(5.W)
  val rs2Addr     = UInt(5.W)
  val rs3Addr     = UInt(5.W)
  val rdAddr      = UInt(5.W)
  val imm         = UInt(64.W)
  val memRead     = Bool()
  val memWrite    = Bool()
}

/**
 * Keeps nothing and looks at nothing but the instruction, so whoever works on several
 * instructions at once has one decoder for each.
 */
@instantiable
class Decoder extends Module {
  import UOp._

  @public
  val io = IO(new Bundle {
    // As fetched: a 16-bit instruction is the low half.
    val instruction = Input(UInt(32.W))
    val uop         = Output(new UOp)
  })

  // ---- The fields of the instruction. A 16-bit instruction is first expanded to the 32-bit one
  //      it stands for.
  val compressed = io.instruction(1, 0) =/= Length.LONG
  val inst       = Mux(compressed, Expand(io.instruction(15, 0)), io.instruction)
  val rdAddr     = inst(11, 7)
  val rs1Addr    = inst(19, 15)
  val rs2Addr    = inst(24, 20)
  val rs3Addr    = inst(31, 27)
  val immI       = SEXT(inst(31, 20))
  val immS       = SEXT(Cat(inst(31, 25), inst(11, 7)))
  val immB       = SEXT(Cat(inst(31), inst(7), inst(30, 25), inst(11, 8), 0.U(1.W)))
  val immU       = SEXT(Cat(inst(31, 12), 0.U(12.W)))
  val immJ       = SEXT(Cat(inst(31), inst(19, 12), inst(20), inst(30, 21), 0.U(1.W)))
  val immZ       = ZEXT(rs1Addr)
  val shamt      = ZEXT(inst(25, 20))
  val shamtw     = ZEXT(inst(24, 20))

  // An instruction that is not in the table is handed its rs1 and rs2 by whoever executes it,
  // so it is said to read both.

  // format: off
  val unknown = List(Unknown, NoUnit, GprRead, GprRead, NoRead, NoRdWrite, 0.U(64.W), NoMemRead, NoMemWrite)
  val known :: unit :: rs1Read :: rs2Read :: rs3Read :: rdWrite :: imm :: memRead :: memWrite :: Nil = ListLookup(inst, unknown, Array(
    //                 known  unit            rs1 read rs2 read rs3 read rd write   immediate mem read   mem write
    LUI        -> List(Known, IntegerUnit,    NoRead,  NoRead,  NoRead,  GprWrite,  immU,     NoMemRead, NoMemWrite),
    AUIPC      -> List(Known, IntegerUnit,    NoRead,  NoRead,  NoRead,  GprWrite,  immU,     NoMemRead, NoMemWrite),
    JAL        -> List(Known, IntegerUnit,    NoRead,  NoRead,  NoRead,  GprWrite,  immJ,     NoMemRead, NoMemWrite),
    JALR       -> List(Known, IntegerUnit,    GprRead, NoRead,  NoRead,  GprWrite,  immI,     NoMemRead, NoMemWrite),
    BEQ        -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  NoRdWrite, immB,     NoMemRead, NoMemWrite),
    BNE        -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  NoRdWrite, immB,     NoMemRead, NoMemWrite),
    BLT        -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  NoRdWrite, immB,     NoMemRead, NoMemWrite),
    BGE        -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  NoRdWrite, immB,     NoMemRead, NoMemWrite),
    BLTU       -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  NoRdWrite, immB,     NoMemRead, NoMemWrite),
    BGEU       -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  NoRdWrite, immB,     NoMemRead, NoMemWrite),
    LB         -> List(Known, LoadStoreUnit,  GprRead, NoRead,  NoRead,  GprWrite,  immI,     MemRead,   NoMemWrite),
    LH         -> List(Known, LoadStoreUnit,  GprRead, NoRead,  NoRead,  GprWrite,  immI,     MemRead,   NoMemWrite),
    LW         -> List(Known, LoadStoreUnit,  GprRead, NoRead,  NoRead,  GprWrite,  immI,     MemRead,   NoMemWrite),
    LD         -> List(Known, LoadStoreUnit,  GprRead, NoRead,  NoRead,  GprWrite,  immI,     MemRead,   NoMemWrite),
    LBU        -> List(Known, LoadStoreUnit,  GprRead, NoRead,  NoRead,  GprWrite,  immI,     MemRead,   NoMemWrite),
    LHU        -> List(Known, LoadStoreUnit,  GprRead, NoRead,  NoRead,  GprWrite,  immI,     MemRead,   NoMemWrite),
    LWU        -> List(Known, LoadStoreUnit,  GprRead, NoRead,  NoRead,  GprWrite,  immI,     MemRead,   NoMemWrite),
    SB         -> List(Known, LoadStoreUnit,  GprRead, GprRead, NoRead,  NoRdWrite, immS,     NoMemRead, MemWrite),
    SH         -> List(Known, LoadStoreUnit,  GprRead, GprRead, NoRead,  NoRdWrite, immS,     NoMemRead, MemWrite),
    SW         -> List(Known, LoadStoreUnit,  GprRead, GprRead, NoRead,  NoRdWrite, immS,     NoMemRead, MemWrite),
    SD         -> List(Known, LoadStoreUnit,  GprRead, GprRead, NoRead,  NoRdWrite, immS,     NoMemRead, MemWrite),
    ADDI       -> List(Known, IntegerUnit,    GprRead, NoRead,  NoRead,  GprWrite,  immI,     NoMemRead, NoMemWrite),
    SLTI       -> List(Known, IntegerUnit,    GprRead, NoRead,  NoRead,  GprWrite,  immI,     NoMemRead, NoMemWrite),
    SLTIU      -> List(Known, IntegerUnit,    GprRead, NoRead,  NoRead,  GprWrite,  immI,     NoMemRead, NoMemWrite),
    XORI       -> List(Known, IntegerUnit,    GprRead, NoRead,  NoRead,  GprWrite,  immI,     NoMemRead, NoMemWrite),
    ORI        -> List(Known, IntegerUnit,    GprRead, NoRead,  NoRead,  GprWrite,  immI,     NoMemRead, NoMemWrite),
    ANDI       -> List(Known, IntegerUnit,    GprRead, NoRead,  NoRead,  GprWrite,  immI,     NoMemRead, NoMemWrite),
    SLLI       -> List(Known, IntegerUnit,    GprRead, NoRead,  NoRead,  GprWrite,  shamt,    NoMemRead, NoMemWrite),
    SRLI       -> List(Known, IntegerUnit,    GprRead, NoRead,  NoRead,  GprWrite,  shamt,    NoMemRead, NoMemWrite),
    SRAI       -> List(Known, IntegerUnit,    GprRead, NoRead,  NoRead,  GprWrite,  shamt,    NoMemRead, NoMemWrite),
    ADD        -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    SUB        -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    SLL        -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    SLT        -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    SLTU       -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    XOR        -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    SRL        -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    SRA        -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    OR         -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    AND        -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    ADDIW      -> List(Known, IntegerUnit,    GprRead, NoRead,  NoRead,  GprWrite,  immI,     NoMemRead, NoMemWrite),
    SLLIW      -> List(Known, IntegerUnit,    GprRead, NoRead,  NoRead,  GprWrite,  shamtw,   NoMemRead, NoMemWrite),
    SRLIW      -> List(Known, IntegerUnit,    GprRead, NoRead,  NoRead,  GprWrite,  shamtw,   NoMemRead, NoMemWrite),
    SRAIW      -> List(Known, IntegerUnit,    GprRead, NoRead,  NoRead,  GprWrite,  shamtw,   NoMemRead, NoMemWrite),
    ADDW       -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    SUBW       -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    SLLW       -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    SRLW       -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    SRAW       -> List(Known, IntegerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    MUL        -> List(Known, MultiplierUnit, GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    MULH       -> List(Known, MultiplierUnit, GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    MULHSU     -> List(Known, MultiplierUnit, GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    MULHU      -> List(Known, MultiplierUnit, GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    DIV        -> List(Known, DividerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    DIVU       -> List(Known, DividerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    REM        -> List(Known, DividerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    REMU       -> List(Known, DividerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    MULW       -> List(Known, MultiplierUnit, GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    DIVW       -> List(Known, DividerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    DIVUW      -> List(Known, DividerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    REMW       -> List(Known, DividerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    REMUW      -> List(Known, DividerUnit,    GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    LR         -> List(Known, LoadStoreUnit,  GprRead, NoRead,  NoRead,  GprWrite,  0.U,      MemRead,   NoMemWrite),
    SC         -> List(Known, LoadStoreUnit,  GprRead, GprRead, NoRead,  GprWrite,  0.U,      NoMemRead, MemWrite),
    AMOSWAP    -> List(Known, LoadStoreUnit,  GprRead, GprRead, NoRead,  GprWrite,  0.U,      MemRead,   MemWrite),
    AMOADD     -> List(Known, LoadStoreUnit,  GprRead, GprRead, NoRead,  GprWrite,  0.U,      MemRead,   MemWrite),
    AMOXOR     -> List(Known, LoadStoreUnit,  GprRead, GprRead, NoRead,  GprWrite,  0.U,      MemRead,   MemWrite),
    AMOAND     -> List(Known, LoadStoreUnit,  GprRead, GprRead, NoRead,  GprWrite,  0.U,      MemRead,   MemWrite),
    AMOOR      -> List(Known, LoadStoreUnit,  GprRead, GprRead, NoRead,  GprWrite,  0.U,      MemRead,   MemWrite),
    AMOMIN     -> List(Known, LoadStoreUnit,  GprRead, GprRead, NoRead,  GprWrite,  0.U,      MemRead,   MemWrite),
    AMOMAX     -> List(Known, LoadStoreUnit,  GprRead, GprRead, NoRead,  GprWrite,  0.U,      MemRead,   MemWrite),
    AMOMINU    -> List(Known, LoadStoreUnit,  GprRead, GprRead, NoRead,  GprWrite,  0.U,      MemRead,   MemWrite),
    AMOMAXU    -> List(Known, LoadStoreUnit,  GprRead, GprRead, NoRead,  GprWrite,  0.U,      MemRead,   MemWrite),
    FENCE      -> List(Known, NoUnit,         NoRead,  NoRead,  NoRead,  NoRdWrite, 0.U,      NoMemRead, NoMemWrite),
    ECALL      -> List(Known, NoUnit,         NoRead,  NoRead,  NoRead,  NoRdWrite, 0.U,      NoMemRead, NoMemWrite),
    EBREAK     -> List(Known, NoUnit,         NoRead,  NoRead,  NoRead,  NoRdWrite, 0.U,      NoMemRead, NoMemWrite),
    SRET       -> List(Known, NoUnit,         NoRead,  NoRead,  NoRead,  NoRdWrite, 0.U,      NoMemRead, NoMemWrite),
    MRET       -> List(Known, NoUnit,         NoRead,  NoRead,  NoRead,  NoRdWrite, 0.U,      NoMemRead, NoMemWrite),
    WFI        -> List(Known, NoUnit,         NoRead,  NoRead,  NoRead,  NoRdWrite, 0.U,      NoMemRead, NoMemWrite),
    SFENCE_VMA -> List(Known, NoUnit,         GprRead, GprRead, NoRead,  NoRdWrite, 0.U,      NoMemRead, NoMemWrite),
    CSRRW      -> List(Known, NoUnit,         GprRead, NoRead,  NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    CSRRS      -> List(Known, NoUnit,         GprRead, NoRead,  NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    CSRRC      -> List(Known, NoUnit,         GprRead, NoRead,  NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    CSRRWI     -> List(Known, NoUnit,         NoRead,  NoRead,  NoRead,  GprWrite,  immZ,     NoMemRead, NoMemWrite),
    CSRRSI     -> List(Known, NoUnit,         NoRead,  NoRead,  NoRead,  GprWrite,  immZ,     NoMemRead, NoMemWrite),
    CSRRCI     -> List(Known, NoUnit,         NoRead,  NoRead,  NoRead,  GprWrite,  immZ,     NoMemRead, NoMemWrite),
    FLW        -> List(Known, LoadStoreUnit,  GprRead, NoRead,  NoRead,  FprWrite,  immI,     MemRead,   NoMemWrite),
    FLD        -> List(Known, LoadStoreUnit,  GprRead, NoRead,  NoRead,  FprWrite,  immI,     MemRead,   NoMemWrite),
    FSW        -> List(Known, LoadStoreUnit,  GprRead, FprRead, NoRead,  NoRdWrite, immS,     NoMemRead, MemWrite),
    FSD        -> List(Known, LoadStoreUnit,  GprRead, FprRead, NoRead,  NoRdWrite, immS,     NoMemRead, MemWrite),
    FMADD_S    -> List(Known, FloatingUnit,   FprRead, FprRead, FprRead, FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FMSUB_S    -> List(Known, FloatingUnit,   FprRead, FprRead, FprRead, FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FNMSUB_S   -> List(Known, FloatingUnit,   FprRead, FprRead, FprRead, FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FNMADD_S   -> List(Known, FloatingUnit,   FprRead, FprRead, FprRead, FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FADD_S     -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FSUB_S     -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FMUL_S     -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FDIV_S     -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FSQRT_S    -> List(Known, FloatingUnit,   FprRead, NoRead,  NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FSGNJ_S    -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FSGNJN_S   -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FSGNJX_S   -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FMIN_S     -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FMAX_S     -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FLE_S      -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FLT_S      -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FEQ_S      -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_W_S   -> List(Known, FloatingUnit,   FprRead, NoRead,  NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_WU_S  -> List(Known, FloatingUnit,   FprRead, NoRead,  NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_L_S   -> List(Known, FloatingUnit,   FprRead, NoRead,  NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_LU_S  -> List(Known, FloatingUnit,   FprRead, NoRead,  NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_S_W   -> List(Known, FloatingUnit,   GprRead, NoRead,  NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_S_WU  -> List(Known, FloatingUnit,   GprRead, NoRead,  NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_S_L   -> List(Known, FloatingUnit,   GprRead, NoRead,  NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_S_LU  -> List(Known, FloatingUnit,   GprRead, NoRead,  NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCLASS_S   -> List(Known, FloatingUnit,   FprRead, NoRead,  NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FMV_X_W    -> List(Known, FloatingUnit,   FprRead, NoRead,  NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FMV_W_X    -> List(Known, FloatingUnit,   GprRead, NoRead,  NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FMADD_D    -> List(Known, FloatingUnit,   FprRead, FprRead, FprRead, FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FMSUB_D    -> List(Known, FloatingUnit,   FprRead, FprRead, FprRead, FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FNMSUB_D   -> List(Known, FloatingUnit,   FprRead, FprRead, FprRead, FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FNMADD_D   -> List(Known, FloatingUnit,   FprRead, FprRead, FprRead, FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FADD_D     -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FSUB_D     -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FMUL_D     -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FDIV_D     -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FSQRT_D    -> List(Known, FloatingUnit,   FprRead, NoRead,  NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FSGNJ_D    -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FSGNJN_D   -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FSGNJX_D   -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FMIN_D     -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FMAX_D     -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FLE_D      -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FLT_D      -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FEQ_D      -> List(Known, FloatingUnit,   FprRead, FprRead, NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_W_D   -> List(Known, FloatingUnit,   FprRead, NoRead,  NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_WU_D  -> List(Known, FloatingUnit,   FprRead, NoRead,  NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_L_D   -> List(Known, FloatingUnit,   FprRead, NoRead,  NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_LU_D  -> List(Known, FloatingUnit,   FprRead, NoRead,  NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_D_W   -> List(Known, FloatingUnit,   GprRead, NoRead,  NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_D_WU  -> List(Known, FloatingUnit,   GprRead, NoRead,  NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_D_L   -> List(Known, FloatingUnit,   GprRead, NoRead,  NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_D_LU  -> List(Known, FloatingUnit,   GprRead, NoRead,  NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCLASS_D   -> List(Known, FloatingUnit,   FprRead, NoRead,  NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FMV_X_D    -> List(Known, FloatingUnit,   FprRead, NoRead,  NoRead,  GprWrite,  0.U,      NoMemRead, NoMemWrite),
    FMV_D_X    -> List(Known, FloatingUnit,   GprRead, NoRead,  NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_S_D   -> List(Known, FloatingUnit,   FprRead, NoRead,  NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite),
    FCVT_D_S   -> List(Known, FloatingUnit,   FprRead, NoRead,  NoRead,  FprWrite,  0.U,      NoMemRead, NoMemWrite)
  ))
  // format: on

  io.uop.instruction := inst
  io.uop.compressed  := compressed
  io.uop.known       := known.asBool
  io.uop.unit        := unit
  io.uop.rs1Read     := rs1Read
  io.uop.rs2Read     := rs2Read
  io.uop.rs3Read     := rs3Read
  io.uop.rdWrite     := rdWrite
  io.uop.rs1Addr     := rs1Addr
  io.uop.rs2Addr     := rs2Addr
  io.uop.rs3Addr     := rs3Addr
  io.uop.rdAddr      := rdAddr
  io.uop.imm         := imm
  io.uop.memRead     := memRead.asBool
  io.uop.memWrite    := memWrite.asBool
}

/** A 16-bit instruction as the 32-bit instruction it stands for; zero when it stands for none. */
object Expand {
  import CompressedInstructions._

  // The 32-bit instruction formats.
  def typeR(
    funct7: UInt,
    rs2:    UInt,
    rs1:    UInt,
    funct3: UInt,
    rd:     UInt,
    opcode: UInt
  ): UInt =
    Cat(funct7, rs2, rs1, funct3, rd, opcode)

  def typeI(
    imm:    UInt,
    rs1:    UInt,
    funct3: UInt,
    rd:     UInt,
    opcode: UInt
  ): UInt =
    Cat(imm, rs1, funct3, rd, opcode)

  def typeS(
    imm:    UInt,
    rs2:    UInt,
    rs1:    UInt,
    funct3: UInt,
    opcode: UInt
  ): UInt =
    Cat(imm(11, 5), rs2, rs1, funct3, imm(4, 0), opcode)

  def typeB(
    offset: UInt,
    rs2:    UInt,
    rs1:    UInt,
    funct3: UInt,
    opcode: UInt
  ): UInt =
    Cat(offset(12), offset(10, 5), rs2, rs1, funct3, offset(4, 1), offset(11), opcode)

  def typeU(imm:    UInt, rd: UInt, opcode: UInt): UInt =
    Cat(imm, rd, opcode)
  def typeJ(offset: UInt, rd: UInt, opcode: UInt): UInt =
    Cat(offset(20), offset(10, 1), offset(11), offset(19, 12), rd, opcode)

  def apply(c: UInt): UInt = {
    // A five-bit field names any register; a three-bit field one of x8 to x15.
    val rd        = c(11, 7)
    val rs2       = c(6, 2)
    val rs1Short  = Cat(ShortRegister.PREFIX, c(9, 7))
    val rs2Short  = Cat(ShortRegister.PREFIX, c(4, 2))
    val rdShort   = Cat(ShortRegister.PREFIX, c(4, 2))
    // The immediates, their bits gathered from where each instruction scatters them.
    val imm       = SEXT(Cat(c(12), c(6, 2)), 12)
    val immLui    = SEXT(Cat(c(12), c(6, 2)), 20)
    val shamt     = Cat(c(12), c(6, 2))
    val immSp     = SEXT(Cat(c(12), c(4, 3), c(5), c(2), c(6), 0.U(4.W)), 12)
    val immSpn    = ZEXT(Cat(c(10, 7), c(12, 11), c(5), c(6), 0.U(2.W)), 12)
    val offsetW   = ZEXT(Cat(c(5), c(12, 10), c(6), 0.U(2.W)), 12)
    val offsetD   = ZEXT(Cat(c(6, 5), c(12, 10), 0.U(3.W)), 12)
    val offsetWsp = ZEXT(Cat(c(3, 2), c(12), c(6, 4), 0.U(2.W)), 12)
    val offsetDsp = ZEXT(Cat(c(4, 2), c(12), c(6, 5), 0.U(3.W)), 12)
    val offsetWss = ZEXT(Cat(c(8, 7), c(12, 9), 0.U(2.W)), 12)
    val offsetDss = ZEXT(Cat(c(9, 7), c(12, 10), 0.U(3.W)), 12)
    val offsetJ   = SEXT(Cat(c(12), c(8), c(10, 9), c(6), c(7), c(2), c(11), c(5, 3), 0.U(1.W)), 21)
    val offsetB   = SEXT(Cat(c(12), c(6, 5), c(2), c(11, 10), c(4, 3), 0.U(1.W)), 13)
    val none      = 0.U(32.W)
    val zero      = 0.U(12.W)

    // The first row that matches is taken: a reserved or a special encoding comes before the
    // general one it looks like.
    Lookup(
      c,
      none,
      Seq(
        C_ADDI4SPN_ZERO -> none,
        C_ADDIW_X0      -> none,
        C_LUI_ZERO      -> none,
        C_LWSP_X0       -> none,
        C_LDSP_X0       -> none,
        C_JR_X0         -> none,
        C_ADDI4SPN      -> typeI(immSpn, Register.SP, Funct3.ADD, rdShort, Opcode.OP_IMM),
        C_FLD           -> typeI(offsetD, rs1Short, Funct3.DOUBLE, rdShort, Opcode.LOAD_FP),
        C_LW            -> typeI(offsetW, rs1Short, Funct3.WORD, rdShort, Opcode.LOAD),
        C_LD            -> typeI(offsetD, rs1Short, Funct3.DOUBLE, rdShort, Opcode.LOAD),
        C_FSD           -> typeS(offsetD, rs2Short, rs1Short, Funct3.DOUBLE, Opcode.STORE_FP),
        C_SW            -> typeS(offsetW, rs2Short, rs1Short, Funct3.WORD, Opcode.STORE),
        C_SD            -> typeS(offsetD, rs2Short, rs1Short, Funct3.DOUBLE, Opcode.STORE),
        C_FLDSP         -> typeI(offsetDsp, Register.SP, Funct3.DOUBLE, rd, Opcode.LOAD_FP),
        C_LWSP          -> typeI(offsetWsp, Register.SP, Funct3.WORD, rd, Opcode.LOAD),
        C_LDSP          -> typeI(offsetDsp, Register.SP, Funct3.DOUBLE, rd, Opcode.LOAD),
        C_FSDSP         -> typeS(offsetDss, rs2, Register.SP, Funct3.DOUBLE, Opcode.STORE_FP),
        C_SWSP          -> typeS(offsetWss, rs2, Register.SP, Funct3.WORD, Opcode.STORE),
        C_SDSP          -> typeS(offsetDss, rs2, Register.SP, Funct3.DOUBLE, Opcode.STORE),
        C_ADDI          -> typeI(imm, rd, Funct3.ADD, rd, Opcode.OP_IMM),
        C_ADDIW         -> typeI(imm, rd, Funct3.ADD, rd, Opcode.OP_IMM_32),
        C_LI            -> typeI(imm, Register.ZERO, Funct3.ADD, rd, Opcode.OP_IMM),
        C_ADDI16SP      -> typeI(immSp, Register.SP, Funct3.ADD, Register.SP, Opcode.OP_IMM),
        C_LUI           -> typeU(immLui, rd, Opcode.LUI),
        C_SRLI          -> typeI(Cat(Shift.LOGICAL, shamt), rs1Short, Funct3.SRL, rs1Short, Opcode.OP_IMM),
        C_SRAI          -> typeI(Cat(Shift.ARITHMETIC, shamt), rs1Short, Funct3.SRL, rs1Short, Opcode.OP_IMM),
        C_ANDI          -> typeI(imm, rs1Short, Funct3.AND, rs1Short, Opcode.OP_IMM),
        C_SLLI          -> typeI(Cat(Shift.LOGICAL, shamt), rd, Funct3.SLL, rd, Opcode.OP_IMM),
        C_SUB           -> typeR(Funct7.ALTERNATIVE, rs2Short, rs1Short, Funct3.ADD, rs1Short, Opcode.OP),
        C_XOR           -> typeR(Funct7.PLAIN, rs2Short, rs1Short, Funct3.XOR, rs1Short, Opcode.OP),
        C_OR            -> typeR(Funct7.PLAIN, rs2Short, rs1Short, Funct3.OR, rs1Short, Opcode.OP),
        C_AND           -> typeR(Funct7.PLAIN, rs2Short, rs1Short, Funct3.AND, rs1Short, Opcode.OP),
        C_SUBW          -> typeR(Funct7.ALTERNATIVE, rs2Short, rs1Short, Funct3.ADD, rs1Short, Opcode.OP_32),
        C_ADDW          -> typeR(Funct7.PLAIN, rs2Short, rs1Short, Funct3.ADD, rs1Short, Opcode.OP_32),
        C_J             -> typeJ(offsetJ, Register.ZERO, Opcode.JAL),
        C_BEQZ          -> typeB(offsetB, Register.ZERO, rs1Short, Funct3.BEQ, Opcode.BRANCH),
        C_BNEZ          -> typeB(offsetB, Register.ZERO, rs1Short, Funct3.BNE, Opcode.BRANCH),
        C_JR            -> typeI(zero, rd, Funct3.JALR, Register.ZERO, Opcode.JALR),
        C_MV            -> typeR(Funct7.PLAIN, rs2, Register.ZERO, Funct3.ADD, rd, Opcode.OP),
        C_EBREAK        -> BitPat.bitPatToUInt(Instructions.EBREAK),
        C_JALR          -> typeI(zero, rd, Funct3.JALR, Register.RA, Opcode.JALR),
        C_ADD           -> typeR(Funct7.PLAIN, rs2, rd, Funct3.ADD, rd, Opcode.OP)
      )
    )
  }

}
