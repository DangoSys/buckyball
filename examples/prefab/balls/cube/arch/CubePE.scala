package examples.balls.cube

import chisel3._
import chisel3.experimental.hierarchy.{instantiable, public}
import chisel3.util._
import hardfloat._
import hardfloat.consts._

@instantiable
private[cube] class CubePE extends Module {

  @public val io = IO(new Bundle {
    val a             = Input(Vec(2, UInt(128.W)))
    val b             = Input(Vec(2, UInt(128.W)))
    val scaleExponent = Input(Vec(2, SInt(10.W)))
    val fp4           = Input(Bool())
    val advance       = Input(Vec(4, Bool()))
    val acc           = Input(UInt(16.W))
    val result        = Output(UInt(16.W))
  })

  private def halfUnits(code: UInt): SInt = {
    val magnitude = VecInit(Seq(0, 1, 2, 3, 4, 6, 8, 12).map(_.U(4.W)))(code(2, 0)).zext
    Mux(code(3), -magnitude, magnitude)
  }

  val partials = (0 until 2).map { half =>
    val products = (0 until 16).map { lane =>
      val a           = io.a(half)(8 * lane + 7, 8 * lane)
      val b           = io.b(half)(8 * lane + 7, 8 * lane)
      val lowProduct  = Mux(io.fp4, halfUnits(a(3, 0)), a.asSInt) *
        Mux(io.fp4, halfUnits(b(3, 0)), b.asSInt)
      val highProduct = halfUnits(a(7, 4)) * halfUnits(b(7, 4))
      lowProduct +& Mux(io.fp4, highProduct, 0.S)
    }
    products.grouped(4).map(group => RegEnable(VecInit(group).reduceTree(_ +& _), io.advance(0))).toSeq
  }

  val exponent1 = RegEnable(io.scaleExponent, io.advance(0))
  val exponent2 = RegEnable(exponent1, io.advance(1))
  val sums      = partials.map(values => VecInit(values).reduceTree(_ +& _))

  val dots = RegEnable(
    VecInit(Seq(Mux(io.fp4, sums.head, sums.head +& sums(1)), sums(1))),
    io.advance(1)
  )

  def scaled(dot: SInt, exponent: SInt): RawFloat = {
    val magnitude    = Mux(dot < 0.S, -dot, dot).asUInt(19, 0)
    val leadingZeros = PriorityEncoder(Reverse(magnitude))
    val result       = Wire(new RawFloat(10, 20))
    result.isNaN  := false.B
    result.isInf  := false.B
    result.isZero := magnitude === 0.U
    result.sign   := dot < 0.S
    result.sExp   := Mux(result.isZero, 0.S, 1043.S + exponent - leadingZeros.zext)
    result.sig    := (magnitude << leadingZeros)(19, 0)
    result
  }

  val products = RegEnable(VecInit((0 until 2).map(i => scaled(dots(i), exponent2(i)))), io.advance(2))
  val pairAdd  = Module(new AddRawFN(10, 20))
  pairAdd.io.subOp        := false.B
  pairAdd.io.a            := products(0)
  pairAdd.io.b            := products(1)
  pairAdd.io.roundingMode := round_near_even
  val pairRound = Module(new RoundRawFNToRecFN(10, 20, 0))
  pairRound.io.in             := pairAdd.io.rawOut
  pairRound.io.invalidExc     := false.B
  pairRound.io.infiniteExc    := false.B
  pairRound.io.roundingMode   := round_near_even
  pairRound.io.detectTininess := tininess_afterRounding
  val pair        = rawFloatFromRecFN(10, 20, pairRound.io.out)
  val pairProduct = WireDefault(pair)
  when(pair.isZero) {
    pairProduct.sign := false.B
    pairProduct.sExp := 0.S
    pairProduct.sig  := 0.U
  }
  val product     = RegEnable(Mux(io.fp4, pairProduct, products(0)), io.advance(3))

  val fp16 = rawFloatFromFN(5, 11, io.acc)
  val acc  = Wire(new RawFloat(10, 20))
  acc.isNaN  := false.B
  acc.isInf  := false.B
  acc.isZero := fp16.isZero
  acc.sign   := fp16.sign && !fp16.isZero
  acc.sExp   := Mux(fp16.isZero, 0.S, fp16.sExp +& 992.S)
  acc.sig    := fp16.sig << 9

  val add = Module(new AddRawFN(10, 20))
  add.io.subOp        := false.B
  add.io.a            := acc
  add.io.b            := product
  add.io.roundingMode := round_near_even
  val round = Module(new RoundAnyRawFNToRecFN(10, 22, 5, 11, 0))
  round.io.in             := add.io.rawOut
  round.io.invalidExc     := false.B
  round.io.infiniteExc    := false.B
  round.io.roundingMode   := round_near_even
  round.io.detectTininess := tininess_afterRounding
  io.result               := Mux(
    round.io.exceptionFlags(2),
    Cat(add.io.rawOut.sign, "h7bff".U(15.W)),
    fNFromRecFN(5, 11, round.io.out)
  )
}
