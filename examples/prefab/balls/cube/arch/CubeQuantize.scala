package examples.balls.cube

import chisel3._
import chisel3.experimental.hierarchy.{instantiable, public}
import chisel3.util._

@instantiable
private[cube] class CubeQuantize extends Module {

  @public val io = IO(new Bundle {
    val row      = Input(Vec(32, UInt(16.W)))
    val emax     = Input(UInt(5.W))
    val fp4      = Input(Bool())
    val highHalf = Input(Bool())
    val packed   = Output(UInt(128.W))
  })

  val fp4       = Wire(Vec(32, UInt(4.W)))
  val int8      = Wire(Vec(16, UInt(8.W)))
  val midpoints = Seq(64, 192, 320, 448, 640, 896, 1280)
  for (i <- 0 until 32) {
    val value    = if (i < 16) Mux(!io.fp4 && io.highHalf, io.row(i + 16), io.row(i)) else io.row(i)
    val exponent = value(14, 10)
    val delta    = io.emax - exponent
    val shift    = Mux(delta > 8.U, 8.U, delta(3, 0))
    // Align the FP16 significand to Emax, preserving fractional bits for ties.
    val aligned  = Cat(1.U(1.W), value(9, 0), 0.U(8.W)) >> shift
    val above    = midpoints.zipWithIndex.map { case (midpoint, index) =>
      val threshold = (midpoint << 8).U(19.W)
      if (index % 2 == 0) aligned > threshold else aligned >= threshold
    }
    fp4(i) := Mux(exponent === 0.U, 0.U, Cat(value(15), PopCount(above)))
    if (i < 16) {
      val integer   = aligned(18, 12)
      val increment = aligned(11) && (aligned(10, 0).orR || integer(0))
      val rounded   = integer +& increment
      val magnitude = Mux(rounded(7), 127.U(8.W), rounded)
      int8(i) := Mux(exponent === 0.U, 0.U, Mux(value(15), -magnitude, magnitude))
    }
  }
  io.packed := Mux(io.fp4, fp4.asUInt, int8.asUInt)
}
