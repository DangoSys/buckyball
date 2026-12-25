package examples.balls.cube

import buckyball.balls.cube.{Params => ParametersProto}
import chisel3._
import chisel3.experimental.hierarchy.{instantiable, public, Instantiate}
import chisel3.util._
import framework.ball.bbus.{BallFactory, BallPorts}
import framework.ball.blink.{BlinkIO, HasBlink}
import framework.ball.sub_rob.ExpansionParam
import framework.generic.contract.blink.{BallCommand, BlinkParam}
import framework.generic.contract.configs.BallRouteParam
import framework.generic.queue.Queue

@instantiable
class CubeBall(link: BlinkParam, route: BallRouteParam) extends Module with HasBlink {
  route.parameters.unpack(classOf[ParametersProto])
  require(route.inBW == 18 && route.outBW == 1 && route.mmioReadBW == 0 && route.mmioWriteBW == 0)
  require(link.bankWidth == 128 && link.bankMaskLen == 16 && link.dataBits == 64)
  require(link.bankNum >= 19 && link.bankNum <= 256 && link.bankEntries >= 8 && link.bankEntries <= 65536)
  require(link.iterBits >= log2Ceil(2 * link.bankEntries + 1))

  val codes    = route.instructions.map(i => i.mnemonic -> i.funct7).toMap
  val clearPE  = codes("CLEAR_PE").U(7.W)
  val loadPE   = codes("LOAD_PE").U(7.W)
  val mxmm     = codes("MXMM").U(7.W)
  val quantize = codes("QUANTIZE").U(7.W)

  @public val blink                                                            = IO(new BlinkIO(link, route))
  val idle :: load :: compute :: append :: writeD :: writeQ :: complete :: Nil = Enum(7)
  val state                                                                    = RegInit(idle)
  val command                                                                  = Reg(new BallCommand(link))
  val acc                                                                      = RegInit(VecInit(Seq.fill(16)(0.U(16.W))))
  val q                                                                        = Reg(Vec(4, Vec(8, UInt(64.W))))
  val collected                                                                = RegInit(0.U(4.W))
  val emax                                                                     = RegInit(VecInit(Seq.fill(4)(0.U(5.W))))

  val rowCountBits = log2Ceil(link.bankEntries + 1)
  val elementRows  = Reg(UInt(rowCountBits.W))
  val scaleRows    = Reg(UInt(rowCountBits.W))
  val consumed     = RegInit(0.U(rowCountBits.W))
  val ioRow        = RegInit(0.U(4.W))
  val pending      = RegInit(false.B)
  val fp4          = command.rs2(24)
  val qFp4         = command.rs2(48)

  blink.cmdReq.ready        := state === idle
  blink.cmdResp.valid       := state === complete
  blink.cmdResp.bits.rob_id := command.rob_id
  blink.status.idle         := state === idle
  blink.status.running      := state =/= idle

  when(blink.cmdReq.fire) {
    val cmd = blink.cmdReq.bits
    command  := cmd
    ioRow    := 0.U
    consumed := 0.U
    assert(Seq(clearPE, loadPE, mxmm, quantize).map(_ === cmd.funct).reduce(_ || _))
    switch(cmd.funct) {
      is(clearPE) {
        acc   := VecInit(Seq.fill(16)(0.U(16.W)))
        state := complete
      }
      is(loadPE) {
        state := load
      }
      is(mxmm) {
        val paired = cmd.rs2(24)
        val rows   = Mux(paired, cmd.iter >> 1, cmd.iter)
        assert(rows > 0.U && rows <= link.bankEntries.U && (!paired || !cmd.iter(0)))
        assert(cmd.op1_bank =/= cmd.op2_bank && cmd.op1_bank =/= cmd.wr_bank && cmd.op2_bank =/= cmd.wr_bank)
        elementRows := rows
        scaleRows   := (cmd.iter +& 3.U) >> 2
        state       := compute
      }
      is(quantize) {
        assert(collected === 8.U)
        state := writeQ
      }
    }
  }
  when(blink.cmdResp.fire)(state := idle)

  // Bypass an empty queue so two credits cover the SRAM and router latency.
  val readRows      = Seq.fill(18)(Instantiate(new Queue(UInt(128.W), 2, false, true)))
  val acceptRow     = state === compute && consumed < elementRows && readRows.map(_.io.deq.valid).reduce(_ && _)
  val lastRow       = consumed === elementRows - 1.U
  val scaleBoundary = Mux(fp4, consumed(0), consumed(1, 0).andR)
  for ((port, i) <- blink.bankRead.zipWithIndex) {
    val scale       = i >= 16
    val fromA       = i < 8 || i == 16
    val bank        = if (fromA) command.op1_bank else command.op2_bank
    val base        = if (fromA) command.op1_group else command.op2_group
    val group       = if (scale) 8 else i % 8
    val limit       = if (scale) scaleRows else elementRows
    val queue       = readRows(i).io
    val issued      = RegInit(0.U(rowCountBits.W))
    val creditsUsed = RegInit(0.U(2.W))
    val readingC    = (i == 0).B && state === load

    port.bank_id          := bank
    port.group_id         := Mux(readingC, command.op1_group + command.rs2(23, 16), base + group.U)
    port.rob_id           := command.rob_id
    port.io.req.bits.addr := Mux(readingC, command.rs2(15, 0) + ioRow, issued)
    val canIssue = creditsUsed < 2.U || queue.deq.fire
    port.io.req.valid  := Mux(readingC, !pending, state === compute && issued < limit && canIssue)
    port.io.resp.ready := Mux(readingC, pending, state === compute && queue.enq.ready)
    queue.enq.valid    := state === compute && port.io.resp.valid
    queue.enq.bits     := port.io.resp.bits.data
    queue.deq.ready    := acceptRow && (if (scale) scaleBoundary || lastRow else true.B)

    when(blink.cmdReq.fire) {
      issued := 0.U
      assert(creditsUsed === 0.U)
    }
    val request = state === compute && port.io.req.fire
    when(request)(issued := issued + 1.U)
    when(request =/= queue.deq.fire) {
      creditsUsed := Mux(request, creditsUsed + 1.U, creditsUsed - 1.U)
    }
  }

  val initialRead = blink.bankRead(0).io
  when(state === load) {
    when(initialRead.req.fire)(pending := true.B)
    when(initialRead.resp.fire) {
      val values = initialRead.resp.bits.data.asTypeOf(Vec(8, UInt(16.W)))
      for (i <- 0 until 8) {
        when(ioRow === 0.U)(acc(i) := values(i))
          .otherwise(acc(8 + i) := values(i))
      }
      pending := false.B
      when(ioRow === 0.U)(ioRow := 1.U)
        .otherwise(state := complete)
    }
  }

  when(acceptRow)(consumed := consumed + 1.U)
  val valid       = ShiftRegister(acceptRow, 4, false.B, true.B)
  val last        = ShiftRegister(acceptRow && lastRow, 4, false.B, true.B)
  val advance     = VecInit(Seq(acceptRow) ++ (1 to 3).map(i => ShiftRegister(acceptRow, i, false.B, true.B)))
  val scaleOffset = Mux(fp4, Cat(consumed(0), 0.U(1.W)), consumed(1, 0))
  val scalesA     = readRows(16).io.deq.bits.asTypeOf(Vec(4, Vec(4, UInt(8.W))))
  val scalesB     = readRows(17).io.deq.bits.asTypeOf(Vec(4, Vec(4, UInt(8.W))))
  for {
    i <- 0 until 4
    j <- 0 until 4
  } {
    val pe = Instantiate(new CubePE)
    for (half <- 0 until 2) {
      pe.io.a(half) := readRows(2 * i + half).io.deq.bits
      pe.io.b(half) := readRows(8 + 2 * j + half).io.deq.bits
      val batch = scaleOffset + half.U
      pe.io.scaleExponent(half) :=
        (scalesA(batch)(i) +& scalesB(batch)(j)).zext - Mux(fp4, 256.S(10.W), 266.S(10.W))
    }
    pe.io.fp4 := fp4
    pe.io.advance              := advance
    pe.io.acc                  := acc(4 * i + j)
    when(valid)(acc(4 * i + j) := pe.io.result)
  }
  when(last)(state := Mux(command.rs2(25), append, writeD))

  when(state === append) {
    assert(collected < 8.U)
    for (i <- 0 until 4) {
      val tileRow = acc.slice(4 * i, 4 * i + 4)
      val maximum = (tileRow.map(_(14, 10)) :+ emax(i)).reduce((x, y) => Mux(x > y, x, y))
      q(i)(collected(2, 0)) := VecInit(tileRow).asUInt
      emax(i)               := maximum
    }
    collected := collected + 1.U
    state := writeD
  }

  val writingQ   = state === writeQ
  val scaleWrite = writingQ && ioRow === Mux(qFp4, 4.U, 8.U)
  val qRow       = Mux(qFp4, ioRow(1, 0), ioRow(2, 1))
  val converter  = Instantiate(new CubeQuantize)
  converter.io.row      := q(qRow).asUInt.asTypeOf(Vec(32, UInt(16.W)))
  converter.io.emax     := emax(qRow)
  converter.io.fp4      := qFp4
  converter.io.highHalf := ioRow(0)
  val quantScales = VecInit(emax.map(e => Mux(e === 0.U, 127.U(8.W), e + Mux(qFp4, 110.U(8.W), 112.U(8.W)))))
  val dRows       = acc.asUInt.asTypeOf(Vec(2, UInt(128.W)))

  val write = blink.bankWrite(0)
  write.rob_id  := command.rob_id
  write.bank_id := command.wr_bank
  val writeGroup = Mux(writingQ, Mux(scaleWrite, command.rs2(47, 40), command.rs2(39, 32)), command.rs2(23, 16))
  write.group_id                  := command.wr_group + writeGroup
  write.io.req.valid              := (state === writeD || writingQ) && !pending
  write.io.req.bits.addr          := Mux(scaleWrite, command.rs2(31, 16), command.rs2(15, 0) + ioRow)
  write.io.req.bits.data          := Mux(writingQ, Mux(scaleWrite, quantScales.asUInt, converter.io.packed), dRows(ioRow(0)))
  write.io.req.bits.mask          := VecInit((0 until 16).map(i => !scaleWrite || (i < 4).B))
  write.io.resp.ready             := (state === writeD || writingQ) && pending
  when(write.io.req.fire)(pending := true.B)
  when(write.io.resp.fire) {
    assert(write.io.resp.bits.ok)
    pending := false.B
    when(scaleWrite) {
      collected := 0.U
      emax      := VecInit(Seq.fill(4)(0.U(5.W)))
      state     := complete
    }.elsewhen(state === writeD && ioRow === 1.U) {
      state := complete
    }.otherwise {
      ioRow := ioRow + 1.U
    }
  }
}

object CubeBall extends BallFactory {
  def instantiate(link: BlinkParam, route: BallRouteParam, expansion: Option[ExpansionParam]): BallPorts =
    BallPorts(Instantiate(new CubeBall(link, route)).blink, None)
}
