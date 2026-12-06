package examples.balls.aer

import chisel3._
import chisel3.experimental.hierarchy.{instantiable, public, Instantiate}
import chisel3.util._
import framework.ball.bbus.{BallFactory, BallPorts}
import framework.ball.blink.{BlinkIO, HasBlink}
import framework.ball.sub_rob.ExpansionParam
import framework.generic.contract.blink.BlinkParam
import framework.generic.contract.configs.BallRouteParam
import buckyball.balls.aer.{Params => ParametersProto}

/**
 * Zero-wMem Event-Driven AER SNN Ball (Spike Bucketing + Dual-Read Shared Bank).
 *
 * Aligns with Buckyball's shared-Bank memory architecture with 0 KB private weight SRAM:
 *   - bankRead(0) (op1_bank): double-buffered 16-bit AER event stream (8 events/beat)
 *   - bankRead(1) (op2_bank): pipelined on-the-fly INT4 weight lookup (32 lanes/beat)
 *   - bankWrite(0) (wr_bank): class spike counters or packed 16-bit AER output
 *
 * Instructions (funct7):
 *   - AER_RESET (43): Reset membrane potentials and class counters
 *   - AER_CFG   (52): Load 32-bit neuron threshold/leak config words from op1_bank
 *   - AER_RUN   (73): Execute AER bucket (rs2[49]=1 accumulate-only, rs2[49]=0 fire+leak+write)
 */
@instantiable
class AerBall(link: BlinkParam, route: BallRouteParam) extends Module with HasBlink {
  route.parameters.unpack(classOf[ParametersProto])
  require(route.inBW == 2 && route.outBW == 1 && route.mmioReadBW == 0 && route.mmioWriteBW == 0)
  require(link.bankWidth == 128 && link.bankEntries >= 16)

  private val byName    = route.instructions.map(i => i.mnemonic -> i.funct7).toMap
  private val resetCode = byName("AER_RESET")
  private val cfgCode   = byName("AER_CFG")
  private val runCode   = byName("AER_RUN")
  require((resetCode >> 4) == 2 && (cfgCode >> 4) == 3 && (runCode >> 4) == 4)

  @public val blink = IO(new BlinkIO(link, route))
  private val io    = blink

  // Single 128-bit beat holds 32 signed INT4 weights (0 KB private weight SRAM).
  private val laneWidth = 32

  // Minimal on-chip neuron state registers (~0.12 KB total for 32 lanes).
  val vm      = RegInit(VecInit(Seq.fill(laneWidth)(0.S(12.W))))
  val thresh  = RegInit(VecInit(Seq.fill(laneWidth)(1.U(12.W))))
  val leakVal = RegInit(VecInit(Seq.fill(laneWidth)(0.U(7.W))))

  val classCounts  = RegInit(VecInit(Seq.fill(16)(0.U(32.W))))
  val outputSpikes = RegInit(0.U(32.W))

  val sIdle :: sLoadCfg :: sStream :: sDrainWeights :: sFireAndLeak :: sEnqueueSpikes :: sFlushAer :: sWaitFlushAer :: sWriteOut :: sWaitWrite :: sComplete :: Nil =
    Enum(11)
  val state                                                                                                                                                        = RegInit(sIdle)

  val robReg   = Reg(UInt(link.robIdBits.W))
  val op1Bank  = Reg(UInt(link.bankIdBits.W))
  val op1Group = Reg(UInt(link.groupIdBits.W))
  val op2Bank  = Reg(UInt(link.bankIdBits.W))
  val op2Group = Reg(UInt(link.groupIdBits.W))
  val wrBank   = Reg(UInt(link.bankIdBits.W))
  val wrGroup  = Reg(UInt(link.groupIdBits.W))

  val numNeuronsReg = RegInit(32.U(6.W))
  val numHiddenReg  = RegInit(0.U(6.W))

  // Config load counters.
  val cfgTotalBeats = RegInit(0.U(8.W))
  val cfgReqIdx     = RegInit(0.U(8.W))
  val cfgRespIdx    = RegInit(0.U(8.W))
  val cfgBaseRow    = RegInit(0.U(16.W))

  // Bucket execution parameters.
  val aerTotalReg   = RegInit(0.U(16.W))
  val aerIssuedReg  = RegInit(0.U(16.W))
  val aerBaseRow    = RegInit(0.U(16.W))
  val wBaseRow      = RegInit(0.U(16.W))
  val outBaseRow    = RegInit(0.U(16.W))
  val emitAerOutReg = RegInit(false.B)
  val deferFireReg  = RegInit(false.B)

  // Double-buffered AER prefetch on bankRead(0).
  val aerBeatIdx          = RegInit(0.U(16.W))
  val aerSubIdx           = RegInit(0.U(3.W))
  val aerBeatValid        = RegInit(false.B)
  val aerBeatData         = Reg(UInt(128.W))
  val aerNextValid        = RegInit(false.B)
  val aerNextData         = Reg(UInt(128.W))
  val aerPrefetchInFlight = RegInit(false.B)

  // In-flight weight read counter on bankRead(1) (hides shared-Bank latency).
  val wInFlight   = RegInit(0.U(8.W))
  val fireMaskReg = RegInit(0.U(laneWidth.W))

  // Output AER packing buffer (8 x 16-bit events per 128-bit beat).
  val aerOutBuf      = RegInit(VecInit(Seq.fill(8)(0.U(16.W))))
  val aerOutCnt      = RegInit(0.U(4.W))
  val aerOutBeatIdx  = RegInit(0.U(16.W))
  val aerOutTotal    = RegInit(0.U(32.W))
  val aerFlushFinal  = RegInit(false.B)
  val aerResumeState = RegInit(sWriteOut)
  val wrBeatIdx      = RegInit(0.U(2.W))

  val funct7 = io.cmdReq.bits.funct
  val known  = funct7 === resetCode.U || funct7 === cfgCode.U || funct7 === runCode.U
  io.cmdReq.ready := state === sIdle

  when(io.cmdReq.fire) {
    assert(known, "AerBall: unsupported funct7")
    robReg   := io.cmdReq.bits.rob_id
    op1Bank  := io.cmdReq.bits.op1_bank
    op1Group := io.cmdReq.bits.op1_group
    op2Bank  := io.cmdReq.bits.op2_bank
    op2Group := io.cmdReq.bits.op2_group
    wrBank   := io.cmdReq.bits.wr_bank
    wrGroup  := io.cmdReq.bits.wr_group
    val rs2 = io.cmdReq.bits.rs2

    when(funct7 === resetCode.U) {
      for (i <- 0 until laneWidth) { vm(i) := 0.S }
      for (c <- 0 until 16) { classCounts(c) := 0.U }
      outputSpikes := 0.U
      state        := sComplete
    }.elsewhen(funct7 === cfgCode.U) {
      val nn  = rs2(5, 0)
      val cnt = rs2(23, 18)
      numNeuronsReg := nn
      numHiddenReg  := rs2(14, 9)
      cfgBaseRow    := rs2(62, 48)
      cfgTotalBeats := (cnt +& 3.U) >> 2
      cfgReqIdx     := 0.U
      cfgRespIdx    := 0.U
      state         := sLoadCfg
    }.elsewhen(funct7 === runCode.U) {
      aerTotalReg         := rs2(15, 0)
      aerBaseRow          := rs2(31, 16)
      wBaseRow            := rs2(47, 32)
      emitAerOutReg       := rs2(48)
      deferFireReg        := rs2(49)
      outBaseRow          := rs2(61, 50)
      aerIssuedReg        := 0.U
      aerBeatIdx          := 0.U
      aerSubIdx           := 0.U
      aerBeatValid        := false.B
      aerNextValid        := false.B
      aerPrefetchInFlight := false.B
      wInFlight           := 0.U
      aerOutCnt           := 0.U
      aerOutBeatIdx       := 0.U
      aerOutTotal         := 0.U
      aerFlushFinal       := false.B
      state               := Mux(rs2(15, 0) === 0.U, Mux(rs2(49), sComplete, sFireAndLeak), sStream)
    }
  }

  // Port 0: bankRead(0) -> Config load OR double-buffered AER prefetch.
  val br0 = io.bankRead(0)
  br0.bank_id  := op1Bank
  br0.rob_id   := robReg
  br0.group_id := op1Group

  val aerTotalBeats   = (aerTotalReg +& 7.U) >> 3
  val aerWantPrefetch =
    (state === sStream) && !aerPrefetchInFlight && (!aerBeatValid || !aerNextValid) && (aerBeatIdx < aerTotalBeats)
  val aerConsumedLast = WireDefault(false.B)

  br0.io.req.valid     := (state === sLoadCfg && cfgReqIdx < cfgTotalBeats) || aerWantPrefetch
  br0.io.req.bits.addr := Mux(state === sLoadCfg, cfgBaseRow + cfgReqIdx, aerBaseRow + aerBeatIdx)
  br0.io.resp.ready    := (state === sLoadCfg) || aerPrefetchInFlight

  when(br0.io.req.fire) {
    when(state === sLoadCfg) {
      cfgReqIdx := cfgReqIdx + 1.U
    }.otherwise {
      aerPrefetchInFlight := true.B
    }
  }

  when(state === sLoadCfg && br0.io.resp.fire) {
    val data  = br0.io.resp.bits.data.asUInt
    val baseN = cfgRespIdx << 2
    for (k <- 0 until 4) {
      val nIdx = baseN + k.U
      val word = data(32 * k + 31, 32 * k)
      when(nIdx < laneWidth.U) {
        thresh(nIdx(4, 0))  := word(23, 12)
        leakVal(nIdx(4, 0)) := word(30, 24)
        vm(nIdx(4, 0))      := 0.S
      }
    }
    cfgRespIdx := cfgRespIdx + 1.U
    when(cfgRespIdx + 1.U === cfgTotalBeats) {
      state := sComplete
    }
  }

  when(aerPrefetchInFlight && br0.io.resp.fire) {
    aerPrefetchInFlight := false.B
    aerBeatIdx          := aerBeatIdx + 1.U
    when(!aerBeatValid) {
      aerBeatData  := br0.io.resp.bits.data.asUInt
      aerBeatValid := true.B
      aerSubIdx    := 0.U
    }.elsewhen(!aerConsumedLast) {
      aerNextData  := br0.io.resp.bits.data.asUInt
      aerNextValid := true.B
    }
  }

  // Port 1: bankRead(1) -> Pipelined shared-Bank INT4 weight lookup (0 KB wMem).
  val br1 = io.bankRead(1)
  br1.bank_id  := op2Bank
  br1.rob_id   := robReg
  br1.group_id := op2Group

  val curEv16       = (aerBeatData >> (aerSubIdx << 4))(15, 0)
  val isMarker      = curEv16(15)
  val canIssueEvent = (state === sStream) && aerBeatValid && (aerIssuedReg < aerTotalReg)
  val issueWeightRd = canIssueEvent && !isMarker && (wInFlight < 64.U)

  br1.io.req.valid     := issueWeightRd
  br1.io.req.bits.addr := wBaseRow + curEv16(11, 0)
  br1.io.resp.ready    := true.B

  val advanceEvent = br1.io.req.fire || (canIssueEvent && isMarker)
  when(advanceEvent) {
    aerIssuedReg := aerIssuedReg + 1.U
    when(aerSubIdx === 7.U) {
      aerConsumedLast := true.B
      aerSubIdx       := 0.U
      when(aerNextValid) {
        aerBeatData  := aerNextData
        aerBeatValid := true.B
        aerNextValid := false.B
      }.elsewhen(aerPrefetchInFlight && br0.io.resp.fire) {
        aerBeatData  := br0.io.resp.bits.data.asUInt
        aerBeatValid := true.B
      }.otherwise {
        aerBeatValid := false.B
      }
    }.otherwise {
      aerSubIdx := aerSubIdx + 1.U
    }
  }

  val wReqFire  = br1.io.req.fire
  val wRespFire = br1.io.resp.fire
  when(wReqFire && !wRespFire) {
    wInFlight := wInFlight + 1.U
  }.elsewhen(!wReqFire && wRespFire) {
    wInFlight := wInFlight - 1.U
  }

  when(wRespFire) {
    val wData = br1.io.resp.bits.data.asUInt
    for (j <- 0 until laneWidth) {
      val active     = j.U < numNeuronsReg
      val w_j        = wData(4 * j + 3, 4 * j).asSInt
      val sum13      = vm(j).pad(13) +& w_j.pad(13)
      val sumClamped = Mux(
        sum13 > 2047.S,
        2047.S(12.W),
        Mux(sum13 < -2048.S, -2048.S(12.W), sum13(11, 0).asSInt)
      )
      when(active) {
        vm(j) := sumClamped
      }
    }
  }

  when(state === sStream && (aerIssuedReg >= aerTotalReg)) {
    state := sDrainWeights
  }

  when(state === sDrainWeights && wInFlight === 0.U) {
    when(deferFireReg) {
      state := sComplete
    }.otherwise {
      state := sFireAndLeak
    }
  }

  // Unified firing + reset + leak-toward-zero after the final bucket.
  when(state === sFireAndLeak) {
    val fires = Wire(Vec(laneWidth, Bool()))
    for (j <- 0 until laneWidth) {
      val active = j.U < numNeuronsReg
      val curV   = vm(j)
      val fired  = active && (curV >= 0.S) && (curV.asUInt >= thresh(j))
      fires(j) := fired
      val lk13    = leakVal(j).zext.pad(13)
      val posLk   = curV.pad(13) - lk13
      val negLk   = curV.pad(13) + lk13
      val leakedV = Mux(
        curV >= 0.S,
        Mux(posLk < 0.S, 0.S(12.W), posLk(11, 0).asSInt),
        Mux(negLk > 0.S, 0.S(12.W), negLk(11, 0).asSInt)
      )
      when(active) {
        vm(j) := Mux(fired, 0.S, leakedV)
      }
    }
    val fMask = fires.asUInt
    when(fMask =/= 0.U) {
      fireMaskReg := fMask
      state       := sEnqueueSpikes
    }.otherwise {
      wrBeatIdx := 0.U
      state     := sWriteOut
    }
  }

  when(state === sEnqueueSpikes) {
    val nIdx = PriorityEncoder(fireMaskReg)
    val rem  = fireMaskReg & (fireMaskReg - 1.U)
    fireMaskReg := rem

    when(emitAerOutReg) {
      aerOutBuf(aerOutCnt(2, 0)) := nIdx.pad(16)
      aerOutTotal                := aerOutTotal + 1.U
      outputSpikes               := outputSpikes + 1.U
      when(aerOutCnt === 7.U) {
        aerOutCnt      := 8.U
        aerFlushFinal  := (rem === 0.U)
        aerResumeState := Mux(rem === 0.U, sWriteOut, sEnqueueSpikes)
        state          := sFlushAer
      }.elsewhen(rem === 0.U) {
        aerOutCnt     := aerOutCnt + 1.U
        aerFlushFinal := true.B
        state         := sFlushAer
      }.otherwise {
        aerOutCnt := aerOutCnt + 1.U
        state     := sEnqueueSpikes
      }
    }.otherwise {
      when(nIdx >= numHiddenReg) {
        val cls = nIdx - numHiddenReg
        when(cls < 16.U) {
          classCounts(cls(3, 0)) := classCounts(cls(3, 0)) + 1.U
        }
        outputSpikes := outputSpikes + 1.U
      }
      when(rem === 0.U) {
        wrBeatIdx := 0.U
        state     := sWriteOut
      }
    }
  }

  // bankWrite(0) -> Class counters or packed 16-bit AER output.
  val bw = io.bankWrite(0)
  bw.bank_id  := wrBank
  bw.rob_id   := robReg
  bw.group_id := wrGroup

  val wrData = WireDefault(0.U(128.W))
  when(state === sFlushAer) {
    wrData := Cat(
      aerOutBuf(7),
      aerOutBuf(6),
      aerOutBuf(5),
      aerOutBuf(4),
      aerOutBuf(3),
      aerOutBuf(2),
      aerOutBuf(1),
      aerOutBuf(0)
    )
  }.otherwise {
    switch(wrBeatIdx) {
      is(0.U) {
        wrData := Mux(
          emitAerOutReg,
          Cat(outputSpikes, 0.U(32.W), aerOutTotal, 0.U(32.W)),
          Cat(classCounts(3), classCounts(2), classCounts(1), classCounts(0))
        )
      }
      is(1.U)(wrData := Cat(classCounts(7), classCounts(6), classCounts(5), classCounts(4)))
      is(2.U)(wrData := Cat(outputSpikes, 0.U(32.W), classCounts(9), classCounts(8)))
    }
  }

  bw.io.req.valid               := state === sWriteOut || state === sFlushAer
  bw.io.req.bits.addr           := Mux(state === sFlushAer, outBaseRow + 1.U + aerOutBeatIdx, outBaseRow + wrBeatIdx)
  bw.io.req.bits.data           := wrData
  bw.io.req.bits.mask.foreach(_ := true.B)
  bw.io.resp.ready              := state === sWaitWrite || state === sWaitFlushAer || ((state === sWriteOut || state === sFlushAer) && bw.io.req.ready)

  when(bw.io.req.fire) {
    state := Mux(state === sFlushAer, sWaitFlushAer, sWaitWrite)
  }
  when(bw.io.resp.fire) {
    assert(bw.io.resp.bits.ok, "AerBall: bank write failed")
    when(state === sWaitFlushAer) {
      for (i <- 0 until 8) { aerOutBuf(i) := 0.U }
      aerOutCnt     := 0.U
      aerOutBeatIdx := aerOutBeatIdx + 1.U
      when(aerFlushFinal) {
        aerFlushFinal := false.B
        wrBeatIdx     := 0.U
        state         := sWriteOut
      }.otherwise {
        state := aerResumeState
      }
    }.otherwise {
      when(emitAerOutReg || wrBeatIdx === 2.U) {
        state := sComplete
      }.otherwise {
        wrBeatIdx := wrBeatIdx + 1.U
        state     := sWriteOut
      }
    }
  }

  io.cmdResp.valid            := state === sComplete
  io.cmdResp.bits.rob_id      := robReg
  when(io.cmdResp.fire)(state := sIdle)

  io.status.idle    := state === sIdle
  io.status.running := state =/= sIdle
}

object AerBall extends BallFactory {
  def instantiate(link: BlinkParam, route: BallRouteParam, expansion: Option[ExpansionParam]): BallPorts =
    BallPorts(Instantiate(new AerBall(link, route)).blink, None)
}
