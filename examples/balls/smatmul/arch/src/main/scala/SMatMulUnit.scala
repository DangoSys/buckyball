package examples.balls.smatmul

import chisel3._
import chisel3.util._
import chisel3.experimental.hierarchy.{instantiable, public, Instance, Instantiate}
import framework.balldomain.rs.{BallRsComplete, BallRsIssue}
import framework.balldomain.blink.{BallStatus, BankRead, BankWrite}
import framework.top.GlobalConfig
import examples.balls.smatmul.configs.SMatMulBallParam

@instantiable
class SMatMulUnit(val b: GlobalConfig) extends Module {
  private val param         = SMatMulBallParam(b)
  private val rows          = param.tileRows
  private val cols          = param.tileCols
  private val beatBits      = b.memDomain.bankWidth
  private val resultBits    = cols * 32
  private val resultWords   = resultBits / beatBits
  private val beatsPerRow   = 128 / beatBits // DMA offsets count 16-byte rows.
  private val logicalRows   = b.memDomain.bankEntries / beatsPerRow
  private val biasLines     = resultBits / 128
  private val kShift        = log2Ceil(cols)
  require((cols == 8 || cols == 16) && cols * 8 == beatBits)
  require(rows == 8, "SMatMul uses 8-row tiles")
  private val addressWidth  = log2Ceil(b.memDomain.bankEntries)
  private val bankIdWidth   = b.memDomain.vbankIdWidth
  private val maxOutputRows = b.memDomain.bankEntries / resultWords
  private val accDepth      = maxOutputRows.max(32)
  private val accAddrWidth  = log2Ceil(accDepth)

  private val mapping = b.ballDomain.ballIdMappings
    .find(_.ballName == "SMatMulBall")
    .getOrElse(throw new IllegalArgumentException("SMatMulBall not found in config"))

  private val osFunct = b.ballDomain.ballISA
    .find(_.mnemonic == "SMATMUL_OS")
    .map(_.funct7)
    .getOrElse(throw new IllegalArgumentException("SMATMUL_OS not found in ballISA"))

  private val biasFunct = b.ballDomain.ballISA
    .find(_.mnemonic == "SMATMUL_BIAS")
    .map(_.funct7)
    .getOrElse(throw new IllegalArgumentException("SMATMUL_BIAS not found in ballISA"))

  require(mapping.inBW == 2, "SMatMulBall requires inBW=2")
  require(mapping.outBW == 1, "SMatMulBall requires outBW=1")
  require(b.memDomain.bankMaskLen == beatBits / 8, "SMatMulBall requires byte enables")
  require(b.memDomain.bankEntries % resultWords == 0, "SMatMulBall bank depth must hold whole result rows")
  require(maxOutputRows >= rows, "SMatMulBall accumulator must hold at least one tile")
  require((osFunct >> 4) == 4, "SMATMUL_OS must encode two reads and one write")
  require((biasFunct >> 4) == 1, "SMATMUL_BIAS must encode one read")

  @public val io = IO(new Bundle {
    val cmdReq       = Flipped(Decoupled(new BallRsIssue(b)))
    val cmdResp      = Decoupled(new BallRsComplete(b))
    val bankRead     = Vec(mapping.inBW, Flipped(new BankRead(b)))
    val bankWrite    = Vec(mapping.outBW, Flipped(new BankWrite(b)))
    val channelReady = Input(Bool())
    val status       = new BallStatus
  })

  private val Seq(
    idle,
    waitForChannels,
    biasReadReq,
    biasReadResp,
    initAccumulator,
    loadTile,
    runArray,
    readAccumulator,
    writeAccumulator,
    readResult,
    holdResult,
    writeResult,
    waitForCWrite,
    complete
  ) = Enum(14)

  private val state = RegInit(idle)

  private val robId    = RegInit(0.U(log2Up(b.frontend.rob_entries).W))
  private val isSub    = RegInit(false.B)
  private val subRobId = RegInit(0.U(log2Up(b.frontend.sub_rob_depth * 4).W))

  private val biasCommand = RegInit(false.B)
  private val firstBlock  = RegInit(false.B)
  private val lastBlock   = RegInit(false.B)
  private val vectorMode  = RegInit(false.B)
  // rs2[32] selects a two-beat row stride, rs2[33] selects the
  // column offset and accumulator context. Each instruction writes N=cols.
  private val strided     = RegInit(false.B)
  private val context     = RegInit(0.U(1.W))
  private val biasValid   = RegInit(VecInit(Seq.fill(2)(false.B)))
  private val chainLive   = RegInit(VecInit(Seq.fill(2)(false.B)))
  private val chainStride = Reg(Vec(2, Bool()))
  private val biasBank    = RegInit(0.U(bankIdWidth.W))
  private val biasBase    = RegInit(0.U(log2Ceil(b.memDomain.bankEntries).W))
  private val biasRow     = RegInit(0.U(log2Ceil(resultWords).W))
  private val biasWords   = Reg(Vec(2, Vec(resultWords, UInt(beatBits.W))))

  private val aBank      = RegInit(0.U(bankIdWidth.W))
  private val bBank      = RegInit(0.U(bankIdWidth.W))
  private val cBank      = RegInit(0.U(bankIdWidth.W))
  private val cBase      = RegInit(0.U(addressWidth.W))
  private val chainRows  = Reg(Vec(2, UInt(12.W)))
  private val chainCBank = Reg(Vec(2, UInt(bankIdWidth.W)))
  private val chainCBase = Reg(Vec(2, UInt(addressWidth.W)))

  private val outputTileCount    = RegInit(0.U(8.W))
  private val reductionTileCount = RegInit(0.U(8.W))
  private val outputTile         = RegInit(0.U(8.W))
  private val reductionTile      = RegInit(0.U(8.W))
  private val accumulatorRow     = RegInit(0.U(4.W))
  private val resultRow          = RegInit(0.U(4.W))
  private val outputWord         = RegInit(0.U(log2Ceil(resultWords).W))
  private val aRowsRequested     = RegInit(0.U(log2Ceil(rows + 1).W))
  private val aRowsStored        = RegInit(0.U(log2Ceil(rows + 1).W))
  private val bRowsRequested     = RegInit(0.U(log2Ceil(cols + 1).W))
  private val bRowsStored        = RegInit(0.U(log2Ceil(cols + 1).W))
  private val cRowData           = Reg(UInt(resultBits.W))

  private val aRows       = Reg(Vec(rows, UInt(beatBits.W)))
  private val bRows       = Reg(Vec(cols, UInt(beatBits.W)))
  private val accumulator = SyncReadMem(accDepth, UInt(resultBits.W))
  private val array: Instance[Array] = Instantiate(new Array(b))

  private val computeGlobalRow = outputTile * rows.U + accumulatorRow
  private val resultGlobalRow  = outputTile * rows.U + resultRow
  private val accumulatorRead  = state === readAccumulator || state === readResult
  private val accumulatorWrite = state === initAccumulator || state === writeAccumulator

  private def resultIndex(row: UInt): UInt = Mux(strided, Cat(row, context), row)
  private val accumulatorAddress =
    resultIndex(Mux(state === readResult, resultGlobalRow, computeGlobalRow))(accAddrWidth - 1, 0)
  private val biasData = biasWords(context).asUInt
  private val accumulatorWriteData = Wire(UInt(resultBits.W))

  private val accumulatorData = accumulator.readWrite(
    accumulatorAddress,
    accumulatorWriteData,
    accumulatorRead || accumulatorWrite,
    accumulatorWrite
  )

  private val accumulatedResult = Wire(Vec(cols, UInt(32.W)))
  for (column <- 0 until cols) {
    val oldValue = accumulatorData(32 * column + 31, 32 * column).asSInt
    val newValue = array.io.result(accumulatorRow(log2Ceil(rows) - 1, 0))(32 * column + 31, 32 * column).asSInt
    accumulatedResult(column) := (oldValue + newValue).asUInt
  }
  accumulatorWriteData := Mux(state === initAccumulator, biasData, accumulatedResult.asUInt)

  private val tile = outputTile * reductionTileCount + reductionTile
  // A is either packed by native K tiles or stored as pairs of adjacent
  // K tiles per row. A vector is contiguous in both layouts.
  private val aLine = Mux(vectorMode, reductionTile,
    Mux(strided, Cat((tile >> 1) * rows.U + aRowsRequested, reductionTile(0)),
      tile * rows.U + aRowsRequested))
  private val bRow = reductionTile * cols.U + bRowsRequested
  private val bLine = Mux(strided, Cat(bRow, context), bRow)
  private val cLine = cBase * beatsPerRow.U +& resultIndex(resultGlobalRow) * resultWords.U +& outputWord
  private val aCount = Mux(vectorMode, 1.U, rows.U)

  for (port <- 0 until mapping.inBW) {
    io.bankRead(port).rob_id           := robId
    io.bankRead(port).ball_id          := 0.U
    io.bankRead(port).bank_id          := Mux(port.U === 0.U, aBank, bBank)
    io.bankRead(port).group_id         := 0.U
    io.bankRead(port).io.req.valid     := false.B
    io.bankRead(port).io.req.bits.addr := 0.U
    io.bankRead(port).io.resp.ready    := false.B
  }
  io.bankRead(0).bank_id := Mux(state === biasReadReq || state === biasReadResp, biasBank, aBank)
  io.bankRead(0).io.req.valid     := Mux(
    state === biasReadReq,
    true.B,
    state === loadTile && aRowsRequested < aCount
  )
  io.bankRead(0).io.req.bits.addr := Mux(
    state === biasReadReq,
    (biasBase * beatsPerRow.U +& biasRow)(addressWidth - 1, 0),
    aLine(addressWidth - 1, 0)
  )
  io.bankRead(0).io.resp.ready    := state === biasReadResp || (state === loadTile && aRowsStored < rows.U)
  io.bankRead(1).io.req.valid     := state === loadTile && bRowsRequested < cols.U
  io.bankRead(1).io.req.bits.addr := bLine(addressWidth - 1, 0)
  io.bankRead(1).io.resp.ready    := state === loadTile && bRowsStored < cols.U

  private val cWords = cRowData.asTypeOf(Vec(resultWords, UInt(beatBits.W)))
  io.bankWrite(0).rob_id           := robId
  io.bankWrite(0).ball_id          := 0.U
  io.bankWrite(0).bank_id          := cBank
  io.bankWrite(0).group_id         := 0.U
  io.bankWrite(0).io.req.valid     := state === writeResult
  io.bankWrite(0).io.req.bits.addr := cLine(addressWidth - 1, 0)
  io.bankWrite(0).io.req.bits.data := cWords(outputWord)
  io.bankWrite(0).io.req.bits.mask := VecInit(Seq.fill(b.memDomain.bankMaskLen)(true.B))
  io.bankWrite(0).io.resp.ready    := state === waitForCWrite

  array.io.start := state === loadTile &&
    aRowsStored === aCount && bRowsStored === cols.U
  array.io.aRows := aRows
  array.io.bRows := bRows

  io.cmdReq.ready            := state === idle
  io.cmdResp.valid           := state === complete
  io.cmdResp.bits.rob_id     := robId
  io.cmdResp.bits.is_sub     := isSub
  io.cmdResp.bits.sub_rob_id := subRobId
  io.status.idle             := state === idle
  io.status.running          := state =/= idle && state =/= complete

  when(io.cmdReq.fire) {
    val command   = io.cmdReq.bits.cmd
    val isBias    = command.funct7 === biasFunct.U
    val isMatmul  = command.funct7 === osFunct.U
    val rows      = command.rs2(11, 0)
    val columns   = command.rs2(23, 12)
    val reduction = command.iter
    val first     = command.rs2(24)
    val last      = command.rs2(25)

    assert(isBias || isMatmul, "SMatMulBall received an unknown funct7")
    assert(command.rs1(9, 0) < b.memDomain.virtualBankCount.U, "SMatMulBall input bank 0 is invalid")

    robId       := io.cmdReq.bits.rob_id
    isSub       := io.cmdReq.bits.is_sub
    subRobId    := io.cmdReq.bits.sub_rob_id
    val ctx     = command.rs2(33).asUInt
    val stride2 = command.rs2(32)
    context     := ctx
    strided     := stride2
    biasCommand := isBias

    when(isBias) {
      assert(command.rs1(29, 10) === 0.U, "SMATMUL_BIAS reserves bank1 and bank2")
      assert(command.iter === biasLines.U, "SMATMUL_BIAS length must match N")
      assert(!command.rs2(63, 34).orR && !command.rs2(32, 7).orR, "Invalid SMATMUL_BIAS fields")
      assert(
        command.rs2(6, 0) +& biasLines.U <= logicalRows.U,
        "SMATMUL_BIAS inputBase plus bias rows must fit one bank"
      )
      assert(
        command.op1_col === 1.U && command.op2_col === 0.U && command.wr_col === 0.U,
        "SMATMUL_BIAS requires exactly one input bank"
      )
      assert(!chainLive.asUInt.orR, "SMATMUL_BIAS cannot replace bias during an accumulation chain")
      biasBank := command.op1_bank
      biasBase := command.rs2(6, 0)
      biasRow  := 0.U
    }.otherwise {
      assert(command.rs1(19, 10) < b.memDomain.virtualBankCount.U, "SMATMUL_OS input bank 1 is invalid")
      assert(command.rs1(29, 20) < b.memDomain.virtualBankCount.U, "SMATMUL_OS output bank is invalid")
      assert(
        command.op1_bank =/= command.op2_bank && command.op1_bank =/= command.wr_bank &&
          command.op2_bank =/= command.wr_bank,
        "SMATMUL_OS requires distinct A, B, and C banks"
      )
      assert(
        command.op1_col === 1.U && command.op2_col === 1.U && command.wr_col === 1.U,
        "SMATMUL_OS requires one physical bank per operand"
      )
      assert(
        rows === 1.U || (rows =/= 0.U && rows(2, 0) === 0.U),
        "SMATMUL_OS M must be one or a positive multiple of 8"
      )
      assert(columns === cols.U, "SMATMUL_OS N must match the physical array")
      assert(reduction =/= 0.U && !reduction(kShift - 1, 0).orR, "Invalid K tile count")
      assert(!command.rs2(63, 34).orR && (stride2 || !ctx.orR), "Invalid SMATMUL_OS addressing")
      when(stride2) {
        assert((cols == 8).B && !reduction(kShift), "Strided A requires paired K tiles")
      }
      assert((rows * reduction >> kShift) <= b.memDomain.bankEntries.U, "SMATMUL_OS A overflow")
      assert(Mux(stride2, reduction << 1, reduction) <= b.memDomain.bankEntries.U, "SMATMUL_OS B overflow")
      val span = Mux(stride2, rows << 1, rows)
      assert(command.rs2(31, 26) +& span * biasLines.U <= logicalRows.U, "SMATMUL_OS C overflow")
      assert(!chainLive(~ctx) || (stride2 && chainStride(~ctx)), "Accumulator contexts overlap")
      when(first) {
        assert(!chainLive(ctx), "SMATMUL_OS first block cannot start while a chain is live")
        assert(biasValid(ctx), "SMATMUL_OS first block requires a bias preload")
        chainStride(ctx) := stride2
        chainLive(ctx)  := true.B
        chainRows(ctx)  := rows
        chainCBank(ctx) := command.wr_bank
        chainCBase(ctx) := command.rs2(31, 26)
      }.otherwise {
        assert(chainLive(ctx), "SMATMUL_OS continuation requires a live chain")
        assert(
          stride2 === chainStride(ctx) && rows === chainRows(ctx) && command.wr_bank === chainCBank(ctx) &&
            command.rs2(31, 26) === chainCBase(ctx),
          "SMATMUL_OS continuation changed M or C destination/base"
        )
      }

      firstBlock         := first
      lastBlock          := last
      vectorMode         := rows === 1.U
      aBank              := command.op1_bank
      bBank              := command.op2_bank
      cBank              := command.wr_bank
      cBase              := command.rs2(31, 26)
      outputTileCount    := Mux(rows === 1.U, 1.U, rows >> 3)
      reductionTileCount := reduction >> kShift
      outputTile         := 0.U
      reductionTile      := 0.U
      accumulatorRow     := 0.U
      resultRow          := 0.U
      outputWord         := 0.U
      aRowsRequested     := 0.U
      aRowsStored        := 0.U
      bRowsRequested     := 0.U
      bRowsStored        := 0.U
      for (row <- 1 until aRows.length) {
        aRows(row) := 0.U
      }
    }
    state := waitForChannels
  }

  when(state === waitForChannels && io.channelReady) {
    state := Mux(biasCommand, biasReadReq, Mux(firstBlock, initAccumulator, loadTile))
  }

  when(state === biasReadReq && io.bankRead(0).io.req.fire) {
    state := biasReadResp
  }
  when(state === biasReadResp && io.bankRead(0).io.resp.fire) {
    biasWords(context)(biasRow) := io.bankRead(0).io.resp.bits.data
    when(biasRow === (resultWords - 1).U) {
      biasValid(context) := true.B
      state     := complete
    }.otherwise {
      biasRow := biasRow + 1.U
      state   := biasReadReq
    }
  }

  when(state === initAccumulator) {
    when(accumulatorRow === Mux(vectorMode, 0.U, (rows - 1).U)) {
      accumulatorRow := 0.U
      when(outputTile + 1.U === outputTileCount) {
        outputTile     := 0.U
        reductionTile  := 0.U
        aRowsRequested := 0.U
        aRowsStored    := 0.U
        bRowsRequested := 0.U
        bRowsStored    := 0.U
        state          := loadTile
      }.otherwise {
        outputTile := outputTile + 1.U
      }
    }.otherwise {
      accumulatorRow := accumulatorRow + 1.U
    }
  }

  when(state === loadTile) {
    when(io.bankRead(0).io.req.fire)(aRowsRequested := aRowsRequested + 1.U)
    when(io.bankRead(1).io.req.fire)(bRowsRequested := bRowsRequested + 1.U)
    when(io.bankRead(0).io.resp.fire) {
      aRows(aRowsStored(log2Ceil(rows) - 1, 0)) := io.bankRead(0).io.resp.bits.data
      aRowsStored              := aRowsStored + 1.U
    }
    when(io.bankRead(1).io.resp.fire) {
      bRows(bRowsStored(log2Ceil(cols) - 1, 0)) := io.bankRead(1).io.resp.bits.data
      bRowsStored              := bRowsStored + 1.U
    }
    when(aRowsStored === aCount && bRowsStored === cols.U) {
      state := runArray
    }
  }

  when(state === runArray && array.io.done) {
    accumulatorRow := 0.U
    state          := readAccumulator
  }
  when(state === readAccumulator) {
    state := writeAccumulator
  }
  when(state === writeAccumulator) {
    when(accumulatorRow === Mux(vectorMode, 0.U, (rows - 1).U)) {
      accumulatorRow := 0.U
      when(reductionTile + 1.U < reductionTileCount) {
        reductionTile  := reductionTile + 1.U
        aRowsRequested := 0.U
        aRowsStored    := 0.U
        bRowsRequested := 0.U
        bRowsStored    := 0.U
        state          := loadTile
      }.elsewhen(outputTile + 1.U < outputTileCount) {
        outputTile     := outputTile + 1.U
        reductionTile  := 0.U
        aRowsRequested := 0.U
        aRowsStored    := 0.U
        bRowsRequested := 0.U
        bRowsStored    := 0.U
        state          := loadTile
      }.otherwise {
        when(lastBlock) {
          outputTile := 0.U
          resultRow  := 0.U
          state      := readResult
        }.otherwise {
          state := complete
        }
      }
    }.otherwise {
      accumulatorRow := accumulatorRow + 1.U
      state          := readAccumulator
    }
  }

  when(state === readResult) {
    outputWord := 0.U
    state      := holdResult
  }
  when(state === holdResult) {
    cRowData := accumulatorData
    state    := writeResult
  }
  when(state === writeResult && io.bankWrite(0).io.req.fire) {
    state := waitForCWrite
  }
  when(state === waitForCWrite && io.bankWrite(0).io.resp.fire) {
    when(outputWord =/= (resultWords - 1).U) {
      outputWord := outputWord + 1.U
      state      := writeResult
    }.elsewhen(resultRow =/= Mux(vectorMode, 0.U, (rows - 1).U)) {
      resultRow := resultRow + 1.U
      state     := readResult
    }.elsewhen(outputTile + 1.U < outputTileCount) {
      outputTile := outputTile + 1.U
      resultRow  := 0.U
      state      := readResult
    }.otherwise {
      chainLive(context) := false.B
      state     := complete
    }
  }

  when(state === complete && io.cmdResp.fire) {
    state := idle
  }
}
