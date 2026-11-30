package examples.hart.gemmini.native

import chisel3._
import chisel3.util._
import chisel3.experimental.annotate
import sifive.enterprise.firrtl.NestedPrefixModulesAnnotation
import org.chipsalliance.cde.config._
import freechips.rocketchip.diplomacy._
import freechips.rocketchip.resources.BindingScope
import freechips.rocketchip.devices.tilelink.{DevNullParams, TLError}
import freechips.rocketchip.amba.axi4._
import freechips.rocketchip.tilelink._
import freechips.rocketchip.tile._
import freechips.rocketchip.subsystem._
import freechips.rocketchip.prci._
import freechips.rocketchip.interrupts._

class Native(implicit p: Parameters) extends LazyModule with BindingScope {
  val params      = p(TilesLocated(InSubsystem)).head.asInstanceOf[RocketTileAttachParams]
  val tile        =
    LazyModule(new RocketTile(params.tileParams, params.crossingParams, HartsWontDeduplicate(params.tileParams)))
  val trace       = tile.traceSourceNode.makeSink()
  val hart        = BundleBridgeSource(() => UInt(1.W))
  val resetVector = BundleBridgeSource(() => UInt(44.W))
  tile.hartIdNode      := hart
  tile.resetVectorNode := resetVector
  val irqs = IntSourceNode(IntSourcePortSimple(5, ports = 1, sources = 1))
  tile.intInwardNode := irqs

  val notifications = Seq(tile.wfiNode, tile.haltNode, tile.ceaseNode).map { source =>
    val sink = IntSinkNode(IntSinkPortSimple(1, 1)); sink := source; sink
  }

  val bus = LazyModule(new TLXbar)

  val error = LazyModule(new TLError(
    DevNullParams(Seq(AddressSet(0x3000, 0xfff)), maxAtomic = 8, maxTransfer = 64),
    beatBytes = 16
  ))

  error.node := bus.node
  bus.node :=* tile.masterNode

  val memory = AXI4SlaveNode(Seq(AXI4SlavePortParameters(
    Seq(AXI4SlaveParameters(
      address = AddressSet(0, (BigInt(1) << 44) - 1).subtract(AddressSet(0, 0x7fffffffL)),
      regionType = RegionType.UNCACHED,
      executable = true,
      supportsRead = TransferSizes(1, 64),
      supportsWrite = TransferSizes(1, 64),
      interleavedId = Some(0)
    )),
    beatBytes = 16
  )))

  memory       := AXI4Buffer()      := AXI4UserYanker()   := AXI4IdIndexer(4) := AXI4Deinterleaver(64) :=
    TLToAXI4() := TLWidthWidget(16) := TLBroadcast(64, 4) := bus.node

  val peripherals = AXI4SlaveNode(Seq(AXI4SlavePortParameters(
    Seq(AXI4SlaveParameters(
      address = AddressSet(0, 0x7fffffffL).subtract(AddressSet(0x3000, 0xfff)),
      regionType = RegionType.UNCACHED,
      executable = true,
      supportsRead = TransferSizes(1, 16),
      supportsWrite = TransferSizes(1, 16),
      interleavedId = Some(0)
    )),
    beatBytes = 16
  )))

  // Split DMA-sized requests into the single-beat accesses accepted by device peripherals.
  peripherals  := AXI4Buffer()                               := AXI4UserYanker()  := AXI4IdIndexer(4) := AXI4Deinterleaver(64) :=
    TLToAXI4() := TLFragmenter(16, 64, holdFirstDeny = true) := TLWidthWidget(16) := bus.node

  lazy val module = new LazyModuleImp(this) {
    annotate(this)(Seq(NestedPrefixModulesAnnotation(this.toNamed, "GemminiHart", true)))

    val io = IO(new Bundle {
      val resetVector = Input(UInt(44.W))
      val interrupts  = Input(Vec(4, Bool()))
    })

    val memoryAXI      = memory.makeIOs()
    val peripheralsAXI = peripherals.makeIOs()
    hart.bundle        := 0.U
    resetVector.bundle := io.resetVector
    irqs.out.head._1   := VecInit(false.B +: io.interrupts.toSeq)
  }

}

object Emit extends App {

  implicit val p: Parameters =
    new Config((site, here, up) => {
      case TilesLocated(InSubsystem) => up(TilesLocated(InSubsystem)).map {
          case tile: RocketTileAttachParams =>
            tile.copy(tileParams = tile.tileParams.copy(core = tile.tileParams.core.copy(pgLevels = 4)))
        }
      case MaxHartIdBits             => 1
      case SystemBusKey              => up(SystemBusKey).copy(beatBytes = 16)
    }) ++ new _root_.gemmini.DefaultGemminiConfig(
      // SRAMs are single-ported: the accumulator banks read-modify-write in sub-banks.
      _root_.gemmini.GemminiConfigs.defaultConfig.copy(acc_singleported = true, acc_sub_banks = 2)
    ) ++ new freechips.rocketchip.rocket.WithNBigCores(1) ++ new BaseSubsystemConfig

  val native = LazyModule(new Native)
  // Sequential memories leave the core as external modules listed in GemminiHart.mems.conf, which
  // synthesis maps to SRAM macros.
  _root_.circt.stage.ChiselStage.emitSystemVerilogFile(
    native.module,
    args ++ Array("--split-verilog"),
    firtoolOpts = Array("--disable-all-randomization", "--repl-seq-mem", "--repl-seq-mem-file=GemminiHart.mems.conf")
  )

  // Simulation and FPGA take a model of each external memory; synthesis replaces the model with the
  // SRAM wrapper of the same name.
  val directory = java.nio.file.Paths.get(args(args.indexOf("--target-dir") + 1))
  val memories  = java.nio.file.Files.readAllLines(directory.resolve("GemminiHart.mems.conf")).toArray.toSeq
    .map(_.toString).filter(_.nonEmpty).map(_.split(" ").toSeq)
  val models    = directory.resolve("memories")
  _root_.circt.stage.ChiselStage.emitSystemVerilogFile(
    new MemoryModels(memories),
    Array("--target-dir", models.toString, "--split-verilog"),
    firtoolOpts = Array("--disable-all-randomization")
  )
  // The top only keeps the models emitted.
  java.nio.file.Files.delete(models.resolve("GemminiHartMemoryModels.sv"))
  val list      = models.resolve("filelist.f")
  java.nio.file.Files.write(
    list,
    java.nio.file.Files.readAllLines(list).toArray.toSeq.map(_.toString).filterNot(_.endsWith(
      "GemminiHartMemoryModels.sv"
    ))
      .mkString("", "\n", "\n").getBytes
  )
}

// A line of mems.conf: name <n> depth <d> width <w> ports rw|mrw [mask_gran <g>].
class MemoryModel(line: Seq[String]) extends RawModule {
  require(line(0) == "name" && line(2) == "depth" && line(4) == "width" && line(6) == "ports", line.mkString(" "))
  val depth = line(3).toInt
  val width = line(5).toInt

  val masked = line(7) match {
    case "rw"  => require(line.length == 8, line.mkString(" ")); false
    case "mrw" => require(line.length == 10 && line(8) == "mask_gran", line.mkString(" ")); true
    case _     => throw new IllegalArgumentException(s"only single-port memories: ${line.mkString(" ")}")
  }

  val lanes                = if (masked) width / line(9).toInt else 1
  override def desiredName = line(1)

  val io = FlatIO(new Bundle {
    val RW0_addr  = Input(UInt(log2Ceil(depth).W))
    val RW0_en    = Input(Bool())
    val RW0_clk   = Input(Clock())
    val RW0_wmode = Input(Bool())
    val RW0_wdata = Input(UInt(width.W))
    val RW0_rdata = Output(UInt(width.W))
    val RW0_wmask = Option.when(masked)(Input(UInt(lanes.W)))
  })

  withClock(io.RW0_clk) {
    val array = SyncReadMem(depth, Vec(lanes, UInt((width / lanes).W)))
    // As the SRAM macro, the output holds the last read while no read is issued.
    val read  = io.RW0_en && !io.RW0_wmode
    val data  = array.read(io.RW0_addr, read).asUInt
    val valid = RegNext(read)
    io.RW0_rdata := Mux(valid, data, RegEnable(data, valid))
    when(io.RW0_en && io.RW0_wmode) {
      array.write(
        io.RW0_addr,
        io.RW0_wdata.asTypeOf(Vec(lanes, UInt((width / lanes).W))),
        io.RW0_wmask.getOrElse(1.U(1.W)).asBools
      )
    }
  }
}

class MemoryModels(memories: Seq[Seq[String]]) extends RawModule {
  override def desiredName = "GemminiHartMemoryModels"
  memories.foreach { line =>
    val model = Module(new MemoryModel(line))
    val ports = IO(chiselTypeOf(model.io)).suggestName(line(1))
    model.io <> ports
  }
}
