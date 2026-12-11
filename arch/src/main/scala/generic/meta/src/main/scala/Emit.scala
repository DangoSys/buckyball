package framework.generic.meta

import java.nio.file.Paths

object Emit extends App {
  val Array("--hart-id", hartId, "--reset-vector", resetVector, "--output-dir", output) = args
  _root_.circt.stage.ChiselStage.emitSystemVerilogFile(
    new Hart(MetaParam(hartId.toInt, BigInt(resetVector, 16))),
    args = Array("--target-dir", Paths.get(output, "Hart").toString, "--split-verilog")
  )
}
