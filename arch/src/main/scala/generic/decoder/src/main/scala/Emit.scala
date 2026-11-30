package framework.generic.decoder

import java.nio.file.Paths

object Emit extends App {
  val Array("--output-dir", output) = args
  _root_.circt.stage.ChiselStage.emitSystemVerilogFile(
    new Decoder,
    args = Array("--target-dir", Paths.get(output, "Decoder").toString, "--split-verilog")
  )
}
