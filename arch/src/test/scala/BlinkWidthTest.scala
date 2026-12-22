package framework.balldomain.blink

import chisel3._
import chisel3.simulator.EphemeralSimulator._
import framework.system.configloader.ChipLoader
import framework.top.GlobalConfig

/** Run from soc-generator with sbt 'buckyball/Test/runMain framework.balldomain.blink.BlinkWidthTest'. */
object BlinkWidthTest extends App {
  val config = ChipLoader.load("generator/buckyball/src/examples/chips/pebble/configs/generated/chip.pb")
    .tiles.head.cores.head.get
  val m = config.memDomain
  require((m.bankNum, m.bankEntries, m.bankWidth, m.bankMaskLen) == (8, 256, 64, 8))

  class Harness(b: GlobalConfig) extends Module {
    private val client = BlinkWidth.clientConfig(b)
    val read = IO(new BankRead(client))
    val write = IO(new BankWrite(client))
    val rd = IO(Flipped(new BankRead(b)))
    val wr = IO(Flipped(new BankWrite(b)))
    BlinkWidth.read(read, rd)
    BlinkWidth.write(write, wr)
  }

  simulate(new Harness(config)) { dut =>
    val in = dut.write.io
    val out = dut.wr.io
    val r = dut.read.io
    val p = dut.rd.io
    val low = BigInt("fedcba9876543210", 16)
    val high = BigInt("0123456789abcdef", 16)
    val word = (high << 64) | low
    in.req.valid.poke(false.B)
    r.req.valid.poke(false.B)
    out.req.ready.poke(false.B)
    p.req.ready.poke(false.B)
    out.resp.valid.poke(false.B)
    p.resp.valid.poke(false.B)
    in.resp.ready.poke(false.B)
    r.resp.ready.poke(false.B)
    dut.reset.poke(true.B)
    dut.clock.step()
    dut.reset.poke(false.B)

    dut.write.bank_id.poke(23.U)
    dut.write.group_id.poke(7.U)
    in.req.bits.addr.poke(127.U)
    in.req.bits.data.poke(word.U)
    for (i <- 0 until 16) in.req.bits.mask(i).poke(((0xa53c >> i) & 1).B)
    in.req.valid.poke(true.B)
    in.req.ready.expect(true.B)
    dut.clock.step()
    in.req.valid.poke(false.B)
    in.req.bits.data.poke(0.U)
    dut.write.bank_id.poke(0.U)
    for (i <- 0 until 2) {
      dut.clock.step(2)
      out.req.valid.expect(true.B)
      dut.wr.bank_id.expect(23.U)
      dut.wr.group_id.expect(7.U)
      out.req.bits.addr.expect((254 + i).U)
      out.req.bits.data.expect((if (i == 0) low else high).U)
      for (k <- 0 until 8) out.req.bits.mask(k).expect(((0xa53c >> (8 * i + k)) & 1).B)
      out.req.ready.poke(true.B)
      dut.clock.step()
      out.req.ready.poke(false.B)
      out.resp.valid.poke(true.B)
      out.resp.bits.ok.poke((i == 1).B)
      in.resp.valid.expect((i == 1).B)
      if (i == 1) {
        in.resp.bits.ok.expect(false.B)
        in.resp.ready.poke(true.B)
      }
      dut.clock.step()
      out.resp.valid.poke(false.B)
    }
    in.req.ready.expect(true.B)

    r.req.bits.addr.poke(0.U)
    r.req.valid.poke(true.B)
    dut.clock.step()
    r.req.valid.poke(false.B)
    for (i <- 0 until 2) {
      p.req.valid.expect(true.B)
      p.req.bits.addr.expect(i.U)
      p.req.ready.poke(true.B)
      dut.clock.step()
      p.resp.valid.poke(true.B)
      p.resp.bits.data.poke((if (i == 0) low else high).U)
      r.resp.valid.expect((i == 1).B)
      if (i == 1) {
        p.resp.ready.expect(false.B)
        dut.clock.step(2)
        r.resp.bits.data.expect(word.U)
        r.resp.ready.poke(true.B)
      }
      dut.clock.step()
      p.resp.valid.poke(false.B)
    }
    r.req.ready.expect(true.B)
  }

  // The original configuration keeps direct ready/valid paths.
  val wide = config.copy(memDomain = m.copy(bankNum = 24, bankWidth = 128, bankEntries = 64, bankMaskLen = 16))
  simulate(new Harness(wide)) { dut =>
    dut.read.io.req.valid.poke(true.B)
    dut.read.io.req.bits.addr.poke(63.U)
    dut.rd.io.req.ready.poke(true.B)
    dut.rd.io.req.valid.expect(true.B)
    dut.rd.io.req.bits.addr.expect(63.U)
    dut.read.io.req.ready.expect(true.B)
    val word = (BigInt(1) << 127) + 1
    dut.write.io.req.valid.poke(true.B)
    dut.write.io.req.bits.data.poke(word.U)
    dut.wr.io.req.ready.poke(false.B)
    dut.write.io.req.ready.expect(false.B)
    dut.wr.io.req.bits.data.expect(word.U)
  }
}
