package framework.frontend.scoreboard

import chisel3._
import chisel3.simulator.EphemeralSimulator._

/** Exercise in-order commit with two writers to the same bank and ROB slot reuse. */
object BankAliasTableTest extends App {
  simulate(new BankAliasTable(bankIdLen = 10, vbankUpper = 23, robEntries = 8)) { dut =>
    val io = dut.io
    val raw = io.alloc.raw
    io.alloc.valid.poke(false.B)
    io.free.valid.poke(false.B)
    raw.rd_bank_0_valid.poke(true.B)
    raw.rd_bank_0_id.poke(5.U)
    raw.rd_bank_1_valid.poke(false.B)
    raw.rd_bank_1_id.poke(0.U)
    raw.wr_bank_valid.poke(true.B)
    dut.reset.poke(true.B)
    dut.clock.step()
    dut.reset.poke(false.B)

    def write(slot: Int, bank: Int): Unit = {
      io.alloc.rob_id.poke(slot.U)
      raw.wr_bank_id.poke(bank.U)
      io.alloc.valid.poke(true.B)
      dut.clock.step()
      io.alloc.valid.poke(false.B)
    }

    def retire(slots: Int*): Unit = {
      for (i <- 0 until 8) io.free.mask(i).poke(slots.contains(i).B)
      io.free.valid.poke(true.B)
      dut.clock.step()
      io.free.valid.poke(false.B)
    }

    val reader = io.alloc_renamed.rd_bank_0_id
    write(0, 5)
    reader.expect(24.U)
    write(1, 5)
    reader.expect(25.U)
    retire(0, 1)
    reader.expect(5.U)
    write(0, 3)
    reader.expect(5.U)
    retire(0)

    write(7, 5)
    write(0, 5)
    retire(7)
    reader.expect(24.U)
    retire(0)
    reader.expect(5.U)
  }
}
