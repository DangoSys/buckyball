package framework.balldomain.blink

import chisel3._
import chisel3.util._
import framework.top.GlobalConfig

/** Pebble instructions and DMA count 16-byte rows. Narrow Blink transfers
  * visit consecutive rows of the same bank, low half first. Keep only one
  * request outstanding per port so a stalled response cannot be reordered.
  */
object BlinkWidth {
  def clientConfig(b: GlobalConfig): GlobalConfig = {
    val m = b.memDomain
    if (m.bankWidth == 128) b
    else {
      require(m.bankWidth == 64 && m.bankMaskLen == 8 && isPow2(m.bankEntries) && m.bankEntries >= 4)
      require(!m.mmioEnable && !m.sharedEnable && m.dma_buswidth == 128,
        "64-bit Blink supports private banks with 128-bit DMA")
      b.copy(memDomain = m.copy(bankWidth = 128, bankMaskLen = 16, bankEntries = m.bankEntries / 2))
    }
  }

  // Capture the route on admission, including the virtual bank's group.
  private def route(src: HasBankId with HasRobId with HasBallId with HasAccGroupId,
                    dst: HasBankId with HasRobId with HasBallId with HasAccGroupId, take: Bool): Unit = {
    dst.bank_id  := RegEnable(src.bank_id, take)
    dst.group_id := RegEnable(src.group_id, take)
    dst.rob_id   := RegEnable(src.rob_id, take)
    dst.ball_id  := RegEnable(src.ball_id, take)
  }

  private def sequence[A <: Data, B <: Data, C <: Data, D <: Data](
    in: DecoupledIO[A], out: DecoupledIO[B], response: DecoupledIO[C], result: DecoupledIO[D]
  ): Bool = {
    val idle :: send :: waitResp :: Nil = Enum(3)
    val state = RegInit(idle)
    val high = RegInit(false.B)
    in.ready := state === idle
    out.valid := state === send
    response.ready := state === waitResp && (!high || result.ready)
    result.valid := state === waitResp && high && response.valid
    when(in.fire) { state := send }
    when(out.fire) { state := waitResp }
    when(response.fire) {
      state := Mux(high, idle, send)
      high := !high
    }
    high
  }

  def read(client: BankRead, bank: BankRead): Unit = {
    if (client.b.memDomain.bankWidth == bank.b.memDomain.bankWidth) bank <> client
    else {
      val c = client.io
      val p = bank.io
      val high = sequence(c.req, p.req, p.resp, c.resp)
      route(client, bank, c.req.fire)
      p.req.bits.addr := Cat(RegEnable(c.req.bits.addr, c.req.fire), high)
      val low = RegEnable(p.resp.bits.data, p.resp.fire && !high)
      c.resp.bits.data := Cat(p.resp.bits.data, low)
    }
  }

  def write(client: BankWrite, bank: BankWrite): Unit = {
    if (client.b.memDomain.bankWidth == bank.b.memDomain.bankWidth) bank <> client
    else {
      val c = client.io
      val p = bank.io
      val high = sequence(c.req, p.req, p.resp, c.resp)
      route(client, bank, c.req.fire)
      val req = RegEnable(c.req.bits, c.req.fire)
      p.req.bits.addr := Cat(req.addr, high)
      p.req.bits.data := Mux(high, req.data(127, 64), req.data(63, 0))
      val mask = req.mask.asUInt
      p.req.bits.mask := Mux(high, mask(15, 8), mask(7, 0)).asBools
      val lowOk = RegEnable(p.resp.bits.ok, p.resp.fire && !high)
      c.resp.bits.ok := lowOk && p.resp.bits.ok
    }
  }
}
