`timescale 1ns / 1ps

module tb_top;
  import uvm_pkg::*;
  import cube_pkg::*;

  bb_blink_if #(`BB_IN_BW, `BB_OUT_BW) intf ();

  `define CUBE_READ(i) \
    .blink_bankRead_``i``_bank_id(intf.bank_read_bank_id[i]), \
    .blink_bankRead_``i``_rob_id(intf.bank_read_rob_id[i]), \
    .blink_bankRead_``i``_group_id(intf.bank_read_group_id[i]), \
    .blink_bankRead_``i``_io_req_ready(intf.bank_read_req_ready[i]), \
    .blink_bankRead_``i``_io_req_valid(intf.bank_read_req_valid[i]), \
    .blink_bankRead_``i``_io_req_bits_addr(intf.bank_read_req_addr[i]), \
    .blink_bankRead_``i``_io_resp_ready(intf.bank_read_resp_ready[i]), \
    .blink_bankRead_``i``_io_resp_valid(intf.bank_read_resp_valid[i]), \
    .blink_bankRead_``i``_io_resp_bits_data(intf.bank_read_resp_data[i])
  `define CUBE_MASK(i) .blink_bankWrite_0_io_req_bits_mask_``i(intf.bank_write_req_mask[0][i])
  CubeBall dut (
      .clock(intf.clock),
      .reset(intf.reset),
      .blink_status_running(intf.status_running),
      .blink_cmdReq_ready(intf.cmd_req_ready),
      .blink_cmdReq_valid(intf.cmd_req_valid),
      .blink_cmdReq_bits_rob_id(intf.cmd_req_bits_rob_id),
      .blink_cmdReq_bits_funct(intf.cmd_req_bits_funct),
      .blink_cmdReq_bits_rs2(intf.cmd_req_bits_rs2),
      .blink_cmdReq_bits_iter(intf.cmd_req_bits_iter),
      .blink_cmdReq_bits_op1_bank(intf.cmd_req_bits_op1_bank),
      .blink_cmdReq_bits_op2_bank(intf.cmd_req_bits_op2_bank),
      .blink_cmdReq_bits_wr_bank(intf.cmd_req_bits_wr_bank),
      .blink_cmdReq_bits_op1_group('0),
      .blink_cmdReq_bits_op2_group('0),
      .blink_cmdReq_bits_wr_group('0),
      .blink_cmdReq_bits_op1_col('0),
      .blink_cmdReq_bits_op2_col('0),
      .blink_cmdReq_bits_wr_col('0),
      .blink_cmdReq_bits_wr_read_bank('0),
      .blink_cmdReq_bits_wr_arch_bank('0),
      .blink_cmdResp_ready(intf.cmd_resp_ready),
      .blink_cmdResp_valid(intf.cmd_resp_valid),
      .blink_cmdResp_bits_rob_id(intf.cmd_resp_bits_rob_id),
      `CUBE_READ(0),
      `CUBE_READ(1),
      `CUBE_READ(2),
      `CUBE_READ(3),
      `CUBE_READ(4),
      `CUBE_READ(5),
      `CUBE_READ(6),
      `CUBE_READ(7),
      `CUBE_READ(8),
      `CUBE_READ(9),
      `CUBE_READ(10),
      `CUBE_READ(11),
      `CUBE_READ(12),
      `CUBE_READ(13),
      `CUBE_READ(14),
      `CUBE_READ(15),
      `CUBE_READ(16),
      `CUBE_READ(17),
      .blink_bankWrite_0_bank_id(intf.bank_write_bank_id[0]),
      .blink_bankWrite_0_rob_id(intf.bank_write_rob_id[0]),
      .blink_bankWrite_0_group_id(intf.bank_write_group_id[0]),
      .blink_bankWrite_0_io_req_ready(intf.bank_write_req_ready[0]),
      .blink_bankWrite_0_io_req_valid(intf.bank_write_req_valid[0]),
      .blink_bankWrite_0_io_req_bits_addr(intf.bank_write_req_addr[0]),
      `CUBE_MASK(4),
      `CUBE_MASK(5),
      `CUBE_MASK(6),
      `CUBE_MASK(7),
      `CUBE_MASK(8),
      `CUBE_MASK(9),
      `CUBE_MASK(10),
      `CUBE_MASK(11),
      `CUBE_MASK(12),
      `CUBE_MASK(13),
      `CUBE_MASK(14),
      `CUBE_MASK(15),
      .blink_bankWrite_0_io_req_bits_data(intf.bank_write_req_data[0]),
      .blink_bankWrite_0_io_resp_ready(intf.bank_write_resp_ready[0]),
      .blink_bankWrite_0_io_resp_valid(intf.bank_write_resp_valid[0]),
      .blink_bankWrite_0_io_resp_bits_ok(intf.bank_write_resp_ok[0])
  );
  `undef CUBE_READ
  `undef CUBE_MASK

  // Firtool folds these four always-enabled byte lanes out of the ports.
  assign intf.bank_write_req_mask[0][3:0] = 4'hf;

  initial begin
    intf.clock = 0;
    forever #5 intf.clock = !intf.clock;
  end

  initial begin
    uvm_config_db#(cube_vif)::set(null, "*", "vif", intf);
    run_test("cube_ball_test");
  end
endmodule
