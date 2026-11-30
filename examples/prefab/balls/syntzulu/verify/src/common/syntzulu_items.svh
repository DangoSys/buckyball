class syntzulu_cmd_item extends bb_blink_cmd_item;
  `uvm_object_utils(syntzulu_cmd_item)

  int unsigned op;
  int unsigned expected_writes;
  bit [127:0] expected_dst;

  function new(string name = "syntzulu_cmd_item");
    super.new(name);
  endfunction

  function void load_rust_case(int unsigned seed, int unsigned index);
    syntzulu_cmd_dpi_t cmd;
    int rc;
    rc = syntzulu_case_load(seed, index);
    if (rc != 0) `uvm_fatal("CASE", $sformatf("syntzulu_case_load failed: %0d", rc))
    syntzulu_case_cmd(cmd);
    op = cmd.op;
    rob_id = cmd.rob_id[BB_BLINK_ROB_ID_W-1:0];
    funct           = (op == 0) ? `SYNTZULU_WEIGHT_FUNCT7 :
                      ((op == 1) ? `SYNTZULU_RUN_FUNCT7 :
                      ((op == 2) ? `SYNTZULU_READ_FUNCT7 : `SYNTZULU_RUN_BANK_FUNCT7));
    rs2 = {cmd.rs2_hi, cmd.rs2_lo};
    iter = 1;
    op1_bank = cmd.op1_bank;
    op2_bank = '0;
    wr_bank = cmd.wr_bank;
    op1_group = '0;
    op2_group = '0;
    wr_group = '0;
    op1_col = 1;
    op2_col = '0;
    wr_col = 1;
    wr_read_bank = '0;
    wr_arch_bank = cmd.wr_bank;
    expected_writes = cmd.expected_writes;
    expected_dst = {96'd0, cmd.expected_dst_lo};
  endfunction
endclass
