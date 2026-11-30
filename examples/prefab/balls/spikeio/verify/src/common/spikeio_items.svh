class spikeio_cmd_item extends bb_blink_cmd_item;
  `uvm_object_utils(spikeio_cmd_item)

  int unsigned op;
  int unsigned num_src_words;
  bit [127:0] src_words[SPIKEIO_MAX_WORDS];
  bit [127:0] expected_dst;

  function new(string name = "spikeio_cmd_item");
    super.new(name);
  endfunction

  function void load_rust_case(int unsigned seed, int unsigned index);
    spikeio_cmd_dpi_t cmd;
    int rc;
    rc = spikeio_case_load(seed, index);
    if (rc != 0) `uvm_fatal("CASE", $sformatf("spikeio_case_load failed: %0d", rc))
    spikeio_case_cmd(cmd);
    op = cmd.op;
    rob_id = cmd.rob_id[BB_BLINK_ROB_ID_W-1:0];
    funct         = (op == 0) ? `SPIKE_ENCODE_FUNCT7 : ((op == 1) ? `SPIKE_ARGMAX_FUNCT7 : `SPIKE_COUNT_FUNCT7);
    rs2 = {32'd0, cmd.rs2_lo};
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
    num_src_words = cmd.num_src_words;
    for (int i = 0; i < num_src_words; i++) begin
      src_words[i] = {spikeio_case_src_word_hi(i), spikeio_case_src_word_lo(i)};
    end
    expected_dst = {spikeio_case_dst_word_hi(0), spikeio_case_dst_word_lo(0)};
  endfunction
endclass
