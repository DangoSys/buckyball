class spikeio_scoreboard extends uvm_scoreboard;
  `uvm_component_utils(spikeio_scoreboard)

  uvm_analysis_imp_stim #(bb_blink_cmd_item, spikeio_scoreboard) stim_imp;
  uvm_analysis_imp_cmd #(bb_blink_cmd_item, spikeio_scoreboard) cmd_imp;
  uvm_analysis_imp_read #(bb_blink_read_item, spikeio_scoreboard) read_imp;
  uvm_analysis_imp_write #(bb_blink_write_item, spikeio_scoreboard) write_imp;
  uvm_analysis_imp_resp #(bb_blink_resp_item, spikeio_scoreboard) resp_imp;

  bb_blink_mem_model #(1, 1) mem_model;
  spikeio_cmd_item cur;
  int unsigned write_count;
  int unsigned resp_count;

  function new(string name, uvm_component parent);
    super.new(name, parent);
    stim_imp  = new("stim_imp", this);
    cmd_imp   = new("cmd_imp", this);
    read_imp  = new("read_imp", this);
    write_imp = new("write_imp", this);
    resp_imp  = new("resp_imp", this);
  endfunction

  function void reset_counters();
    write_count = 0;
    resp_count  = 0;
  endfunction

  function bit done();
    return (write_count == 1) && (resp_count == 1);
  endfunction

  function void write_stim(bb_blink_cmd_item item);
    spikeio_cmd_item s;
    if (!$cast(s, item)) `uvm_fatal("SCB", "expected spikeio_cmd_item")
    cur = s;
    mem_model.clear_mem();
    for (int i = 0; i < s.num_src_words; i++)
    mem_model.load_word_g(int'(s.op1_bank), 0, i, s.src_words[i]);
    mem_model.arm();
  endfunction

  function void write_cmd(bb_blink_cmd_item item);
    verification_pkg::evidence::checks++;
  endfunction

  function void write_read(bb_blink_read_item item);
  endfunction

  function void write_write(bb_blink_write_item item);
    verification_pkg::evidence::checks++;
    if (item.data !== cur.expected_dst)
      `uvm_fatal("SCB", $sformatf("dst mismatch got=%032x exp=%032x", item.data, cur.expected_dst))
    write_count++;
  endfunction

  function void write_resp(bb_blink_resp_item item);
    verification_pkg::evidence::checks++;
    if (item.rob_id !== cur.rob_id)
      `uvm_fatal("SCB", $sformatf("rob mismatch got=%0d exp=%0d", item.rob_id, cur.rob_id))
    resp_count++;
  endfunction

  function void check_phase(uvm_phase phase);
    verification_pkg::evidence::checks++;
    super.check_phase(phase);
    if (!done()) `uvm_fatal("SCB", "SpikeIoBall scoreboard incomplete")
  endfunction
endclass
