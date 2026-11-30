class spikeio_perf_seq extends uvm_sequence #(bb_blink_cmd_item);
  `uvm_object_utils(spikeio_perf_seq)

  bit [6:0] funct;
  longint unsigned rs2;

  function new(string name = "spikeio_perf_seq");
    super.new(name);
  endfunction

  task body();
    bb_blink_cmd_item item = bb_blink_cmd_item::type_id::create("item");
    start_item(item);
    item.rob_id       = 0;
    item.funct        = funct;
    item.rs2          = rs2;
    item.iter         = 1;
    item.op1_bank     = 1;
    item.op2_bank     = 0;
    item.wr_bank      = 2;
    item.op1_group    = 0;
    item.op2_group    = 0;
    item.wr_group     = 0;
    item.op1_col      = 1;
    item.op2_col      = 0;
    item.wr_col       = 1;
    item.wr_read_bank = 0;
    item.wr_arch_bank = 2;
    finish_item(item);
  endtask
endclass

class spikeio_latency_test extends uvm_test;
  `uvm_component_utils(spikeio_latency_test)

  typedef virtual bb_blink_if #(`BB_IN_BW, `BB_OUT_BW) vif_t;
  vif_t vif;
  bb_blink_env #(`BB_IN_BW, `BB_OUT_BW) env;

  function new(string name, uvm_component parent);
    super.new(name, parent);
  endfunction

  function void build_phase(uvm_phase phase);
    super.build_phase(phase);
    if (!uvm_config_db#(vif_t)::get(this, "", "vif", vif))
      `uvm_fatal("NOVIF", "bb_blink_if not found")
    bb_blink_cycles#(`BB_IN_BW, `BB_OUT_BW)::type_id::set_type_override(spikeio_cycles::get_type());
    env = bb_blink_env#(`BB_IN_BW, `BB_OUT_BW)::type_id::create("env", this);
  endfunction

  task run_phase(uvm_phase phase);
    phase.raise_objection(this);
    measure("SPIKE_ENCODE", `SPIKE_ENCODE_FUNCT7, 5);
    measure("SPIKE_COUNT", `SPIKE_COUNT_FUNCT7, 0);
    measure("SPIKE_ARGMAX", `SPIKE_ARGMAX_FUNCT7, 0);
    phase.drop_objection(this);
  endtask

  task measure(string label, int unsigned f7, longint unsigned rs2_val);
    spikeio_perf_seq seq;
    vif.reset = 1'b1;
    repeat (5) @(posedge vif.clock);
    vif.reset = 1'b0;
    repeat (2) @(posedge vif.clock);
    env.mem_model.clear_mem();
    for (int unsigned row = 0; row < 8; row++) env.mem_model.load_word_g(1, 0, row, '0);
    env.mem_model.arm();
    seq       = spikeio_perf_seq::type_id::create("seq");
    seq.funct = f7[6:0];
    seq.rs2   = rs2_val;
    seq.start(env.cmd_agent.seqr);
    @(posedge vif.clock iff (vif.cmd_resp_valid && vif.cmd_resp_ready));
    @(posedge vif.clock);
    `uvm_info("BBPERF",
              $sformatf("BBPERF %s 1 %0d", label, vif.perf_completed - vif.perf_accepted), UVM_LOW)
  endtask
endclass
