class aer_latency_test extends uvm_test;
  `uvm_component_utils(aer_latency_test)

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
    bb_blink_cycles#(`BB_IN_BW, `BB_OUT_BW)::type_id::set_type_override(aer_cycles::get_type());
    env = bb_blink_env#(`BB_IN_BW, `BB_OUT_BW)::type_id::create("env", this);
  endfunction

  task run_phase(uvm_phase phase);
    phase.raise_objection(this);
    measure("AER_RESET", `AER_RESET_FUNCT7, 64'd0);
    measure("AER_CFG", `AER_CFG_FUNCT7, 64'd10 | (64'd10 << 18));
    measure("AER_RUN_DEFER", `AER_RUN_FUNCT7, 64'd16 | (64'd16 << 16) | (64'd1 << 49));
    measure("AER_RUN_FINAL", `AER_RUN_FUNCT7, 64'd8 | (64'd16 << 16));
    phase.drop_objection(this);
  endtask

  task measure(string label, int unsigned f7, longint unsigned rs2_val);
    aer_cmd_seq seq;
    vif.reset = 1'b1;
    repeat (5) @(posedge vif.clock);
    vif.reset = 1'b0;
    repeat (2) @(posedge vif.clock);
    env.mem_model.clear_mem();
    for (int i = 0; i < 4; i++) env.mem_model.load_word_g(0, 0, i, {4{32'h0006_4000}});
    for (int b = 0; b < 4; b++) env.mem_model.load_word_g(0, 0, 16 + b, 128'd0);
    env.mem_model.load_word_g(1, 0, 0, {4{32'h1111_1111}});
    env.mem_model.arm();
    seq       = aer_cmd_seq::type_id::create("seq");
    seq.funct = f7[6:0];
    seq.rs2   = rs2_val;
    seq.start(env.cmd_agent.seqr);
    @(posedge vif.clock iff (vif.cmd_resp_valid && vif.cmd_resp_ready));
    @(posedge vif.clock);
    `uvm_info("BBPERF",
              $sformatf("BBPERF %s 1 %0d", label, vif.perf_completed - vif.perf_accepted), UVM_LOW)
  endtask
endclass
