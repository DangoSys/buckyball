class aer_ball_test extends uvm_test;
  `uvm_component_utils(aer_ball_test)

  typedef virtual bb_blink_if #(`BB_IN_BW, `BB_OUT_BW) vif_t;
  vif_t   vif;
  aer_env env;

  function new(string name, uvm_component parent);
    super.new(name, parent);
  endfunction

  function void build_phase(uvm_phase phase);
    super.build_phase(phase);
    if (!uvm_config_db#(vif_t)::get(this, "", "vif", vif))
      `uvm_fatal("NOVIF", "bb_blink_if not found")
    env = aer_env::type_id::create("env", this);
  endfunction

  task run_cmd(bit [6:0] f7, longint unsigned rs2_val);
    aer_cmd_seq seq = aer_cmd_seq::type_id::create("seq");
    seq.funct = f7;
    seq.rs2   = rs2_val;
    seq.start(env.blink_env.cmd_agent.seqr);
    @(posedge vif.clock iff (vif.cmd_resp_valid && vif.cmd_resp_ready));
    @(posedge vif.clock);
  endtask

  task run_phase(uvm_phase phase);
    bit [127:0] cfg_word;
    bit [127:0] w_word;
    bit [127:0] beat0, beat2;
    phase.raise_objection(this);

    vif.reset = 1'b1;
    repeat (5) @(posedge vif.clock);
    vif.reset = 1'b0;
    repeat (2) @(posedge vif.clock);

    env.blink_env.mem_model.clear_mem();
    // Load 10 neuron configs (threshold=150, leak=5) into bank 0 rows 0..2.
    cfg_word = {4{32'h0509_6000}};
    for (int i = 0; i < 3; i++) env.blink_env.mem_model.load_word_g(0, 0, i, cfg_word);
    // Load 64 rows of +1 INT4 weights into bank 1 rows 0..63.
    w_word = {4{32'h1111_1111}};
    for (int r = 0; r < 64; r++) env.blink_env.mem_model.load_word_g(1, 0, r, w_word);
    // Load 60 AER events (8 x 16-bit per beat) into bank 0 rows 16..23.
    for (int b = 0; b < 8; b++) begin
      env.blink_env.mem_model.load_word_g(0, 0, 16 + b, {
                                          16'd7, 16'd6, 16'd5, 16'd4, 16'd3, 16'd2, 16'd1, 16'd0});
    end
    env.blink_env.mem_model.arm();

    run_cmd(`AER_RESET_FUNCT7, 64'd0);
    run_cmd(`AER_CFG_FUNCT7, 64'd10 | (64'd10 << 18));
    // Three 60-event buckets: 60 + 60 + 60 = 180 >= 150 -> fires once on bucket 2.
    run_cmd(`AER_RUN_FUNCT7, 64'd60 | (64'd16 << 16) | (64'd1 << 49));
    run_cmd(`AER_RUN_FUNCT7, 64'd60 | (64'd16 << 16) | (64'd1 << 49));
    run_cmd(`AER_RUN_FUNCT7, 64'd60 | (64'd16 << 16) | (64'd100 << 50));

    beat0 = env.blink_env.mem_model.read_word_g(2, 0, 100);
    beat2 = env.blink_env.mem_model.read_word_g(2, 0, 102);
    env.sb.check_counts(beat0, beat2, 1, 10);

    phase.drop_objection(this);
  endtask
endclass
