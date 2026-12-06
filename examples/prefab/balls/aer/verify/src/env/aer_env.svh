class aer_env extends uvm_env;
  `uvm_component_utils(aer_env)

  bb_blink_env #(`BB_IN_BW, `BB_OUT_BW) blink_env;
  aer_scoreboard sb;
  aer_cov cov;

  function new(string name, uvm_component parent);
    super.new(name, parent);
  endfunction

  function void build_phase(uvm_phase phase);
    super.build_phase(phase);
    blink_env = bb_blink_env#(`BB_IN_BW, `BB_OUT_BW)::type_id::create("blink_env", this);
    sb        = aer_scoreboard::type_id::create("sb", this);
    cov       = aer_cov::type_id::create("cov", this);
  endfunction

  function void connect_phase(uvm_phase phase);
    super.connect_phase(phase);
    blink_env.cmd_agent.mon.ap.connect(cov.analysis_export);
  endfunction
endclass
