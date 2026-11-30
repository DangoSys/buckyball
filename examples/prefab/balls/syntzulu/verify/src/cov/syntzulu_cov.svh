class syntzulu_cov extends uvm_component;
  `uvm_component_utils(syntzulu_cov)

  uvm_analysis_imp_cmd #(bb_blink_cmd_item, syntzulu_cov) cmd_imp;
  bit seen_weight, seen_run, seen_read, seen_run_bank;

  function new(string name, uvm_component parent);
    super.new(name, parent);
    cmd_imp = new("cmd_imp", this);
  endfunction

  function void write_cmd(bb_blink_cmd_item item);
    if (item.funct == `SYNTZULU_WEIGHT_FUNCT7) seen_weight = 1'b1;
    else if (item.funct == `SYNTZULU_RUN_FUNCT7) seen_run = 1'b1;
    else if (item.funct == `SYNTZULU_READ_FUNCT7) seen_read = 1'b1;
    else if (item.funct == `SYNTZULU_RUN_BANK_FUNCT7) seen_run_bank = 1'b1;
  endfunction

  function void check_phase(uvm_phase phase);
    super.check_phase(phase);
    if (!(seen_weight && seen_run && seen_read && seen_run_bank))
      `uvm_fatal("COV", "syntzulu_cov: all four ops must be covered")
  endfunction
endclass
