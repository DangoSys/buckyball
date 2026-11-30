class spikeio_cov extends uvm_component;
  `uvm_component_utils(spikeio_cov)

  uvm_analysis_imp_cmd #(bb_blink_cmd_item, spikeio_cov) cmd_imp;
  bit seen_encode, seen_argmax, seen_count;

  function new(string name, uvm_component parent);
    super.new(name, parent);
    cmd_imp = new("cmd_imp", this);
  endfunction

  function void write_cmd(bb_blink_cmd_item item);
    if (item.funct == `SPIKE_ENCODE_FUNCT7) seen_encode = 1'b1;
    else if (item.funct == `SPIKE_ARGMAX_FUNCT7) seen_argmax = 1'b1;
    else if (item.funct == `SPIKE_COUNT_FUNCT7) seen_count = 1'b1;
  endfunction

  function void check_phase(uvm_phase phase);
    super.check_phase(phase);
    if (!(seen_encode && seen_argmax && seen_count))
      `uvm_fatal("COV", "spikeio_cov: all three ops must be covered")
  endfunction
endclass
