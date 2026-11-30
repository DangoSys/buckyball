class spikeio_cycles extends bb_blink_cycles #(`BB_IN_BW, `BB_OUT_BW);
  `uvm_component_utils(spikeio_cycles)

  function new(string name, uvm_component parent);
    super.new(name, parent);
  endfunction

  function longint unsigned expected(bb_blink_cmd_item cmd);
    int unsigned op = (cmd.funct == `SPIKE_ENCODE_FUNCT7) ? 0 :
                      ((cmd.funct == `SPIKE_ARGMAX_FUNCT7) ? 1 : 2);
    return spikeio_bemu_cycles(op);
  endfunction
endclass
