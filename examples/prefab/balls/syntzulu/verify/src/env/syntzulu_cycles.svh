class syntzulu_cycles extends bb_blink_cycles #(`BB_IN_BW, `BB_OUT_BW);
  `uvm_component_utils(syntzulu_cycles)

  function new(string name, uvm_component parent);
    super.new(name, parent);
  endfunction

  function longint unsigned expected(bb_blink_cmd_item cmd);
    int unsigned op = (cmd.funct == `SYNTZULU_WEIGHT_FUNCT7) ? 0 :
                      ((cmd.funct == `SYNTZULU_RUN_FUNCT7) ? 1 :
                      ((cmd.funct == `SYNTZULU_READ_FUNCT7) ? 2 : 3));
    return syntzulu_bemu_cycles(op, cmd.rs2);
  endfunction
endclass
