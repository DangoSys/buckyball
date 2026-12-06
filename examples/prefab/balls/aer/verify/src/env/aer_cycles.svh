class aer_cycles extends bb_blink_cycles #(`BB_IN_BW, `BB_OUT_BW);
  `uvm_component_utils(aer_cycles)

  function new(string name, uvm_component parent);
    super.new(name, parent);
  endfunction

  function longint unsigned expected(bb_blink_cmd_item cmd);
    int unsigned op = (cmd.funct == `AER_RESET_FUNCT7) ? 0 :
                      ((cmd.funct == `AER_CFG_FUNCT7) ? 1 : 2);
    return aer_bemu_cycles(op, cmd.rs2, 0);
  endfunction
endclass
