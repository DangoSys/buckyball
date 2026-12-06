class aer_cov extends uvm_subscriber #(bb_blink_cmd_item);
  `uvm_component_utils(aer_cov)

  covergroup cg_cmd with function sample (bit [6:0] funct, bit defer_fire, bit emit_aer);
    cp_funct: coverpoint funct {
      bins reset_op = {`AER_RESET_FUNCT7};
      bins cfg_op = {`AER_CFG_FUNCT7};
      bins run_op = {`AER_RUN_FUNCT7};
    }
    cp_defer: coverpoint defer_fire;
    cp_emit: coverpoint emit_aer;
  endgroup

  function new(string name, uvm_component parent);
    super.new(name, parent);
    cg_cmd = new();
  endfunction

  function void write(bb_blink_cmd_item t);
    cg_cmd.sample(t.funct, t.rs2[49], t.rs2[48]);
  endfunction
endclass
