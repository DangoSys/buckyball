class aer_cmd_seq extends uvm_sequence #(bb_blink_cmd_item);
  `uvm_object_utils(aer_cmd_seq)

  bit [6:0] funct;
  longint unsigned rs2;

  function new(string name = "aer_cmd_seq");
    super.new(name);
  endfunction

  task body();
    bb_blink_cmd_item item = bb_blink_cmd_item::type_id::create("item");
    start_item(item);
    item.rob_id       = 0;
    item.funct        = funct;
    item.rs2          = rs2;
    item.iter         = 1;
    item.op1_bank     = 0;
    item.op2_bank     = 1;
    item.wr_bank      = 2;
    item.op1_group    = 0;
    item.op2_group    = 0;
    item.wr_group     = 0;
    item.op1_col      = 1;
    item.op2_col      = 1;
    item.wr_col       = 1;
    item.wr_read_bank = 0;
    item.wr_arch_bank = 2;
    finish_item(item);
  endtask
endclass
