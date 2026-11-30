class syntzulu_basic_seq extends uvm_sequence #(bb_blink_cmd_item);
  `uvm_object_utils(syntzulu_basic_seq)

  int unsigned case_index;
  int unsigned seed;

  function new(string name = "syntzulu_basic_seq");
    super.new(name);
    seed = SYNTZULU_SEED;
  endfunction

  task body();
    syntzulu_cmd_item item;
    item = syntzulu_cmd_item::type_id::create("item");
    start_item(item);
    item.load_rust_case(seed, case_index);
    finish_item(item);
  endtask
endclass
