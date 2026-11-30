class spikeio_basic_seq extends uvm_sequence #(bb_blink_cmd_item);
  `uvm_object_utils(spikeio_basic_seq)

  int unsigned case_index;
  int unsigned seed;

  function new(string name = "spikeio_basic_seq");
    super.new(name);
    seed = SPIKEIO_SEED;
  endfunction

  task body();
    spikeio_cmd_item item;
    item = spikeio_cmd_item::type_id::create("item");
    start_item(item);
    item.load_rust_case(seed, case_index);
    finish_item(item);
  endtask
endclass
