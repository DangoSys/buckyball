class aer_case_item extends uvm_object;
  `uvm_object_utils(aer_case_item)

  int unsigned num_neurons;
  int unsigned threshold;
  int unsigned leak;
  int unsigned bucket_events;

  function new(string name = "aer_case_item");
    super.new(name);
    num_neurons   = 10;
    threshold     = 150;
    leak          = 5;
    bucket_events = 60;
  endfunction
endclass
