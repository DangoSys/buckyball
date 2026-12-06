class aer_throughput_test extends aer_latency_test;
  `uvm_component_utils(aer_throughput_test)

  function new(string name, uvm_component parent);
    super.new(name, parent);
  endfunction
endclass
