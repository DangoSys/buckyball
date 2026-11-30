class spikeio_throughput_test extends spikeio_latency_test;
  `uvm_component_utils(spikeio_throughput_test)

  function new(string name, uvm_component parent);
    super.new(name, parent);
  endfunction
endclass
