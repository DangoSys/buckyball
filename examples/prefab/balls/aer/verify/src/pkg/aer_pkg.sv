package aer_pkg;
  import uvm_pkg::*;
  `include "uvm_macros.svh"
  import verification_pkg::*;
  import bb_uvm_pkg::*;

  import "DPI-C" function longint unsigned aer_bemu_cycles(
    input int unsigned op,
    input longint unsigned rs2,
    input longint unsigned fired_spikes
  );

  `include "aer_defs.svh"
  `include "aer_items.svh"
  `include "aer_cov.svh"
  `include "aer_cycles.svh"
  `include "aer_scoreboard.svh"
  `include "aer_env.svh"
  `include "aer_sequences.svh"
  `include "aer_test.svh"
  `include "aer_latency_test.svh"
  `include "aer_throughput_test.svh"
endpackage
