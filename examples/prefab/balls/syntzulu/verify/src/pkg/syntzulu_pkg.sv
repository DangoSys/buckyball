package syntzulu_pkg;
  import uvm_pkg::*;
  import bb_uvm_pkg::*;
  `include "uvm_macros.svh"

  `include "common/syntzulu_defs.svh"
  `include "common/syntzulu_items.svh"
  `include "seq/syntzulu_sequences.svh"
  `include "cov/syntzulu_cov.svh"
  `include "env/syntzulu_scoreboard.svh"
  `include "env/syntzulu_cycles.svh"
  `include "env/syntzulu_env.svh"
  `include "tests/syntzulu_test.svh"
  `include "tests/syntzulu_latency_test.svh"
  `include "tests/syntzulu_throughput_test.svh"
endpackage
