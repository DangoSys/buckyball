typedef struct {
  int unsigned op;
  int unsigned rs2_lo;
  int unsigned rs2_hi;
  int unsigned op1_bank;
  int unsigned wr_bank;
  int unsigned rob_id;
  int unsigned expected_writes;
  int unsigned expected_dst_lo;
} syntzulu_cmd_dpi_t;

import "DPI-C" function longint unsigned syntzulu_bemu_cycles(
  input int unsigned op,
  input longint unsigned rs2
);
import "DPI-C" function int syntzulu_case_load(
  input int unsigned seed,
  input int unsigned index
);
import "DPI-C" function void syntzulu_case_cmd(output syntzulu_cmd_dpi_t cmd);

`ifndef SYNTZULU_WEIGHT_FUNCT7
`define SYNTZULU_WEIGHT_FUNCT7 40
`endif
`ifndef SYNTZULU_RUN_FUNCT7
`define SYNTZULU_RUN_FUNCT7 41
`endif
`ifndef SYNTZULU_READ_FUNCT7
`define SYNTZULU_READ_FUNCT7 42
`endif
`ifndef SYNTZULU_RUN_BANK_FUNCT7
`define SYNTZULU_RUN_BANK_FUNCT7 53
`endif

localparam int SYNTZULU_TIMEOUT_CYCLES = 8000;
localparam int SYNTZULU_SEED = 32'h5927_0001;
