typedef struct {
  int unsigned op;
  int unsigned rs2_lo;
  int unsigned op1_bank;
  int unsigned wr_bank;
  int unsigned rob_id;
  int unsigned num_src_words;
  int unsigned num_dst_words;
} spikeio_cmd_dpi_t;

import "DPI-C" function longint unsigned spikeio_bemu_cycles(input int unsigned op);
import "DPI-C" function int spikeio_case_load(
  input int unsigned seed,
  input int unsigned index
);
import "DPI-C" function void spikeio_case_cmd(output spikeio_cmd_dpi_t cmd);
import "DPI-C" function longint unsigned spikeio_case_src_word_lo(input int unsigned word_index);
import "DPI-C" function longint unsigned spikeio_case_src_word_hi(input int unsigned word_index);
import "DPI-C" function longint unsigned spikeio_case_dst_word_lo(input int unsigned word_index);
import "DPI-C" function longint unsigned spikeio_case_dst_word_hi(input int unsigned word_index);

`ifndef SPIKE_ENCODE_FUNCT7
`define SPIKE_ENCODE_FUNCT7 54
`endif
`ifndef SPIKE_ARGMAX_FUNCT7
`define SPIKE_ARGMAX_FUNCT7 55
`endif
`ifndef SPIKE_COUNT_FUNCT7
`define SPIKE_COUNT_FUNCT7 56
`endif

localparam int SPIKEIO_MAX_WORDS = 8;
localparam int SPIKEIO_TIMEOUT_CYCLES = 2000;
localparam int SPIKEIO_SEED = 32'h51A3_1001;
