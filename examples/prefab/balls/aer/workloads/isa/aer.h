#ifndef BUCKYBALL_AER_H
#define BUCKYBALL_AER_H

#include <bbhw/isa/isa.h>
#include <stdint.h>

static inline void aer_reset(unsigned wr_bank) {
  BUCKYBALL_INSTRUCTION_R_R(BB_BANK2(wr_bank) | BB_ITER(1) | BB_UPDATE_WR, 0,
                            FUNCT7(aer, AER_RESET));
}

static inline void aer_load_cfg(unsigned cfg_bank, unsigned wr_bank,
                                unsigned num_neurons, unsigned num_hidden,
                                unsigned count, unsigned base_row) {
  uint64_t rs2 = ((uint64_t)(num_neurons & 0x3fu)) |
                 ((uint64_t)(num_hidden & 0x3fu) << 9) |
                 ((uint64_t)(count & 0x3fu) << 18) |
                 ((uint64_t)(base_row & 0x7fffu) << 48);
  BUCKYBALL_INSTRUCTION_R_R(BB_BANK0(cfg_bank) | BB_BANK2(wr_bank) |
                                BB_ITER(1) | BB_UPDATE_WR,
                            rs2, FUNCT7(aer, AER_CFG));
}

static inline void aer_run_bucket(unsigned aer_bank, unsigned weight_bank,
                                  unsigned out_bank, unsigned num_events,
                                  unsigned aer_base_row, unsigned w_base_row,
                                  unsigned out_base_row, unsigned emit_aer,
                                  unsigned defer_fire) {
  uint64_t rs2 = ((uint64_t)(num_events & 0xffffu)) |
                 ((uint64_t)(aer_base_row & 0xffffu) << 16) |
                 ((uint64_t)(w_base_row & 0xffffu) << 32) |
                 ((uint64_t)(emit_aer & 1u) << 48) |
                 ((uint64_t)(defer_fire & 1u) << 49) |
                 ((uint64_t)(out_base_row & 0xfffu) << 50);
  BUCKYBALL_INSTRUCTION_R_R(BB_BANK0(aer_bank) | BB_BANK1(weight_bank) |
                                BB_BANK2(out_bank) | BB_ITER(1) | BB_UPDATE_WR,
                            rs2, FUNCT7(aer, AER_RUN));
}

#endif
