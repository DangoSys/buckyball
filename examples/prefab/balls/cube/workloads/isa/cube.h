#ifndef BB_CUBE_H
#define BB_CUBE_H

#include <bb_isa.h>

enum bb_cube_format { BB_CUBE_MXINT8 = 0, BB_CUBE_MXFP4 = 1 };

static inline void bb_cube_clear_pe(void) {
  BUCKYBALL_INSTRUCTION_R_R(0, 0, FUNCT7(cube, CLEAR_PE));
}

static inline void bb_cube_load_pe(uint32_t source, uint32_t group,
                                   uint32_t row) {
  BUCKYBALL_INSTRUCTION_R_R(BB_BANK0(source),
                            (uint64_t)row | (uint64_t)group << 16,
                            FUNCT7(cube, LOAD_PE));
}

// Row addresses count 128-bit storage rows; blocks count 32 elements.
static inline void bb_cube_mxmm(uint32_t a, uint32_t b, uint32_t d,
                                uint32_t format, uint32_t blocks,
                                uint32_t d_group, uint32_t d_row,
                                uint32_t append_q) {
  BUCKYBALL_INSTRUCTION_R_R(
      BB_BANK0(a) | BB_BANK1(b) | BB_BANK2(d) | BB_ITER(blocks) | BB_UPDATE_WR,
      (uint64_t)d_row | (uint64_t)d_group << 16 | (uint64_t)format << 24 |
          (uint64_t)append_q << 25,
      FUNCT7(cube, MXMM));
}

static inline void bb_cube_quantize(uint32_t format, uint32_t destination,
                                    uint32_t element_group,
                                    uint32_t element_row, uint32_t scale_group,
                                    uint32_t scale_row) {
  BUCKYBALL_INSTRUCTION_R_R(BB_BANK2(destination) | BB_UPDATE_WR,
                            (uint64_t)element_row | (uint64_t)scale_row << 16 |
                                (uint64_t)element_group << 32 |
                                (uint64_t)scale_group << 40 |
                                (uint64_t)format << 48,
                            FUNCT7(cube, QUANTIZE));
}

#endif
