#ifndef BB_CUBE_H
#define BB_CUBE_H

#include <bb_isa.h>

enum bb_cube_format { BB_CUBE_MXINT8 = 0, BB_CUBE_MXFP4 = 1 };

static inline void bb_cube_check_bank(uint32_t bank) {
  if (bank > THREAD_FRONTEND_MAX_PRIVATE_VBANK || bank > 1023)
    __builtin_trap();
}

static inline void bb_cube_check_group(uint32_t group) {
  if (group >= THREAD_MEM_BANK_NUM || group > 255)
    __builtin_trap();
}

static inline void bb_cube_check_window(uint32_t row, uint32_t rows) {
  if (row > 65535 || row >= THREAD_MEM_BANK_ENTRIES || !rows ||
      rows > THREAD_MEM_BANK_ENTRIES - row)
    __builtin_trap();
}

static inline void bb_cube_clear_pe(void) {
  BUCKYBALL_INSTRUCTION_R_R(0, 0, FUNCT7(cube, CLEAR_PE));
}

static inline void bb_cube_load_pe(uint32_t source, uint32_t group,
                                   uint32_t row) {
  bb_cube_check_bank(source);
  bb_cube_check_group(group);
  bb_cube_check_window(row, 2);
  BUCKYBALL_INSTRUCTION_R_R(BB_BANK0(source),
                            (uint64_t)row | (uint64_t)group << 16,
                            FUNCT7(cube, LOAD_PE));
}

// Row addresses count 128-bit storage rows; blocks count 32 elements.
static inline void bb_cube_mxmm(uint32_t a, uint32_t b, uint32_t d,
                                uint32_t format, uint32_t blocks,
                                uint32_t d_group, uint32_t d_row,
                                uint32_t append_q) {
  bb_cube_check_bank(a);
  bb_cube_check_bank(b);
  bb_cube_check_bank(d);
  bb_cube_check_group(d_group);
  if (a == b || a == d || b == d || d > 511 || format > 1 || append_q > 1 ||
      !blocks || (format == BB_CUBE_MXFP4 && (blocks & 1)) ||
      (uint64_t)blocks > (uint64_t)THREAD_MEM_BANK_ENTRIES * 2)
    __builtin_trap();
  uint32_t rows = format == BB_CUBE_MXFP4 ? blocks / 2 : blocks;
  bb_cube_check_window(0, rows);
  bb_cube_check_window(d_row, 2);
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
  bb_cube_check_bank(destination);
  bb_cube_check_group(element_group);
  bb_cube_check_group(scale_group);
  if (format > 1 || destination > 511 || element_group == scale_group)
    __builtin_trap();
  bb_cube_check_window(element_row, format == BB_CUBE_MXINT8 ? 8 : 4);
  bb_cube_check_window(scale_row, 1);
  BUCKYBALL_INSTRUCTION_R_R(BB_BANK2(destination) | BB_UPDATE_WR,
                            (uint64_t)element_row | (uint64_t)scale_row << 16 |
                                (uint64_t)element_group << 32 |
                                (uint64_t)scale_group << 40 |
                                (uint64_t)format << 48,
                            FUNCT7(cube, QUANTIZE));
}

#endif
