#ifndef _BB_SMATMUL_H_
#define _BB_SMATMUL_H_

#include <bbhw/isa/bb_func7.h>
#include <bbhw/isa/isa.h>
#include <params.h>
#define BB_SMATMUL_CFG(rows, cols, first, last, output_base)                   \
  (FIELD((rows), 0, 11) | FIELD((cols), 12, 23) | FIELD((first), 24, 24) |     \
   FIELD((last), 25, 25) | FIELD((output_base), 26, 31))

#if BLINK_WIDTH == 64
// rs2[32] doubles the B/C row stride. rs2[33] selects the column
// offset and its independent reduction context. The array always sees N=8.
static inline void bb_smatmul_bias8(uint64_t bank, uint64_t base, uint64_t ctx) {
  BUCKYBALL_INSTRUCTION_R_R(BB_BANK0(bank) | BB_ITER(2),
                            FIELD(base, 0, 6) | FIELD(ctx, 33, 33),
                            BB_FUNC7(SMATMUL_BIAS));
}

static inline void bb_smatmul_bias(uint64_t bank, uint64_t base) {
  bb_smatmul_bias8(bank, base, 0);
  bb_smatmul_bias8(bank, base + 2, 1);
}

static inline void bb_smatmul_os(uint64_t a, uint64_t b, uint64_t c,
                                uint64_t rows, uint64_t cols, uint64_t k,
                                uint64_t first, uint64_t last, uint64_t base) {
  if (cols != 8 && cols != 16)
    __builtin_trap();
  const uint64_t banks = BB_BANK0(a) | BB_BANK1(b) | BB_BANK2(c) | BB_ITER(k);
  const uint64_t cfg = BB_SMATMUL_CFG(rows, 8, first, last, base);
  if (cols == 8) {
    BUCKYBALL_INSTRUCTION_R_R(banks, cfg, BB_FUNC7(SMATMUL_OS));
  } else {
    for (uint64_t panel = 0; panel < 2; ++panel) {
      uint64_t addr = (1ULL << 32) | (panel << 33);
      BUCKYBALL_INSTRUCTION_R_R(banks, cfg | addr, BB_FUNC7(SMATMUL_OS));
    }
  }
}
#else
#define bb_smatmul_bias(bias_bank, input_base)                                 \
  BUCKYBALL_INSTRUCTION_R_R(BB_BANK0(bias_bank) | BB_ITER(4),                  \
                            FIELD((input_base), 0, 5), BB_FUNC7(SMATMUL_BIAS))

#define bb_smatmul_os(a_bank, b_bank, c_bank, rows, cols, k, first, last,      \
                      output_base)                                             \
  BUCKYBALL_INSTRUCTION_R_R(                                                   \
      BB_BANK0(a_bank) | BB_BANK1(b_bank) | BB_BANK2(c_bank) | BB_ITER(k),     \
      BB_SMATMUL_CFG(rows, cols, first, last, output_base),                    \
      BB_FUNC7(SMATMUL_OS))

#endif
#endif // _BB_SMATMUL_H_
