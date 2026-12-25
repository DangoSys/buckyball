#include "cube_fixture.h"

int main(void) {
  cube_setup();
  for (unsigned i = 0; i < 4; ++i) {
    a[2 * i][0][0] = i < 2 ? 2 : 10; // First dot = +1 or -1.
    b[2 * i][0][0] = 2;
    a[2 * i + 1][0][0] = (i & 1 ? 3 : 1) | (i < 2 ? 0 : 8);
    b[2 * i + 1][0][0] = 1;
    scales[0][4 + i] = scales[1][4 + i] = 118;
    for (unsigned j = 0; j < 4; ++j)
      c[1 + (4 * i + j) / 8][(4 * i + j) % 8] = i < 2 ? 0xbc00 : 0x3c00;
  }
  // Second dot = +/- 1 or 3 times 2^-20, halfway between 20-bit values.
  bb_mvin_group((uintptr_t)c, C, 0, 4, 1);
  cube_upload();
  bb_cube_load_pe(C, 0, 1);
  bb_cube_mxmm(A, B, D, BB_CUBE_MXFP4, 2, 0, 1, 0);
  const uint16_t expected[16] = {0, 0, 0, 0, 0x0040, 0x0040, 0x0040, 0x0040,
                                 0, 0, 0, 0, 0x8040, 0x8040, 0x8040, 0x8040};
  if (cube_expect_d(expected))
    return 1;
  cube_release();
  puts("Cube FP4 pairs round to 20 bits before FP16 accumulation PASS");
  return 0;
}
