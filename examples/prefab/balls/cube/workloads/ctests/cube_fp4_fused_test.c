#include "cube_fixture.h"

int main(void) {
  cube_setup();
  for (unsigned group = 0; group < 8; ++group) {
    a[group][0][0] = 2; // One FP4 element=1 per block.
    b[group][0][0] = 2;
  }
  memset(scales[0], 116, ROW_BYTES); // Each dot contributes 2^-11.
  for (unsigned i = 0; i < 16; ++i)
    c[1 + i / 8][i % 8] = 0x3c00;
  bb_mvin_group((uintptr_t)c, C, 0, 4, 1);
  cube_upload();
  bb_cube_load_pe(C, 0, 1);
  bb_cube_mxmm(A, B, D, BB_CUBE_MXFP4, 2, 0, 1, 0);
  uint16_t expected[16];
  for (unsigned i = 0; i < 16; ++i)
    expected[i] = 0x3c01; // One rounding of 1 + 2^-11 + 2^-11.
  if (cube_expect_d(expected))
    return 1;
  cube_release();
  puts("Cube FP4 paired dots round together PASS");
  return 0;
}
