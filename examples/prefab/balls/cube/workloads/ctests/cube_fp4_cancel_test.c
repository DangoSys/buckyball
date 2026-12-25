#include "cube_fixture.h"

int main(void) {
  cube_setup();
  for (unsigned i = 0; i < 4; ++i) {
    memset(a[2 * i][0], 0x77, ROW_BYTES);
    memset(a[2 * i + 1][0], 0xff, ROW_BYTES);
  }
  memset(b, 0x77, sizeof(b));
  memset(scales, 254, sizeof(scales));
  for (unsigned i = 0; i < 16; ++i)
    c[1 + i / 8][i % 8] = 0x0001;
  bb_mvin_group((uintptr_t)c, C, 0, 4, 1);
  cube_upload();
  bb_cube_load_pe(C, 0, 1);
  bb_cube_mxmm(A, B, D, BB_CUBE_MXFP4, 2, 0, 1, 0);
  uint16_t expected[16];
  for (unsigned i = 0; i < 16; ++i)
    expected[i] = 0x0001; // 2^-24 + 1152*2^254 - 1152*2^254.
  if (cube_expect_d(expected))
    return 1;
  cube_release();
  puts("Cube FP4 large cancellation preserves FP16 ACC PASS");
  return 0;
}
