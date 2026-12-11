#include "cube_fixture.h"

int main(void) {
  cube_setup();
  for (unsigned i = 0; i < 4; ++i) {
    a[2 * i][0][0] = 1;
    b[2 * i][0][0] = 1;
    scales[0][i] = 128;
  }
  for (unsigned i = 0; i < 16; ++i)
    c[1 + i / 8][i % 8] = 0x3c00 + (i & 1);
  bb_mvin_group((uintptr_t)c, C, 0, 4, 1);
  cube_upload();
  bb_cube_load_pe(C, 0, 1);
  bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, 1, 0);
  uint16_t expected[16];
  for (unsigned i = 0; i < 16; ++i)
    expected[i] = i & 1 ? 0x3c02 : 0x3c00; // Add half an ULP at 1.
  if (cube_expect_d(expected))
    return 1;
  cube_release();
  puts("Cube FP16 nearest-even midpoints PASS");
  return 0;
}
