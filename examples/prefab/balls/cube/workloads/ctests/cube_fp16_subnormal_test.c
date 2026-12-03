#include "cube_fixture.h"

int main(void) {
  cube_setup();
  for (unsigned i = 0; i < 4; ++i) {
    a[2 * i][0][0] = 1;
    b[2 * i][0][0] = 1;
    scales[0][i] = 115;
  }
  cube_upload();
  bb_cube_clear_pe();
  bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, 1, 0);
  uint16_t expected[16];
  for (unsigned i = 0; i < 16; ++i)
    expected[i] = 1; // (1/64)^2 * 2^-12 = 2^-24.
  if (cube_expect_d(expected))
    return 1;
  bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, 1, 0);
  for (unsigned i = 0; i < 16; ++i)
    expected[i] = 2;
  if (cube_expect_d(expected))
    return 1;
  cube_release();
  puts("Cube FP16 subnormal results accumulate PASS");
  return 0;
}
