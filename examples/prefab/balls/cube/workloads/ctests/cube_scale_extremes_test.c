#include "cube_fixture.h"

int main(void) {
  cube_setup();
  memset(a, 1, sizeof(a));
  memset(b, 1, sizeof(b));
  memset(scales[0], 0, ROW_BYTES);
  memset(scales[1], 254, ROW_BYTES);
  cube_upload();
  bb_cube_clear_pe();
  bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, 1, 0);
  uint16_t expected[16];
  for (unsigned i = 0; i < 16; ++i)
    expected[i] = 0x2000; // 2^-127 * 2^127 = 1.
  if (cube_expect_d(expected))
    return 1;
  cube_release();
  puts("Cube full finite E8M0 exponent range PASS");
  return 0;
}
