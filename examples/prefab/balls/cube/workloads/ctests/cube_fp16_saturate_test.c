#include "cube_fixture.h"

int main(void) {
  cube_setup();
  for (unsigned i = 0; i < 4; ++i)
    for (unsigned half = 0; half < 2; ++half) {
      // Integer code -128 is a legal input, with value -2.
      memset(a[2 * i + half][0], i & 1 ? 0x80 : 64, ROW_BYTES);
      memset(b[2 * i + half][0], 64, ROW_BYTES);
    }
  memset(scales[0], 143, ROW_BYTES);
  cube_upload();
  bb_cube_clear_pe();
  bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, 1, 0);
  uint16_t expected[16];
  for (unsigned i = 0; i < 16; ++i)
    expected[i] = (i / 4) & 1 ? 0xfbff : 0x7bff;
  if (cube_expect_d(expected))
    return 1;
  cube_release();
  puts("Cube signed finite FP16 saturation PASS");
  return 0;
}
