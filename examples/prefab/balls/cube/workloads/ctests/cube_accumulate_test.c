#include "cube_fixture.h"

int main(void) {
  cube_setup();
  memset(a, 1, sizeof(a));
  memset(b, 1, sizeof(b));
  cube_upload();
  bb_cube_clear_pe();
  bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 2, 0, 1, 0);
  bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, 1, 0);
  uint16_t expected[16];
  for (unsigned i = 0; i < 16; ++i)
    expected[i] = 0x2600; // Three dot products: 3/128.
  if (cube_expect_d(expected))
    return 1;
  cube_release();
  puts("Cube multiple batches and resident ACC PASS");
  return 0;
}
