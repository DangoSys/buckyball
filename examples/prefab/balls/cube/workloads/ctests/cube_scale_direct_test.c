#include "cube_fixture.h"

int main(void) {
  cube_setup();
  memset(a, 1, sizeof(a));
  memset(b, 1, sizeof(b));
  memset(scales[1], 128, ROW_BYTES);
  cube_upload();
  bb_cube_clear_pe();
  bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, 1, 0);
  uint16_t expected[16];
  for (unsigned i = 0; i < 16; ++i)
    expected[i] = 0x2400; // A scale=1, B scale=2: 1/64.
  if (cube_expect_d(expected))
    return 1;
  memset(scales[1], 126, ROW_BYTES);
  bb_mvin_group((uintptr_t)scales[1], B, 8, 1, 1);
  bb_cube_clear_pe();
  bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, 1, 0);
  for (unsigned i = 0; i < 16; ++i)
    expected[i] = 0x1c00; // A remains 1, B becomes 0.5: 1/256.
  if (cube_expect_d(expected))
    return 1;
  cube_release();
  puts("Cube direct scale reads observe single-side bank updates PASS");
  return 0;
}
