#include "cube_fixture.h"

static uint8_t scale_data[4][16] __attribute__((aligned(64)));

int main(void) {
  cube_setup();
  memset(a, 0x22, sizeof(a));
  memset(b, 0x22, sizeof(b));
  cube_upload();
  memset(scale_data, 127, sizeof(scale_data));
  for (unsigned block = 0; block < 6; ++block)
    for (unsigned i = 0; i < 4; ++i)
      scale_data[block / 4][(block % 4) * 4 + i] = 127 + block;
  bb_mvin_group((uintptr_t)scale_data, A, 8, 2, 1);
  bb_mvin_group((uintptr_t)(scale_data + 2), B, 8, 2, 1);
  uint16_t expected[16];
  for (unsigned i = 0; i < 16; ++i)
    expected[i] = 0x67e0; // 32*(1+2+4+8+16+32) = 2016.
  for (unsigned command = 0; command < 2; ++command) {
    bb_cube_clear_pe();
    bb_cube_mxmm(A, B, D, BB_CUBE_MXFP4, 6, 0, 1, 0);
    if (cube_expect_d(expected))
      return 1;
  }
  cube_release();
  puts("Cube 128-bit scale rows and per-command scale origin PASS");
  return 0;
}
