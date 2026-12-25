#include "cube_fixture.h"

int main(void) {
  cube_setup();
  const uint16_t initial[16] = {0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400,
                                0x3555, 0xb555, 0x3c00, 0xbc00, 0x4000, 0xc000,
                                0x7bff, 0xfbff, 0x0002, 0x8002};
  for (unsigned i = 0; i < 16; ++i)
    c[1 + i / 8][i % 8] = initial[i];
  bb_mvin_group((uintptr_t)c, C, 0, 4, 1);
  cube_upload();
  bb_cube_load_pe(C, 0, 1);
  bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, 1, 0);
  if (cube_expect_d(initial))
    return 1;
  bb_cube_clear_pe();
  bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, 1, 0);
  const uint16_t zero[16] = {0};
  if (cube_expect_d(zero))
    return 1;
  cube_release();
  puts("Cube LOAD_PE exact bits and CLEAR_PE PASS");
  return 0;
}
