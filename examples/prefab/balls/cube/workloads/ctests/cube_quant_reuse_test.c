#include "cube_fixture.h"

static uint8_t elements[8][16] __attribute__((aligned(64)));
static uint8_t result_scales[16] __attribute__((aligned(64)));

int main(void) {
  cube_setup();
  cube_upload();
  for (unsigned pass = 0; pass < 2; ++pass) {
    for (unsigned x = 0; x < 16; ++x)
      c[1 + x / 8][x % 8] = pass ? 0x4400 : 0x5800;
    bb_mvin_group((uintptr_t)c, C, 0, 4, 1);
    bb_cube_load_pe(C, 0, 1);
    for (unsigned n = 0; n < 8; ++n)
      bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, 1, 1);
    bb_cube_quantize(pass ? BB_CUBE_MXFP4 : BB_CUBE_MXINT8, Q, 0, 0, 1, 0);
    bb_mvout_group((uintptr_t)elements, Q, 0, pass ? 4 : 8, 1);
    bb_mvout_group((uintptr_t)result_scales, Q, 1, 1, 1);
    bb_barrier();
    for (unsigned x = 0; x < (pass ? 64 : 128); ++x)
      if (elements[x / 16][x % 16] != (pass ? 0x66 : 64))
        return 1;
    for (unsigned i = 0; i < 4; ++i)
      if (result_scales[i] != (pass ? 127 : 134))
        return 1;
  }
  cube_release();
  puts("Cube QUANTIZE resets append position and Emax before smaller values "
       "PASS");
  return 0;
}
