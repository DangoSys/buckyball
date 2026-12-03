#include "cube_fixture.h"

static uint8_t elements[8][16] __attribute__((aligned(64)));
static uint8_t result_scales[16] __attribute__((aligned(64)));

int main(void) {
  cube_setup();
  cube_upload();
  for (unsigned n = 0; n < 8; ++n) {
    memset(c, 0, sizeof(c));
    for (unsigned i = 0; i < 4; ++i)
      for (unsigned j = 0; j < 4; ++j)
        c[1 + (4 * i + j) / 8][(4 * i + j) % 8] =
            n == 2 * i ? 0x3c00 + i * 0x400 : 0;
    bb_mvin_group((uintptr_t)c, C, 0, 4, 1);
    bb_cube_load_pe(C, 0, 1);
    bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, 1, 1);
  }
  bb_cube_quantize(BB_CUBE_MXINT8, Q, 0, 0, 1, 0);
  bb_mvout_group((uintptr_t)elements, Q, 0, 8, 1);
  bb_mvout_group((uintptr_t)result_scales, Q, 1, 1, 1);
  bb_barrier();
  for (unsigned i = 0; i < 4; ++i) {
    if (result_scales[i] != 127 + i)
      return 1;
    for (unsigned e = 0; e < 32; ++e)
      if (elements[2 * i + e / 16][e % 16] != (e / 4 == 2 * i ? 64 : 0))
        return 1;
  }
  cube_release();
  puts("Cube Emax retains peaks from earlier Q append batches PASS");
  return 0;
}
