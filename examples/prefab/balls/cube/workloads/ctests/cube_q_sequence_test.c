#include "cube_fixture.h"

static uint8_t elements[8][16] __attribute__((aligned(64)));
static uint8_t result_scales[16] __attribute__((aligned(64)));

int main(void) {
  cube_setup();
  cube_upload();
  const uint16_t integers[32] = {
      0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800,
      0x4880, 0x4900, 0x4980, 0x4a00, 0x4a80, 0x4b00, 0x4b80, 0x4c00,
      0x4c40, 0x4c80, 0x4cc0, 0x4d00, 0x4d40, 0x4d80, 0x4dc0, 0x4e00,
      0x4e40, 0x4e80, 0x4ec0, 0x4f00, 0x4f40, 0x4f80, 0x4fc0, 0x5000};
  for (unsigned n = 0; n < 8; ++n) {
    for (unsigned i = 0; i < 4; ++i)
      for (unsigned j = 0; j < 4; ++j)
        c[1 + (4 * i + j) / 8][(4 * i + j) % 8] =
            integers[4 * n + j] + i * 0x400;
    bb_mvin_group((uintptr_t)c, C, 0, 4, 1);
    bb_cube_load_pe(C, 0, 1);
    bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, 1, 1);
    bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, 1, 0);
    bb_barrier();
  }
  bb_cube_quantize(BB_CUBE_MXINT8, Q, 0, 0, 1, 0);
  bb_mvout_group((uintptr_t)elements, Q, 0, 8, 1);
  bb_mvout_group((uintptr_t)result_scales, Q, 1, 1, 1);
  bb_barrier();
  for (unsigned i = 0; i < 4; ++i) {
    for (unsigned e = 0; e < 32; ++e)
      if (elements[2 * i + e / 16][e % 16] != 2 * (e + 1))
        return 1;
    if (result_scales[i] != 132 + i)
      return 1;
  }
  cube_release();
  puts("Cube Q row order and append switch PASS");
  return 0;
}
