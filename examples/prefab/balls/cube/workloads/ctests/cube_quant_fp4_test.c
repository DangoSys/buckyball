#include "cube_fixture.h"

static uint8_t elements[8][16] __attribute__((aligned(64)));
static uint8_t result_scales[3][16] __attribute__((aligned(64)));

int main(void) {
  cube_setup();
  cube_upload();
  memset(elements, 0xa5, sizeof(elements));
  memset(result_scales, 0xa5, sizeof(result_scales));
  bb_mvin_group((uintptr_t)elements, Q, 0, 8, 1);
  bb_mvin_group((uintptr_t)result_scales, Q, 1, 3, 1);
  const uint16_t values[2][8] = {
      {0x4700, 0xc700, 0x3400, 0x3a00, 0x3d00, 0x3f00, 0x4100, 0x4300},
      {0x3c00, 0xbc00, 0x4000, 0xc000, 0x4200, 0xc200, 0x4800, 0xc800}};
  const uint8_t packed[2][4] = {{0xf7, 0x20, 0x42, 0x64},
                                {0x91, 0xa2, 0xb3, 0xe6}};
  for (unsigned n = 0; n < 8; ++n) {
    for (unsigned i = 0; i < 4; ++i)
      for (unsigned j = 0; j < 4; ++j) {
        uint16_t v = i < 2    ? values[i][(4 * n + j) % 8]
                     : i == 2 ? (j & 1 ? 0x8001 : 0x03ff)
                              : 0;
        c[1 + (4 * i + j) / 8][(4 * i + j) % 8] = v;
      }
    bb_mvin_group((uintptr_t)c, C, 0, 4, 1);
    bb_cube_load_pe(C, 0, 1);
    bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, 1, 1);
    bb_barrier();
  }
  bb_cube_quantize(BB_CUBE_MXFP4, Q, 0, 2, 1, 1);
  bb_mvout_group((uintptr_t)elements, Q, 0, 8, 1);
  bb_mvout_group((uintptr_t)result_scales, Q, 1, 3, 1);
  bb_barrier();
  for (unsigned x = 0; x < sizeof(elements); ++x) {
    uint8_t want = 0xa5;
    if (x >= 32 && x < 96) {
      unsigned i = (x - 32) / 16;
      want = i < 2 ? packed[i][x % 4] : 0;
    }
    if (elements[x / 16][x % 16] != want)
      return 1;
  }
  for (unsigned x = 0; x < sizeof(result_scales); ++x) {
    uint8_t want = x >= 16 && x < 20 ? (x == 17 ? 128 : 127) : 0xa5;
    if (result_scales[x / 16][x % 16] != want)
      return 1;
  }
  cube_release();
  puts("Cube E2M1 ties, saturation, subnormals and nibble order PASS");
  return 0;
}
