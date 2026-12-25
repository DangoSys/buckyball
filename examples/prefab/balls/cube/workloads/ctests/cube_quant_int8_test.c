#include "cube_fixture.h"

static uint8_t elements[12][16] __attribute__((aligned(64)));
static uint8_t result_scales[4][16] __attribute__((aligned(64)));
static uint8_t other[2][16] __attribute__((aligned(64)));

int main(void) {
  cube_setup();
  cube_upload();
  memset(elements, 0xa5, sizeof(elements));
  memset(result_scales, 0xa5, sizeof(result_scales));
  memset(other, 0xa5, sizeof(other));
  bb_mvin_group((uintptr_t)elements, Q, 0, 12, 1);
  bb_mvin_group((uintptr_t)result_scales, Q, 1, 4, 1);
  bb_mvin_group((uintptr_t)other, Q, 2, 2, 1);
  const uint16_t values[8] = {0x3ff8, 0xbff8, 0x2000, 0x2600,
                              0x2900, 0xa000, 0xa600, 0x3c00};
  const int8_t codes[8] = {127, -127, 0, 2, 2, 0, -2, 64};
  const uint16_t tiny[4] = {0x0400, 0x03ff, 0x8400, 0x83ff};
  const uint8_t scale_codes[4] = {127, 128, 127, 113};
  for (unsigned n = 0; n < 8; ++n) {
    for (unsigned i = 0; i < 4; ++i)
      for (unsigned j = 0; j < 4; ++j) {
        unsigned e = 4 * n + j;
        uint16_t v = i < 2    ? values[e % 8] + i * 0x400
                     : i == 2 ? (e & 1 ? 0x83ff : 0x0001)
                              : tiny[e % 4];
        c[1 + (4 * i + j) / 8][(4 * i + j) % 8] = v;
      }
    bb_mvin_group((uintptr_t)c, C, 0, 4, 1);
    bb_cube_load_pe(C, 0, 1);
    bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, 1, 1);
    bb_barrier();
  }
  bb_cube_quantize(BB_CUBE_MXINT8, Q, 0, 2, 1, 1);
  bb_mvout_group((uintptr_t)elements, Q, 0, 12, 1);
  bb_mvout_group((uintptr_t)result_scales, Q, 1, 4, 1);
  bb_mvout_group((uintptr_t)other, Q, 2, 2, 1);
  bb_barrier();
  for (unsigned x = 0; x < sizeof(elements); ++x) {
    uint8_t want = 0xa5;
    if (x >= 32 && x < 160) {
      unsigned i = (x - 32) / 32, e = (x - 32) % 32;
      want = i < 2        ? (uint8_t)codes[e % 8]
             : i == 2     ? 0
             : e % 4 == 0 ? 64
             : e % 4 == 2 ? (uint8_t)-64
                          : 0;
    }
    if (elements[x / 16][x % 16] != want)
      return 1;
  }
  for (unsigned x = 0; x < sizeof(result_scales); ++x)
    if (result_scales[x / 16][x % 16] !=
        (x >= 16 && x < 20 ? scale_codes[x - 16] : 0xa5))
      return 1;
  for (unsigned x = 0; x < sizeof(other); ++x)
    if (other[x / 16][x % 16] != 0xa5)
      return 1;
  cube_release();
  puts("Cube INT8 quantization, source flush, RNE and byte mask PASS");
  return 0;
}
