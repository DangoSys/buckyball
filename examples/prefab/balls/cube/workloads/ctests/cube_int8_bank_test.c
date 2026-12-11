#include "cube_fixture.h"

static uint8_t input[THREAD_MEM_BANK_ENTRIES][16] __attribute__((aligned(64)));
static uint8_t scale_data[(THREAD_MEM_BANK_ENTRIES + 3) / 4][16]
    __attribute__((aligned(64)));

int main(void) {
  cube_setup();
  for (unsigned row = 0; row < THREAD_MEM_BANK_ENTRIES; ++row)
    memset(input[row], row & 1 ? 0xff : 1, ROW_BYTES);
  for (unsigned group = 0; group < 8; ++group)
    bb_mvin_group((uintptr_t)input, A, group, THREAD_MEM_BANK_ENTRIES, 1);
  memset(input, 1, sizeof(input));
  for (unsigned group = 0; group < 8; ++group)
    bb_mvin_group((uintptr_t)input, B, group, THREAD_MEM_BANK_ENTRIES, 1);
  memset(scale_data, 127, sizeof(scale_data));
  bb_mvin_group((uintptr_t)scale_data, B, 8, sizeof(scale_data) / ROW_BYTES, 1);
  for (unsigned i = 0; i < 4; ++i) {
    unsigned byte = 4 * (THREAD_MEM_BANK_ENTRIES - 1) + i;
    scale_data[byte / ROW_BYTES][byte % ROW_BYTES] = 128;
  }
  bb_mvin_group((uintptr_t)scale_data, A, 8, sizeof(scale_data) / ROW_BYTES, 1);
  bb_cube_clear_pe();
  bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, THREAD_MEM_BANK_ENTRIES, 0, 1, 0);
  uint16_t expected[16];
  for (unsigned i = 0; i < 16; ++i)
    expected[i] = THREAD_MEM_BANK_ENTRIES & 1 ? 0x2400 : 0xa000;
  if (cube_expect_d(expected))
    return 1;
  cube_release();
  puts("Cube INT8 full-depth element and final scale batch PASS");
  return 0;
}
