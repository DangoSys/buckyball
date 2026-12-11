#include "cube_fixture.h"

static uint16_t rows[THREAD_MEM_BANK_ENTRIES][8] __attribute__((aligned(64)));

int main(void) {
  cube_setup();
  cube_upload();
  for (unsigned r = 0; r < THREAD_MEM_BANK_ENTRIES; ++r)
    for (unsigned e = 0; e < 8; ++e)
      rows[r][e] = 0x3555;
  for (unsigned x = 0; x < 16; ++x)
    rows[THREAD_MEM_BANK_ENTRIES - 2 + x / 8][x % 8] = 0x3c00 + x;
  bb_mvin_group((uintptr_t)rows, C, 0, THREAD_MEM_BANK_ENTRIES, 1);
  bb_cube_load_pe(C, 0, THREAD_MEM_BANK_ENTRIES - 2);
  bb_barrier();
  for (unsigned x = 0; x < 16; ++x)
    rows[THREAD_MEM_BANK_ENTRIES - 2 + x / 8][x % 8] = 0x3555;
  bb_mvin_group((uintptr_t)rows, D, 0, THREAD_MEM_BANK_ENTRIES, 1);
  bb_barrier();
  bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, THREAD_MEM_BANK_ENTRIES - 2, 0);
  bb_mvout_group((uintptr_t)rows, D, 0, THREAD_MEM_BANK_ENTRIES, 1);
  bb_barrier();
  for (unsigned r = 0; r < THREAD_MEM_BANK_ENTRIES; ++r)
    for (unsigned e = 0; e < 8; ++e) {
      uint16_t want =
          r < THREAD_MEM_BANK_ENTRIES - 2
              ? 0x3555
              : 0x3c00 + (r - (THREAD_MEM_BANK_ENTRIES - 2)) * 8 + e;
      if (rows[r][e] != want)
        return 1;
    }
  cube_release();
  puts("Cube final valid C and D rows PASS");
  return 0;
}
