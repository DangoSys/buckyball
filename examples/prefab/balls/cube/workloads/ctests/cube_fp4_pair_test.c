#include "cube_fixture.h"

int main(void) {
  cube_setup();
  for (unsigned i = 0; i < 4; ++i) {
    memset(a[2 * i][0], i & 1 ? 0xaa : 0x22, ROW_BYTES);
    memset(a[2 * i + 1][0], 0x22, ROW_BYTES);
    memset(b[2 * i][0], 0x22, ROW_BYTES);
    memset(b[2 * i + 1][0], i & 1 ? 0xaa : 0x22, ROW_BYTES);
    scales[0][4 + i] = 126;
    scales[1][4 + i] = 126;
  }
  cube_upload();
  bb_cube_clear_pe();
  bb_cube_mxmm(A, B, D, BB_CUBE_MXFP4, 2, 0, 1, 0);
  const uint16_t expected[16] = {0x5100, 0x4e00, 0x5100, 0x4e00, 0xce00, 0xd100,
                                 0xce00, 0xd100, 0x5100, 0x4e00, 0x5100, 0x4e00,
                                 0xce00, 0xd100, 0xce00, 0xd100}; // ±32 ± 8.
  if (cube_expect_d(expected))
    return 1;
  cube_release();
  puts("Cube FP4 consecutive blocks and independent scales PASS");
  return 0;
}
