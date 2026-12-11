#include "cube_fixture.h"

int main(void) {
  cube_setup();
  // Both inputs start at row0; halves differ in magnitude and sign.
  for (unsigned i = 0; i < 4; ++i)
    for (unsigned e = 0; e < 16; ++e) {
      a[2 * i][0][e] = i + 1;
      a[2 * i + 1][0][e] = 2 * i + 3;
      b[2 * i][0][e] = i + 1;
      b[2 * i + 1][0][e] = -(int)(i + 1);
    }
  cube_upload();
  bb_cube_clear_pe();
  bb_cube_mxmm(A, B, D, BB_CUBE_MXINT8, 1, 0, 1, 0);
  // D[i,j] = -(i+2)*(j+1)/256.
  const uint16_t expected[16] = {0xa000, 0xa400, 0xa600, 0xa800, 0xa200, 0xa600,
                                 0xa880, 0xaa00, 0xa400, 0xa800, 0xaa00, 0xac00,
                                 0xa500, 0xa900, 0xab80, 0xad00};
  if (cube_expect_d(expected))
    return 1;
  cube_release();
  puts("Cube MXINT8 groups, row0 inputs and row-major D PASS");
  return 0;
}
