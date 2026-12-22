#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern "C" void check_result(int32_t *, int32_t *data, int64_t offset,
                             int64_t rows, int64_t cols, int64_t stride,
                             int64_t laneStride) {
  if (rows != 8 || cols != 8)
    exit(1);
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j) {
      int expected = 0;
      for (int k = 0; k < 8; ++k)
        expected += (i - k) * (k + j);
      if (data[offset + i * stride + j * laneStride] != expected) {
        printf("smatmul_native_8x8 FAIL row=%d col=%d\n", i, j);
        exit(1);
      }
    }
  printf("smatmul_native_8x8 PASS\n");
}
