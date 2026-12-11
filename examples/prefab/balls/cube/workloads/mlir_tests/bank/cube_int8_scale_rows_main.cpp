#include <CRunnerUtils.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

using Input = StridedMemRefType<uint8_t, 2>;
using Tile = StridedMemRefType<uint16_t, 2>;
extern "C" void _mlir_ciface_cube_int8_scale_rows(Input *, Input *, Tile *,
                                                  Tile *);

int main() {
  constexpr int depth = THREAD_MEM_BANK_ENTRIES;
  alignas(64) static uint8_t elements[depth][16];
  alignas(64) static uint8_t scales[(depth + 3) / 4][16];
  alignas(64) uint16_t initial[4][8], result[4][8];
  std::memset(elements, 1, sizeof(elements));
  std::memset(scales, 130, sizeof(scales));
  for (int row = 0; row < 4; ++row)
    for (auto &value : initial[row])
      value = row == 1 || row == 2 ? 0x3800 : 0x3555;

  Input a{elements[0], elements[0], 0, {depth, 16}, {16, 1}};
  Input s{scales[0], scales[0], 0, {(depth + 3) / 4, 16}, {16, 1}};
  Tile c{initial[0], initial[0], 0, {4, 8}, {8, 1}};
  Tile d{result[0], result[0], 0, {4, 8}, {8, 1}};
  _mlir_ciface_cube_int8_scale_rows(&a, &s, &c, &d);

  // Each block adds 0.5 to C, which also starts at 0.5. At 1024,
  // another 0.5 rounds back to 1024 in FP16.
  auto sum = static_cast<_Float16>((depth < 2048 ? depth + 1 : 2048) * 0.5f);
  uint16_t expected;
  std::memcpy(&expected, &sum, sizeof(expected));
  for (int row = 0; row < 4; ++row)
    for (int col = 0; col < 8; ++col) {
      uint16_t want = row == 1 || row == 2 ? expected : 0x3555;
      if (result[row][col] != want) {
        std::printf("Cube D[%d,%d]: got %04x, expected %04x\n", row, col,
                    result[row][col], want);
        return 1;
      }
    }
  std::puts("Cube INT8 scale rows PASS");
  return 0;
}
