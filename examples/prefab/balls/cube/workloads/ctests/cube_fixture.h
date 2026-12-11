#ifndef CUBE_FIXTURE_H
#define CUBE_FIXTURE_H

#include <bbhw/isa/isa.h>
#include <isa/cube.h>
#include <stdio.h>
#include <string.h>

enum { A = 0, B = 1, D = 2, C = 3, Q = 4, ROW_BYTES = 16 };
static uint8_t a[8][4][ROW_BYTES] __attribute__((aligned(64)));
static uint8_t b[8][4][ROW_BYTES] __attribute__((aligned(64)));
static uint8_t scales[2][ROW_BYTES] __attribute__((aligned(64)));
static uint16_t c[4][8] __attribute__((aligned(64)));
static uint16_t d[4][8] __attribute__((aligned(64)));

static inline void cube_setup(void) {
  bb_mem_alloc(A, 1, 9);
  bb_mem_alloc(B, 1, 9);
  bb_mem_alloc(D, 1, 2);
  bb_mem_alloc(C, 1, 1);
  bb_mem_alloc(Q, 1, 3);
  memset(a, 0, sizeof(a));
  memset(b, 0, sizeof(b));
  memset(c, 0, sizeof(c));
  memset(scales, 127, sizeof(scales));
  for (unsigned i = 0; i < 32; ++i)
    d[i / 8][i % 8] = 0x3555;
  bb_mvin_group((uintptr_t)d, D, 0, 4, 1);
  bb_mvin_group((uintptr_t)d, D, 1, 4, 1);
}

static inline void cube_upload(void) {
  for (unsigned group = 0; group < 8; ++group) {
    bb_mvin_group((uintptr_t)a[group], A, group, 4, 1);
    bb_mvin_group((uintptr_t)b[group], B, group, 4, 1);
  }
  bb_mvin_group((uintptr_t)scales[0], A, 8, 1, 1);
  bb_mvin_group((uintptr_t)scales[1], B, 8, 1, 1);
  bb_barrier();
}

static inline int cube_expect_d(const uint16_t expected[16]) {
  bb_mvout_group((uintptr_t)d, D, 0, 4, 1);
  bb_barrier();
  for (unsigned x = 0; x < 32; ++x) {
    uint16_t want = x >= 8 && x < 24 ? expected[x - 8] : 0x3555;
    if (d[x / 8][x % 8] != want) {
      printf("D[%u]: got %04x, expected %04x\n", x, d[x / 8][x % 8], want);
      return 1;
    }
  }
  bb_mvout_group((uintptr_t)d, D, 1, 4, 1);
  bb_barrier();
  for (unsigned x = 0; x < 32; ++x)
    if (d[x / 8][x % 8] != 0x3555)
      return 1;
  return 0;
}

static inline void cube_release(void) {
  for (unsigned bank = A; bank <= Q; ++bank)
    bb_mem_release(bank);
}

#endif
