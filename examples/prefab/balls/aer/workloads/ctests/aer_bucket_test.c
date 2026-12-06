// Self-contained KISS ctest for AerBall: 3-bucket Spike Bucketing on shared
// Banks (0 KB private wMem). Accumulates 60 + 60 + 60 = 180 >= threshold 150.
#include "buckyball.h"
#include <aer.h>
#include <dma.h>
#include <stdint.h>
#include <stdio.h>

static uint32_t cfg_beats[3 * 4] __attribute__((aligned(64)));
static uint32_t weight_beats[64 * 4] __attribute__((aligned(64)));
static uint16_t aer_events[64] __attribute__((aligned(64)));
static uint32_t out_beats[4 * 4] __attribute__((aligned(64)));

int main(void) {
  // Configure 10 output neurons: threshold=150, leak=5.
  for (uint32_t i = 0; i < 10; ++i) {
    cfg_beats[i] = (5u << 24) | (150u << 12);
  }
  // Fill 64 weight rows with signed INT4 +1 per lane.
  for (uint32_t i = 0; i < 64 * 4; ++i) {
    weight_beats[i] = 0x11111111u;
  }
  // Build 60 16-bit AER events targeting rows 0..59.
  for (uint32_t i = 0; i < 60; ++i) {
    aer_events[i] = (uint16_t)i;
  }

  bb_mem_alloc(0, 1, 1);
  bb_mem_alloc(1, 1, 1);
  bb_mem_alloc(2, 1, 1);

  bb_mvin((uintptr_t)cfg_beats, 0, 3, 1);
  aer_reset(2);
  aer_load_cfg(0, 2, 10, 0, 10, 0);

  bb_mvin((uintptr_t)aer_events, 0, 8, 1);
  bb_mvin((uintptr_t)weight_beats, 1, 64, 1);

  // Buckets 0 and 1 accumulate only (defer_fire=1); bucket 2 fires + writes.
  aer_run_bucket(0, 1, 2, 60, 0, 0, 0, 0, 1);
  aer_run_bucket(0, 1, 2, 60, 0, 0, 0, 0, 1);
  aer_run_bucket(0, 1, 2, 60, 0, 0, 0, 0, 0);

  bb_mvout((uintptr_t)out_beats, 2, 4, 1);
  bb_mem_release(0);
  bb_mem_release(1);
  bb_mem_release(2);

  if (out_beats[0] != 1u || out_beats[11] != 10u) {
    printf("FAIL aer_bucket_test: class0=%u total=%u\n", out_beats[0],
           out_beats[11]);
    return 1;
  }
  printf("PASS aer_bucket_test\n");
  return 0;
}
