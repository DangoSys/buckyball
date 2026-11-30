#include "snn_common.h"
#include <stdio.h>

static int check_potentials(unsigned mask, uint16_t previous[16]) {
  static volatile uint32_t rows[8][4] __attribute__((aligned(128)));
  bb_mvout((uintptr_t)rows, SNN_POTENTIALS, 8, 1);
  asm volatile("fence rw,rw" ::: "memory");
  for (unsigned pair = 0; pair < 8; ++pair) {
    for (unsigned lane = 0; lane < 2; ++lane) {
      unsigned index = 2 * pair + lane;
      unsigned v = previous[index] * 3672u / 4096u;
      if (mask)
        v += (lane ? 40u : 104u) * (pair + 1);
      previous[index] = v >= 1024 ? 0 : v;
    }
    uint32_t word =
        previous[2 * pair] | ((uint32_t)previous[2 * pair + 1] << 16);
    if (rows[pair][0] != word || rows[pair][1] || rows[pair][2] ||
        rows[pair][3])
      return 0;
  }
  return 1;
}

int main(void) {
  for (unsigned bank = SNN_FEATURES; bank <= SNN_LABEL; ++bank)
    bb_mem_alloc(bank, 1, 1);
  snn_load_demo_weights(SNN_LABEL);

  const unsigned expected_labels[4] = {14, 14, 8, 15};
  const unsigned expected_masks[4] = {1, 0, 0x8000, 0xffff};
  const unsigned expected_counts[4] = {0, 0, 3, 2};
  uint16_t previous[16] = {0};

  for (unsigned frame = 0; frame < 4; ++frame) {
    bb_mvin((uintptr_t)snn_samples[frame], SNN_FEATURES, 1, 1);
    spike_encode(SNN_FEATURES, SNN_SPIKES, 5);
    if (snn_read_row(SNN_SPIKES) != expected_masks[frame])
      return 10 + frame;
    syntzulu_run_bank(SNN_SPIKES, SNN_POTENTIALS);
    spike_argmax(SNN_POTENTIALS, SNN_LABEL);
    if (snn_read_row(SNN_LABEL) != expected_labels[frame])
      return 1 + frame;
    if (!check_potentials(expected_masks[frame], previous))
      return 20 + frame;
    syntzulu_store_spikes(SNN_POTENTIALS);
    BUCKYBALL_INSTRUCTION_R_R(BB_BANK0(SNN_POTENTIALS) | BB_BANK2(SNN_LABEL) |
                                  BB_ITER(1) | BB_UPDATE_WR,
                              0, FUNCT7(spikeio, SPIKE_COUNT));
    if (snn_read_row(SNN_LABEL) != expected_counts[frame])
      return 30 + frame;
  }

  // Tie-breaking check: negative maximum occurs twice, at indices 3 and 12.
  static uint32_t tied[8][4] __attribute__((aligned(128)));
  for (unsigned i = 0; i < 8; ++i)
    tied[i][0] = UINT32_C(0x80008000);
  tied[1][0] = UINT32_C(0xffff8000);
  tied[6][0] = UINT32_C(0x8000ffff);
  bb_mvin((uintptr_t)tied, SNN_POTENTIALS, 8, 1);
  spike_argmax(SNN_POTENTIALS, SNN_LABEL);
  if (snn_read_row(SNN_LABEL) != 3)
    return 40;

  for (unsigned bank = SNN_FEATURES; bank <= SNN_LABEL; ++bank)
    bb_mem_release(bank);
  puts("SNN pipeline check PASS");
  return 0;
}
