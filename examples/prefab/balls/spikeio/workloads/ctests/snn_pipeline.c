#include "snn_common.h"
#include <stdio.h>

int main(void) {
  for (unsigned bank = SNN_FEATURES; bank <= SNN_LABEL; ++bank)
    bb_mem_alloc(bank, 1, 1);
  snn_load_demo_weights(SNN_LABEL);

  const unsigned expected_labels[4] = {14, 14, 8, 15};
  for (unsigned frame = 0; frame < 4; ++frame) {
    bb_mvin((uintptr_t)snn_samples[frame], SNN_FEATURES, 1, 1);
    spike_encode(SNN_FEATURES, SNN_SPIKES, 5);
    syntzulu_run_bank(SNN_SPIKES, SNN_POTENTIALS);
    spike_argmax(SNN_POTENTIALS, SNN_LABEL);
    if (snn_read_row(SNN_LABEL) != expected_labels[frame])
      return 1 + frame;
  }

  for (unsigned bank = SNN_FEATURES; bank <= SNN_LABEL; ++bank)
    bb_mem_release(bank);
  puts("SNN pipeline PASS");
  return 0;
}
