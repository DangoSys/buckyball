#ifndef BUCKYBALL_SNN_COMMON_H
#define BUCKYBALL_SNN_COMMON_H

#include <isa/spikeio.h>
#include <isa/syntzulu.h>
#include <stdint.h>

enum { SNN_FEATURES, SNN_SPIKES, SNN_POTENTIALS, SNN_LABEL };

static const volatile int8_t snn_samples[4][16]
    __attribute__((aligned(128))) = {
        {6, 5, 0, -1, -128, 4, 5, 3, 1, 0, 4, 0, 2, 1, 5, 0},
        {0},
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 127},
        {6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21},
};

static volatile uint32_t snn_row[4] __attribute__((aligned(128)));

static inline uint32_t snn_read_row(unsigned bank) {
  bb_mvout((uintptr_t)snn_row, bank, 1, 1);
  asm volatile("fence rw,rw" ::: "memory");
  return snn_row[0];
}

static inline void snn_load_demo_weights(unsigned bank) {
  for (unsigned addr = 0; addr < 128; ++addr) {
    uint64_t weights =
        addr < 96 ? UINT64_C(0x0102040810203040)
                  : UINT64_C(0x0102030405060708) * (1 + ((addr >> 2) & 7));
    syntzulu_weight(bank, 0, addr, (uint32_t)weights);
    syntzulu_weight(bank, 1, addr, (uint32_t)(weights >> 32));
  }
}

#endif
