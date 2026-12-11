#include "tlb_common.h"

// The DMA page fault of a store to a page whose PTE is valid and writable but
// not dirty (Svade): the mvout stalls before any data moves, raises local
// interrupt 16 and accfault (0x5c0) reports a store at its address. The
// handler sets the dirty bit, as a kernel does, and resolves the fault
// (accfault bit 0); the store completes.
//
// The test runs in M with MPRV: the DMA translates as S. A return from the
// handler leaves MPP at U, so the pages are user pages and SUM lets S reach
// them.
#define ACCFAULT_STALLED (1UL << 63)
#define ACCFAULT_STORE (1UL << 62)
#define ACCFAULT_ADDRESS ((1UL << 62) - 1)
#define CAUSE_ACC_FAULT ((1UL << 63) | 16)
#define MIE_ACC_FAULT (1UL << 16)
#define MSTATUS_MIE (1UL << 3)
#define MSTATUS_SUM (1UL << 18)

static uint64_t *leaf;
static volatile uint64_t cause_seen;
static volatile uint64_t fault_seen;
static volatile int faults;

__attribute__((interrupt("machine"), aligned(4))) static void handler(void) {
  uint64_t cause, fault;
  asm volatile("csrr %0, mcause" : "=r"(cause));
  asm volatile("csrr %0, 0x5c0" : "=r"(fault));
  cause_seen = cause;
  fault_seen = fault;
  ++faults;
  *leaf |= TLB_PTE_D;
  asm volatile("fence rw, rw\n\tsfence.vma" ::: "memory");
  asm volatile("csrw 0x5c0, %0" ::"r"(1UL) : "memory");
}

int main(void) {
  tlb_select_hart();
  const char *name = "TLB DMA dirty fault";
  printf("[%s] mvout to a clean writable page stalls and resolves\n", name);

  uintptr_t output_pa = (uintptr_t)tlb_input_b;
  uintptr_t output_va = tlb_page_alias(TLB_ALIAS_BASE_4K, output_pa);

  tlb_zero_tables();
  for (int gigabyte = 0; gigabyte < 4; ++gigabyte)
    tlb_root[gigabyte] =
        tlb_leaf_pte((uintptr_t)gigabyte << 30, TLB_PTE_RWXAD | TLB_PTE_U);
  tlb_map_4k(output_va, output_pa);
  leaf = &tlb_l0[tlb_vpn0(output_va)];
  *leaf =
      tlb_leaf_pte(output_pa, TLB_PTE_R | TLB_PTE_W | TLB_PTE_A | TLB_PTE_U);
  init_u8_random_matrix(tlb_input, TLB_DIM, TLB_DIM, 211);
  clear_u8_matrix(tlb_input_b, TLB_DIM, TLB_DIM);
  asm volatile("csrw mtvec, %0" ::"r"(handler));
  asm volatile("csrs mie, %0" ::"r"(MIE_ACC_FAULT));
  tlb_enable_sv39();
  asm volatile("csrs mstatus, %0" ::"r"(MSTATUS_SUM | MSTATUS_MIE));

  uint32_t bank_id = 0;
  bb_mem_alloc(bank_id, 1, 1);
  bb_mvin((uintptr_t)tlb_input, bank_id, TLB_DIM, 1);
  bb_mvout(output_va, bank_id, TLB_DIM, 1);
  int passed = compare_u8_matrices(tlb_input_b, tlb_input, TLB_DIM, TLB_DIM);

  asm volatile("csrc mstatus, %0" ::"r"(MSTATUS_MIE));
  if (faults != 1 || cause_seen != CAUSE_ACC_FAULT ||
      !(fault_seen & ACCFAULT_STALLED) || !(fault_seen & ACCFAULT_STORE) ||
      (fault_seen & ACCFAULT_ADDRESS) != (uint64_t)output_va) {
    printf("[%s] %d faults, mcause 0x%lx, accfault 0x%lx; expected one "
           "store fault at 0x%lx\n",
           name, faults, (unsigned long)cause_seen, (unsigned long)fault_seen,
           (unsigned long)output_va);
    passed = 0;
  }
  return tlb_finish(name, passed);
}
