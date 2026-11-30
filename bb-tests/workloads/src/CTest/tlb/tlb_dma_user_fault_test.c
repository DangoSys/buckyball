#include "tlb_common.h"
#include <stdlib.h>

// The DMA page faults of a user accelerator instruction are the hart's own
// page faults: a mvin from and a mvout to pages whose PTEs are not valid
// trap as a load (13) and a store (15) page fault with the virtual address
// in mtval, before any data moves. The handler only installs the PTE, with
// no sfence.vma: the DMA translates again when the hart returns to the
// process, and the copy completes.
//
// main runs in M without translation; the test body runs in U under Sv39,
// with identity user pages, and reports through ecall.
#define CAUSE_LOAD_PAGE_FAULT 13
#define CAUSE_STORE_PAGE_FAULT 15
#define CAUSE_USER_ECALL 8

static const char *name = "TLB DMA user fault";
static uintptr_t input_va, output_va;
static uint64_t *input_leaf, *output_leaf;
static volatile uint64_t causes[4], values[4];
static volatile int faults;
static volatile int copied;

static void user(void) {
  uint32_t bank_id = 0;
  bb_mem_alloc(bank_id, 1, 1);
  bb_mvin(input_va, bank_id, TLB_DIM, 1);
  bb_mvout(output_va, bank_id, TLB_DIM, 1);
  copied = compare_u8_matrices(tlb_input_b, tlb_input, TLB_DIM, TLB_DIM);
  asm volatile("ecall" ::: "memory");
  for (;;)
    ;
}

__attribute__((interrupt("machine"), aligned(4))) static void handler(void) {
  uint64_t cause, value;
  asm volatile("csrr %0, mcause" : "=r"(cause));
  asm volatile("csrr %0, mtval" : "=r"(value));
  if (cause == CAUSE_USER_ECALL) {
    int passed = copied && faults == 2 && causes[0] == CAUSE_LOAD_PAGE_FAULT &&
                 values[0] == input_va && causes[1] == CAUSE_STORE_PAGE_FAULT &&
                 values[1] == output_va;
    if (!passed)
      printf("[%s] copied %d, %d faults: %lu@0x%lx %lu@0x%lx\n", name, copied,
             faults, (unsigned long)causes[0], (unsigned long)values[0],
             (unsigned long)causes[1], (unsigned long)values[1]);
    printf("[%s] %s\n", name, passed ? "PASSED" : "FAILED");
    exit(!passed);
  }
  if (faults < 4) {
    causes[faults] = cause;
    values[faults] = value;
  }
  ++faults;
  if (value == input_va)
    *input_leaf =
        tlb_leaf_pte((uintptr_t)tlb_input, TLB_PTE_R | TLB_PTE_A | TLB_PTE_U);
  else if (value == output_va)
    *output_leaf =
        tlb_leaf_pte((uintptr_t)tlb_input_b,
                     TLB_PTE_R | TLB_PTE_W | TLB_PTE_A | TLB_PTE_D | TLB_PTE_U);
  else
    exit(1);
  asm volatile("fence rw, rw" ::: "memory");
}

int main(void) {
  tlb_select_hart();
  printf("[%s] user mvin/mvout to invalid pages trap and resume\n", name);

  input_va = tlb_page_alias(TLB_ALIAS_BASE_4K, (uintptr_t)tlb_input);
  output_va =
      tlb_page_alias(TLB_ALIAS_BASE_4K + TLB_PAGESIZE, (uintptr_t)tlb_input_b);

  tlb_zero_tables();
  for (int gigabyte = 0; gigabyte < 4; ++gigabyte)
    tlb_root[gigabyte] =
        tlb_leaf_pte((uintptr_t)gigabyte << 30, TLB_PTE_RWXAD | TLB_PTE_U);
  tlb_map_4k(input_va, (uintptr_t)tlb_input);
  tlb_map_4k(output_va, (uintptr_t)tlb_input_b);
  input_leaf = &tlb_l0[tlb_vpn0(input_va)];
  output_leaf = &tlb_l0[tlb_vpn0(output_va)];
  *input_leaf = 0;
  *output_leaf = 0;
  init_u8_random_matrix(tlb_input, TLB_DIM, TLB_DIM, 223);
  clear_u8_matrix(tlb_input_b, TLB_DIM, TLB_DIM);

  tlb_allow_all_pmp();
  uint64_t satp = (TLB_SATP_MODE_SV39 << 60) | ((uint64_t)tlb_root >> 12);
  asm volatile("csrw satp, %0\n\tsfence.vma" ::"r"(satp) : "memory");
  asm volatile("csrw mtvec, %0" ::"r"(handler));
  asm volatile("csrc mstatus, %0" ::"r"(TLB_MSTATUS_MPP));
  asm volatile("csrw mepc, %0\n\tmret" ::"r"(user) : "memory");
  return 1;
}
