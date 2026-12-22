add_buckyball_ctests(
  smatmul_bias_accumulate_test.c
  smatmul_1x16x64_test.c
  smatmul_8x16_test.c
  smatmul_16x16_test.c
  smatmul_16x16x32_test.c
  smatmul_nondefault_banks_test.c
)

if(BUCKYBALL_WORKLOAD_CHIP STREQUAL "pebble")
  add_buckyball_ctests(smatmul_8x8_test.c)
endif()
