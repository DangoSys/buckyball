set(MLIR_TEST_PREFIX bank)
if(NOT DEFINED MLIR_TEST_GROUP)
  set(MLIR_TEST_GROUP balls-mlir-tests-build)
endif()

math(EXPR CUBE_SCALE_ROWS "(${DESIGN_PROFILES_${MLIR_TEST_TARGET}_THREAD_MEM_BANK_ENTRIES} + 3) / 4")
add_mlir_test(cube_int8_scale_rows TARGET ${MLIR_TEST_TARGET})
add_cube_lowering_check(bank
  "${CMAKE_CURRENT_BINARY_DIR}/${MLIR_TEST_TARGET}-cube_int8_scale_rows.mlir"
  CHECK "builtin.module(func.func(assign-physical-banks))")
