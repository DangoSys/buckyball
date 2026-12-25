set(MLIR_TEST_PREFIX bank)
math(EXPR CUBE_SCALE_ROWS "(${DESIGN_PROFILES_${MLIR_TEST_TARGET}_THREAD_MEM_BANK_ENTRIES} + 3) / 4")
add_mlir_test(cube_int8_scale_rows TARGET ${MLIR_TEST_TARGET})
add_custom_target(${DESIGN_NAME}-${MLIR_TEST_TARGET}-cube-bank-filecheck
  COMMAND ${DESIGN_TARGET_OPT_${MLIR_TEST_TARGET}} ${CMAKE_CURRENT_BINARY_DIR}/${MLIR_TEST_TARGET}-cube_int8_scale_rows.mlir
    -assign-physical-banks -o ${CMAKE_CURRENT_BINARY_DIR}/physical.mlir
  COMMAND ${DESIGN_MLIR}/../../../bin/FileCheck ${CMAKE_CURRENT_BINARY_DIR}/${MLIR_TEST_TARGET}-cube_int8_scale_rows.mlir
    --input-file=${CMAKE_CURRENT_BINARY_DIR}/physical.mlir
  DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${MLIR_TEST_TARGET}-cube_int8_scale_rows.mlir ${DESIGN_TARGET_PLUGIN_${MLIR_TEST_TARGET}} ${DESIGN_PB}
  VERBATIM)
add_dependencies(${DESIGN_NAME}-${MLIR_TEST_TARGET}-mlirtest-bank_cube_int8_scale_rows-baremetal-build
  ${DESIGN_NAME}-${MLIR_TEST_TARGET}-cube-bank-filecheck)
