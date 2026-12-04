find_program(CUBE_FILECHECK FileCheck HINTS "${DESIGN_MLIR}/../../../bin" REQUIRED)

function(add_cube_lowering_check NAME INPUT PREFIX PIPELINE)
  string(JOIN " " OPT ${DESIGN_TARGET_OPT_${MLIR_TEST_TARGET}})
  set(CHECK_TARGET "${MLIR_TEST_TARGET}-cube-${NAME}-check")
  add_custom_target(${CHECK_TARGET}
    COMMAND bash -o pipefail -c
      "${OPT} '${INPUT}' '--pass-pipeline=${PIPELINE}' | '${CUBE_FILECHECK}' '${INPUT}' --check-prefix=${PREFIX}"
    DEPENDS "${INPUT}" "${DESIGN_PB}" "${DESIGN_TARGET_PLUGIN_${MLIR_TEST_TARGET}}"
    VERBATIM)
  add_dependencies(balls-mlir-tests-build ${CHECK_TARGET})
endfunction()

add_subdirectory(bank)
add_subdirectory(ball)
