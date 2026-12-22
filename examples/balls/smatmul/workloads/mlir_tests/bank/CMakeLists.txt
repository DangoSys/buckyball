if(NOT DEFINED BUCKYBALL_MLIR_GROUP_TARGET)
  set(BUCKYBALL_MLIR_GROUP_TARGET balls-mlir-tests-build)
endif()
set(BUCKYBALL_MLIR_TEST_PREFIX bank)

buckyball_require_smatmul_bank_shape(${BUCKYBALL_MLIR_ACTIVE_TARGET})
add_buckyball_mlir_test(smatmul_bias_two_terms TARGET ${BUCKYBALL_MLIR_ACTIVE_TARGET})

file(STRINGS "${BUCKYBALL_ISA_DIR}/${BUCKYBALL_MLIR_ACTIVE_TARGET}/params.h"
  _native8 REGEX "^#define BLINK_WIDTH 64$")
if(_native8)
  # Direct memref lowering introduces copy loops and address arithmetic.
  add_buckyball_mlir_test(smatmul_native_8x8 TARGET ${BUCKYBALL_MLIR_ACTIVE_TARGET}
    PASSES
      -convert-linalg-to-loops -expand-strided-metadata -lower-affine
      ${BUCKYBALL_LOWER_BUCKYBALL}
      -convert-scf-to-cf -convert-cf-to-llvm -convert-arith-to-llvm
      -finalize-memref-to-llvm -convert-func-to-llvm -convert-arith-to-llvm
      -reconcile-unrealized-casts)
endif()
