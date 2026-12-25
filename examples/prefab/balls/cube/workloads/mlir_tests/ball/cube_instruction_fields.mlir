// CHECK-LABEL: func.func @cube_instruction_fields
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : i64
// CHECK-DAG: %[[LOAD_RS1:.*]] = arith.constant 5 : i64
// CHECK-DAG: %[[LOAD_RS2:.*]] = arith.constant 65539 : i64
// CHECK-DAG: %[[MXMM_RS1:.*]] = arith.constant -9223372034704144383 : i64
// CHECK-DAG: %[[MXMM_RS2:.*]] = arith.constant 50462727 : i64
// CHECK-DAG: %[[Q_RS1:.*]] = arith.constant -9223372036850581504 : i64
// CHECK-DAG: %[[Q_RS2:.*]] = arith.constant 283678295326725 : i64
// CHECK-DAG: %[[CLEAR:.*]] = llvm.mlir.constant([[CLEAR_FUNCT]] : i32) : i32
// CHECK-DAG: %[[LOAD:.*]] = llvm.mlir.constant([[LOAD_FUNCT]] : i32) : i32
// CHECK-DAG: %[[MXMM:.*]] = llvm.mlir.constant([[MXMM_FUNCT]] : i32) : i32
// CHECK-DAG: %[[Q:.*]] = llvm.mlir.constant([[QUANTIZE_FUNCT]] : i32) : i32
// CHECK: llvm.call_intrinsic "llvm.riscv.buckyball.custom"(%[[ZERO]], %[[ZERO]], %[[CLEAR]])
// CHECK-NEXT: llvm.call_intrinsic "llvm.riscv.buckyball.custom"(%[[LOAD_RS1]], %[[LOAD_RS2]], %[[LOAD]])
// CHECK-NEXT: llvm.call_intrinsic "llvm.riscv.buckyball.custom"(%[[MXMM_RS1]], %[[MXMM_RS2]], %[[MXMM]])
// CHECK-NEXT: llvm.call_intrinsic "llvm.riscv.buckyball.custom"(%[[Q_RS1]], %[[Q_RS2]], %[[Q]])
func.func @cube_instruction_fields() {
  cube_ball.clear_pe
  cube_ball.load_pe <{input = 5 : i64, group = 1 : i64, row = 3 : i64}>
  cube_ball.mxmm <{a = 1 : i64, b = 2 : i64, output = 3 : i64, blocks = 2 : i64, group = 2 : i64, row = 7 : i64, fp4 = true, append_q = true}>
  cube_ball.quantize <{output = 4 : i64, element_group = 1 : i64, element_row = 5 : i64, scale_group = 2 : i64, scale_row = 6 : i64, fp4 = true}>
  return
}
