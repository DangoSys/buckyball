add_cube_lowering_check(ball
  "${CMAKE_CURRENT_SOURCE_DIR}/cube_instruction_fields.mlir"
  CHECK "builtin.module(canonicalize,lower-acc)")
