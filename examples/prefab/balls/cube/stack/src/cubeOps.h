#ifndef CUBE_OPS_H
#define CUBE_OPS_H

#include "Acc/BankInterfaces.h"

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "cubeDialect.h.inc"

namespace buddy::cube_ball {
struct CubeState : mlir::SideEffects::Resource::Base<CubeState> {
  llvm::StringRef getName() const final { return "CubeState"; }
};
} // namespace buddy::cube_ball

#define GET_OP_CLASSES
#include "cubeOps.h.inc"

#endif
