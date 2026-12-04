#include "cubeOps.h"

#include "Conversion/Buckyball.h"
#include "Target/TargetRegistry.h"

using namespace mlir;
using namespace ::buddy::cube_ball;
using mlir::buddy::bankFields;
using mlir::buddy::constantI64;
using mlir::buddy::emitInstruction;
using mlir::buddy::field;

#include "cubeDialect.cpp.inc"

#define GET_OP_CLASSES
#include "cubeOps.cpp.inc"

void CubeBallDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "cubeOps.cpp.inc"
      >();
}

namespace {
[[maybe_unused]] const bool registered =
    (mlir::buddy::addBallDialect(
         [](DialectRegistry &registry) { registry.insert<CubeBallDialect>(); }),
     true);

bool validBank(uint64_t bank, uint64_t maxField) {
  return bank <= maxField &&
         bank <= uint64_t(target::getTarget().privateBankMax);
}

bool validGroup(uint64_t group) {
  return group <= 255 && group < uint64_t(target::getTarget().bankNum);
}

bool validWindow(uint64_t row, uint64_t rows) {
  uint64_t depth = target::getTarget().bankDepth;
  return target::getTarget().bankWidthBits == 128 && row <= 65535 &&
         row < depth && rows <= depth - row;
}

void emitCube(OpBuilder &builder, Location loc, StringRef mnemonic,
              uint64_t rs1, uint64_t rs2) {
  emitInstruction(builder, loc, target::getFunct7(mnemonic),
                  constantI64(builder, loc, rs1),
                  constantI64(builder, loc, rs2));
}
} // namespace

SmallVector<Value, 2> BankClearPEOp::getSourceBanks() { return {}; }
Value BankClearPEOp::getDestinationBank() { return {}; }
bool BankClearPEOp::readsDestination() { return false; }
Operation *BankClearPEOp::buildPhysical(OpBuilder &builder, ArrayRef<int64_t>,
                                        int64_t) {
  return ClearPEOp::create(builder, getLoc());
}

SmallVector<Value, 2> BankLoadPEOp::getSourceBanks() { return {getInput()}; }
Value BankLoadPEOp::getDestinationBank() { return {}; }
bool BankLoadPEOp::readsDestination() { return false; }
Operation *BankLoadPEOp::buildPhysical(OpBuilder &builder,
                                       ArrayRef<int64_t> sources, int64_t) {
  return LoadPEOp::create(builder, getLoc(), sources[0], getGroup(), getRow());
}

SmallVector<Value, 2> BankMXMMOp::getSourceBanks() { return {getA(), getB()}; }
Value BankMXMMOp::getDestinationBank() { return getOutput(); }
bool BankMXMMOp::readsDestination() { return true; }
Operation *BankMXMMOp::buildPhysical(OpBuilder &builder,
                                     ArrayRef<int64_t> sources,
                                     int64_t destination) {
  return MXMMOp::create(builder, getLoc(), sources[0], sources[1], destination,
                        getBlocks(), getGroup(), getRow(), getFp4(),
                        getAppendQ());
}

SmallVector<Value, 2> BankQuantizeOp::getSourceBanks() { return {}; }
Value BankQuantizeOp::getDestinationBank() { return getOutput(); }
bool BankQuantizeOp::readsDestination() { return true; }
Operation *BankQuantizeOp::buildPhysical(OpBuilder &builder, ArrayRef<int64_t>,
                                         int64_t destination) {
  return QuantizeOp::create(builder, getLoc(), destination, getElementGroup(),
                            getElementRow(), getScaleGroup(), getScaleRow(),
                            getFp4());
}

SmallVector<int64_t, 2> ClearPEOp::getSourceBanks() { return {}; }
int64_t ClearPEOp::getDestinationBank() { return 0; }
LogicalResult ClearPEOp::lowerToInstructions(OpBuilder &builder) {
  emitCube(builder, getLoc(), "CLEAR_PE", 0, 0);
  return success();
}

SmallVector<int64_t, 2> LoadPEOp::getSourceBanks() {
  return {int64_t(getInput())};
}
int64_t LoadPEOp::getDestinationBank() { return 0; }
LogicalResult LoadPEOp::lowerToInstructions(OpBuilder &builder) {
  if (!validBank(getInput(), 1023) || !validGroup(getGroup()) ||
      !validWindow(getRow(), 2))
    return emitOpError(
        "source bank, group or row window exceeds Cube geometry");
  uint64_t rs1 = bankFields(getSourceBanks(), 0, false, 0);
  uint64_t rs2 = field(getRow(), 0, 15) | field(getGroup(), 16, 23);
  emitCube(builder, getLoc(), "LOAD_PE", rs1, rs2);
  return success();
}

SmallVector<int64_t, 2> MXMMOp::getSourceBanks() {
  return {int64_t(getA()), int64_t(getB())};
}
int64_t MXMMOp::getDestinationBank() { return getOutput(); }
LogicalResult MXMMOp::lowerToInstructions(OpBuilder &builder) {
  uint64_t a = getA(), b = getB(), d = getOutput(), blocks = getBlocks();
  if (!validBank(a, 1023) || !validBank(b, 1023) || !validBank(d, 511) ||
      a == b || a == d || b == d)
    return emitOpError("requires three distinct, encodable banks");
  if (!validGroup(getGroup()) || !validWindow(getRow(), 2))
    return emitOpError("destination group or row window exceeds Cube geometry");
  if (!blocks || blocks >= (1ULL << 33) || (getFp4() && blocks % 2) ||
      !validWindow(0, getFp4() ? blocks / 2 : blocks))
    return emitOpError(
        "block count exceeds Cube geometry or is not paired in FP4");

  uint64_t rs1 = bankFields(getSourceBanks(), d, false, blocks) | (1ULL << 63);
  uint64_t rs2 = field(getRow(), 0, 15) | field(getGroup(), 16, 23) |
                 field(getFp4(), 24, 24) | field(getAppendQ(), 25, 25);
  emitCube(builder, getLoc(), "MXMM", rs1, rs2);
  return success();
}

SmallVector<int64_t, 2> QuantizeOp::getSourceBanks() { return {}; }
int64_t QuantizeOp::getDestinationBank() { return getOutput(); }
LogicalResult QuantizeOp::lowerToInstructions(OpBuilder &builder) {
  if (!validBank(getOutput(), 511) || !validGroup(getElementGroup()) ||
      !validGroup(getScaleGroup()) || getElementGroup() == getScaleGroup())
    return emitOpError("requires an encodable bank and distinct output groups");
  if (!validWindow(getElementRow(), getFp4() ? 4 : 8) ||
      !validWindow(getScaleRow(), 1))
    return emitOpError("output row window exceeds Cube geometry");

  uint64_t rs1 = bankFields({}, getOutput(), false, 0) | (1ULL << 63);
  uint64_t rs2 = field(getElementRow(), 0, 15) | field(getScaleRow(), 16, 31) |
                 field(getElementGroup(), 32, 39) |
                 field(getScaleGroup(), 40, 47) | field(getFp4(), 48, 48);
  emitCube(builder, getLoc(), "QUANTIZE", rs1, rs2);
  return success();
}
