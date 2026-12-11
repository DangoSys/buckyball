#ifndef CUBE_OPS
#define CUBE_OPS

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "Acc/BankInterfaces.td"

def CubeBall_Dialect : Dialect {
  let name = "cube_ball";
  let cppNamespace = "::buddy::cube_ball";
  let summary = "Cube Ball operations";
}

def CubeStateResource : Resource<"::buddy::cube_ball::CubeState">;

class CubeOp<string mnemonic, Trait bankInterface, list<MemoryEffect> bankEffects>
    : Op<CubeBall_Dialect, mnemonic,
         [bankInterface, MemoryEffects<!listconcat(
           [MemRead<CubeStateResource>, MemWrite<CubeStateResource>],
           bankEffects)>]>;

def BankClearPEOp : CubeOp<"bank_clear_pe",
    DeclareOpInterfaceMethods<BankSSALowering>, []> {
  let assemblyFormat = "attr-dict";
}

def ClearPEOp : CubeOp<"clear_pe",
    DeclareOpInterfaceMethods<PhysicalBankAssignment>, []> {
  let assemblyFormat = "attr-dict";
}

def BankLoadPEOp : CubeOp<"bank_load_pe",
    DeclareOpInterfaceMethods<BankSSALowering>, [MemRead]> {
  let arguments = (ins I64:$input, I64Attr:$group, I64Attr:$row);
  let assemblyFormat = "$input prop-dict attr-dict";
}

def LoadPEOp : CubeOp<"load_pe",
    DeclareOpInterfaceMethods<PhysicalBankAssignment>, [MemRead]> {
  let arguments = (ins I64Attr:$input, I64Attr:$group, I64Attr:$row);
  let assemblyFormat = "prop-dict attr-dict";
}

// Each MXMM input bank includes the eight element groups and the scale group.
def BankMXMMOp : CubeOp<"bank_mxmm",
    DeclareOpInterfaceMethods<BankSSALowering>, [MemRead, MemWrite]> {
  let arguments = (ins I64:$a, I64:$b, I64:$output, I64Attr:$blocks,
                       I64Attr:$group, I64Attr:$row, BoolAttr:$fp4,
                       BoolAttr:$append_q);
  let results = (outs I64:$outputOut);
  let assemblyFormat = "$a `,` $b `->` $output prop-dict attr-dict";
}

def MXMMOp : CubeOp<"mxmm",
    DeclareOpInterfaceMethods<PhysicalBankAssignment>, [MemRead, MemWrite]> {
  let arguments = (ins I64Attr:$a, I64Attr:$b, I64Attr:$output,
                       I64Attr:$blocks, I64Attr:$group, I64Attr:$row,
                       BoolAttr:$fp4, BoolAttr:$append_q);
  let assemblyFormat = "prop-dict attr-dict";
}

def BankQuantizeOp : CubeOp<"bank_quantize",
    DeclareOpInterfaceMethods<BankSSALowering>, [MemRead, MemWrite]> {
  let arguments = (ins I64:$output, I64Attr:$element_group,
                       I64Attr:$element_row, I64Attr:$scale_group,
                       I64Attr:$scale_row, BoolAttr:$fp4);
  let results = (outs I64:$outputOut);
  let assemblyFormat = "$output prop-dict attr-dict";
}

def QuantizeOp : CubeOp<"quantize",
    DeclareOpInterfaceMethods<PhysicalBankAssignment>, [MemRead, MemWrite]> {
  let arguments = (ins I64Attr:$output, I64Attr:$element_group,
                       I64Attr:$element_row, I64Attr:$scale_group,
                       I64Attr:$scale_row, BoolAttr:$fp4);
  let assemblyFormat = "prop-dict attr-dict";
}

#endif
