func.func private @check_result(memref<8x8xi32>) -> ()
func.func @main() -> i8 {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %eight = arith.constant 8 : index
  %ok = arith.constant 0 : i8
  %a = memref.alloc() : memref<8x8xi8>
  %b = memref.alloc() : memref<8x8xi8>
  %c = memref.alloc() : memref<8x8xi32>
  scf.for %i = %zero to %eight step %one {
    scf.for %j = %zero to %eight step %one {
      %diff = arith.subi %i, %j : index
      %sum = arith.addi %i, %j : index
      %x = arith.index_cast %diff : index to i8
      %y = arith.index_cast %sum : index to i8
      memref.store %x, %a[%i, %j] : memref<8x8xi8>
      memref.store %y, %b[%i, %j] : memref<8x8xi8>
    }
  }
  buckyball.smatmul_matmul %a %b %c : memref<8x8xi8> memref<8x8xi8> memref<8x8xi32>
  func.call @check_result(%c) : (memref<8x8xi32>) -> ()
  memref.dealloc %a : memref<8x8xi8>
  memref.dealloc %b : memref<8x8xi8>
  memref.dealloc %c : memref<8x8xi32>
  return %ok : i8
}
