func.func @tile(%lhs: tensor<256x1280xi16>, %rhs: tensor<1280x128xi8>) -> tensor<256x128xi16> {
  %c0 = arith.constant 0 : i32
  %sh = arith.constant 7 : i32
  %empty = tensor.empty() : tensor<256x128xi32>
  %o = tensor.empty() : tensor<256x128xi16>
  %fill = linalg.fill ins(%c0 : i32) outs(%empty : tensor<256x128xi32>) -> tensor<256x128xi32>
  %mm = linalg.matmul ins(%lhs, %rhs : tensor<256x1280xi16>, tensor<1280x128xi8>) outs(%fill : tensor<256x128xi32>) -> tensor<256x128xi32>
  %res = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%mm : tensor<256x128xi32>) outs(%o : tensor<256x128xi16>) {
    ^bb0(%in: i32, %out: i16):
      %s = arith.shrsi %in, %sh : i32
      %t = arith.trunci %s : i32 to i16
      linalg.yield %t : i16
  } -> tensor<256x128xi16>
  return %res : tensor<256x128xi16>
}
