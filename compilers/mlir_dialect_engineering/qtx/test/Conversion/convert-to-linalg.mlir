// RUN: qtx-opt -convert-qtx-to-linalg %s | FileCheck %s --implicit-check-not=qtx.
// RUN: qtx-opt -convert-qtx-to-linalg %s | qtx-opt > /dev/null

// Checks that every qtx operation is lowered to linalg/arith and that the
// resulting IR is accepted by the verifier on a second parse.

// CHECK-LABEL: func.func @quantize_dequantize(%arg0: tensor<2x2xf32>) -> tensor<2x2xf32>
func.func @quantize_dequantize(%f: tensor<2x2xf32>) -> tensor<2x2xf32> {
  // CHECK: tensor.empty() : tensor<2x2xi8>
  // CHECK: linalg.generic {{.*}} ins(%arg0 : tensor<2x2xf32>) outs(%{{.*}} : tensor<2x2xi8>)
  // CHECK: ^bb0(%in: f32, %out: i8):
  // CHECK: arith.extf %in : f32 to f64
  // CHECK: arith.divf
  // CHECK: arith.fptosi
  // CHECK: arith.trunci {{.*}} : i32 to i8
  %q = qtx.quantize %f {round = #qtx.round<nearest_even>} : tensor<2x2xf32> -> !qtx.qtensor<2x2xsi8, 0.5 : f32, -3 : i32>
  // CHECK: linalg.generic {{.*}} ins(%{{.*}} : tensor<2x2xi8>) outs(%{{.*}} : tensor<2x2xf32>)
  // CHECK: arith.extsi %in : i8 to i32
  // CHECK: arith.subi
  // CHECK: arith.sitofp
  // CHECK: arith.mulf
  // CHECK: arith.truncf {{.*}} : f64 to f32
  %d = qtx.dequantize %q : !qtx.qtensor<2x2xsi8, 0.5 : f32, -3 : i32> -> tensor<2x2xf32>
  return %d : tensor<2x2xf32>
}

// CHECK-LABEL: func.func @add_and_requantize(%arg0: tensor<2x2xi8>, %arg1: tensor<2x2xi8>) -> tensor<2x2xi16>
func.func @add_and_requantize(%a: !qtx.qtensor<2x2xsi8, 0.5 : f32, -3 : i32>,
                              %b: !qtx.qtensor<2x2xsi8, 0.5 : f32, -3 : i32>) -> !qtx.qtensor<2x2xi16, 0.25 : f32, -5 : i32> {
  // CHECK: arith.constant dense<{{\[\[}}1, 2], [3, 4]]> : tensor<2x2xi8>
  %c = qtx.constant dense<[[1, 2], [3, 4]]> : !qtx.qtensor<2x2xsi8, 0.5 : f32, -3 : i32>
  // The stored-domain addition wraps; it is a plain `arith.addi`.
  // CHECK: arith.addi %in, %in_0 : i8
  %s = qtx.add %a, %c : !qtx.qtensor<2x2xsi8, 0.5 : f32, -3 : i32>, !qtx.qtensor<2x2xsi8, 0.5 : f32, -3 : i32> -> !qtx.qtensor<2x2xsi8, 0.5 : f32, -3 : i32>
  // Requantization goes through `f64` and truncates to the destination storage
  // type.
  // CHECK: arith.sitofp
  // CHECK: arith.divf
  // CHECK: arith.trunci {{.*}} : i32 to i16
  %r = qtx.requantize %s {round = #qtx.round<toward_zero>} : !qtx.qtensor<2x2xsi8, 0.5 : f32, -3 : i32> -> !qtx.qtensor<2x2xi16, 0.25 : f32, -5 : i32>
  return %r : !qtx.qtensor<2x2xi16, 0.25 : f32, -5 : i32>
}

// `qtx.matmul` accumulates in `i32` and saturates back to the storage type.
// CHECK-LABEL: func.func @matmul(%arg0: tensor<2x4xi8>, %arg1: tensor<4x3xi8>) -> tensor<2x3xi8>
func.func @matmul(%a: !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>,
                  %b: !qtx.qtensor<4x3xsi8, 0.25 : f32, 0 : i32>) -> !qtx.qtensor<2x3xsi8, 0.125 : f32, 0 : i32> {
  // Both operands are extended to i32 according to their storage signedness,
  // then the contraction accumulates in i32.
  // CHECK: arith.extsi %in : i8 to i32
  // CHECK: tensor.empty() : tensor<2x3xi32>
  // CHECK: arith.constant 0 : i32
  // CHECK: linalg.fill ins(%{{.*}} : i32) outs(%{{.*}} : tensor<2x3xi32>)
  // CHECK: linalg.matmul ins(%{{.*}}, %{{.*}} : tensor<2x4xi32>, tensor<4x3xi32>) outs(%{{.*}} : tensor<2x3xi32>) -> tensor<2x3xi32>
  // CHECK: arith.maxsi
  // CHECK: arith.minsi
  // CHECK: arith.trunci {{.*}} : i32 to i8
  %c = qtx.matmul %a, %b : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>, !qtx.qtensor<4x3xsi8, 0.25 : f32, 0 : i32> -> !qtx.qtensor<2x3xsi8, 0.125 : f32, 0 : i32>
  return %c : !qtx.qtensor<2x3xsi8, 0.125 : f32, 0 : i32>
}

// Unsigned storage is extended and saturated with the unsigned variants.
// CHECK-LABEL: func.func @matmul_unsigned(%arg0: tensor<2x4xi8>, %arg1: tensor<4x3xi8>) -> tensor<2x3xi8>
func.func @matmul_unsigned(%a: !qtx.qtensor<2x4xui8, 0.5 : f32, 0 : i32>,
                           %b: !qtx.qtensor<4x3xui8, 0.25 : f32, 0 : i32>) -> !qtx.qtensor<2x3xui8, 0.125 : f32, 0 : i32> {
  // CHECK: arith.extui %in : i8 to i32
  // CHECK: arith.maxui
  // CHECK: arith.minui
  // CHECK: arith.trunci {{.*}} : i32 to i8
  %c = qtx.matmul %a, %b : !qtx.qtensor<2x4xui8, 0.5 : f32, 0 : i32>, !qtx.qtensor<4x3xui8, 0.25 : f32, 0 : i32> -> !qtx.qtensor<2x3xui8, 0.125 : f32, 0 : i32>
  return %c : !qtx.qtensor<2x3xui8, 0.125 : f32, 0 : i32>
}
