// RUN: qtx-opt %s | FileCheck %s
// RUN: qtx-opt %s | qtx-opt | FileCheck %s
// RUN: qtx-opt %s > %t.first
// RUN: qtx-opt %t.first > %t.second
// RUN: diff %t.first %t.second

// Checks that the custom assembly format of every operation round-trips and
// that quantized types are printed with their full `!qtx.qtensor` prefix.
// The second RUN line re-parses the first output, which would fail if any
// printed type or attribute were missing its dialect prefix.

// CHECK-LABEL: func.func @types(
func.func @types(%f: tensor<2x4xf32>,
                 %q: !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>,
                 %a: !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>,
                 %m: !qtx.qtensor<4x8xsi8, 0.5 : f32, 0 : i32>,
                 %n: !qtx.qtensor<8x2xsi8, 0.25 : f32, 0 : i32>) {
  // An explicit non-default rounding mode is preserved in the attribute
  // dictionary, while the default is elided.
  // CHECK: qtx.quantize %arg0 {round = #qtx.round<toward_zero>} : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
  %0 = qtx.quantize %f {round = #qtx.round<toward_zero>} : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>
  // CHECK: qtx.quantize %arg0 : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
  %1 = qtx.quantize %f : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>
  // CHECK: qtx.dequantize %arg1 : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32> -> tensor<2x4xf32>
  %2 = qtx.dequantize %q : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> tensor<2x4xf32>
  // CHECK: qtx.constant dense<{{\[\[}}1, 2, 3, 4], [5, 6, 7, 8]]> : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
  %3 = qtx.constant dense<[[1, 2, 3, 4], [5, 6, 7, 8]]> : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>
  // A scalar literal is a splat, and the zero dimensional type has no
  // dimensions in its shape.
  // CHECK: qtx.constant dense<-3> : !qtx.qtensor<si8, 2.500000e-01 : f32, 0 : i32>
  %4 = qtx.constant dense<-3> : !qtx.qtensor<si8, 0.25 : f32, 0 : i32>
  // CHECK: qtx.add %arg2, %arg2 : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>, !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32> -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
  %5 = qtx.add %a, %a : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>, !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>
  // Requantization may change the storage element type and the parameters.
  // CHECK: qtx.requantize %arg1 {round = #qtx.round<toward_zero>} : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32> -> !qtx.qtensor<2x4xi16, 2.000000e+00 : f32, -3 : i32>
  %6 = qtx.requantize %q {round = #qtx.round<toward_zero>} : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> !qtx.qtensor<2x4xi16, 2.0 : f32, -3 : i32>
  // CHECK: qtx.matmul %arg3, %arg4 : !qtx.qtensor<4x8xsi8, 5.000000e-01 : f32, 0 : i32>, !qtx.qtensor<8x2xsi8, 2.500000e-01 : f32, 0 : i32> -> !qtx.qtensor<4x2xsi8, 1.250000e-01 : f32, 0 : i32>
  %7 = qtx.matmul %m, %n : !qtx.qtensor<4x8xsi8, 0.5 : f32, 0 : i32>, !qtx.qtensor<8x2xsi8, 0.25 : f32, 0 : i32> -> !qtx.qtensor<4x2xsi8, 0.125 : f32, 0 : i32>
  return
}

// Empty tensors round-trip through the special `dense<>` literal syntax.
// CHECK-LABEL: func.func @empty() -> !qtx.qtensor<0xsi8, 5.000000e-01 : f32, 0 : i32>
// CHECK: qtx.constant dense<> : !qtx.qtensor<0xsi8, 5.000000e-01 : f32, 0 : i32>
func.func @empty() -> !qtx.qtensor<0xsi8, 0.5 : f32, 0 : i32> {
  %0 = qtx.constant dense<> : !qtx.qtensor<0xsi8, 0.5 : f32, 0 : i32>
  return %0 : !qtx.qtensor<0xsi8, 0.5 : f32, 0 : i32>
}

// The matmul result type may be omitted; the parser infers it.
// CHECK-LABEL: func.func @matmul_inferred(%arg0: !qtx.qtensor<4x8xsi8, 5.000000e-01 : f32, 0 : i32>, %arg1: !qtx.qtensor<8x2xsi8, 2.500000e-01 : f32, 0 : i32>) {
// CHECK: qtx.matmul %arg0, %arg1 : !qtx.qtensor<4x8xsi8, 5.000000e-01 : f32, 0 : i32>, !qtx.qtensor<8x2xsi8, 2.500000e-01 : f32, 0 : i32> -> !qtx.qtensor<4x2xsi8, 1.250000e-01 : f32, 0 : i32>
func.func @matmul_inferred(%m: !qtx.qtensor<4x8xsi8, 0.5 : f32, 0 : i32>,
                           %n: !qtx.qtensor<8x2xsi8, 0.25 : f32, 0 : i32>) {
  %0 = qtx.matmul %m, %n : !qtx.qtensor<4x8xsi8, 0.5 : f32, 0 : i32>, !qtx.qtensor<8x2xsi8, 0.25 : f32, 0 : i32>
  return
}
