// RUN: qtx-opt -canonicalize %s | FileCheck %s

// Checks the sound folds listed in the specification and, just as important,
// that the unsound `dequantize(quantize(x)) -> x` fold is not performed.

// `nearest_even` rounds ties to the even neighbor.
// CHECK-LABEL: func.func @round_nearest_even() -> tensor<6xf32> {
// CHECK: arith.constant dense<[-2.000000e+00, -2.000000e+00, 0.000000e+00, 0.000000e+00, 2.000000e+00, 2.000000e+00]> : tensor<6xf32>
// CHECK-NOT: qtx.
func.func @round_nearest_even() -> tensor<6xf32> {
  %f = arith.constant dense<[-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]> : tensor<6xf32>
  %q = qtx.quantize %f : tensor<6xf32> -> !qtx.qtensor<6xsi8, 1.0 : f32, 0 : i32>
  %d = qtx.dequantize %q : !qtx.qtensor<6xsi8, 1.0 : f32, 0 : i32> -> tensor<6xf32>
  return %d : tensor<6xf32>
}

// `toward_zero` truncates on ties.
// CHECK-LABEL: func.func @round_toward_zero() -> tensor<6xf32> {
// CHECK: arith.constant dense<[-2.000000e+00, -1.000000e+00, 0.000000e+00, 0.000000e+00, 1.000000e+00, 2.000000e+00]> : tensor<6xf32>
// CHECK-NOT: qtx.
func.func @round_toward_zero() -> tensor<6xf32> {
  %f = arith.constant dense<[-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]> : tensor<6xf32>
  %q = qtx.quantize %f {round = #qtx.round<toward_zero>} : tensor<6xf32> -> !qtx.qtensor<6xsi8, 1.0 : f32, 0 : i32>
  %d = qtx.dequantize %q : !qtx.qtensor<6xsi8, 1.0 : f32, 0 : i32> -> tensor<6xf32>
  return %d : tensor<6xf32>
}

// Quantization saturates at the storage bounds.
// CHECK-LABEL: func.func @saturate() -> tensor<2xf32> {
// CHECK: arith.constant dense<[1.270000e+02, -1.280000e+02]> : tensor<2xf32>
func.func @saturate() -> tensor<2xf32> {
  %f = arith.constant dense<[200.0, -200.0]> : tensor<2xf32>
  %q = qtx.quantize %f : tensor<2xf32> -> !qtx.qtensor<2xsi8, 1.0 : f32, 0 : i32>
  %d = qtx.dequantize %q : !qtx.qtensor<2xsi8, 1.0 : f32, 0 : i32> -> tensor<2xf32>
  return %d : tensor<2xf32>
}

// add(x, zero-point constant) -> x in both operand positions.
// CHECK-LABEL: func.func @add_zero
// CHECK-NOT: qtx.add
// CHECK: return %arg0
func.func @add_zero(%x: !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>) -> !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32> {
  %zero = qtx.constant dense<7> : !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>
  %a = qtx.add %zero, %x : !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>, !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32> -> !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>
  %b = qtx.add %a, %zero : !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>, !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32> -> !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>
  return %b : !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>
}

// Requantizing to the same parameters is the identity.
// CHECK-LABEL: func.func @requantize_same
// CHECK-NOT: qtx.requantize
// CHECK: return %arg0
func.func @requantize_same(%x: !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32>) -> !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32> {
  %r = qtx.requantize %x {round = #qtx.round<toward_zero>} : !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32> -> !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32>
  return %r : !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32>
}

// A zero contraction dimension produces a tensor full of the zero point.
// CHECK-LABEL: func.func @matmul_zero_k
// CHECK-NOT: qtx.matmul
// CHECK: qtx.constant dense<0> : !qtx.qtensor<2x3xsi8, 1.250000e-01 : f32, 0 : i32>
func.func @matmul_zero_k(%a: !qtx.qtensor<2x0xsi8, 0.5 : f32, 0 : i32>,
                         %b: !qtx.qtensor<0x3xsi8, 0.25 : f32, 0 : i32>) -> !qtx.qtensor<2x3xsi8, 0.125 : f32, 0 : i32> {
  %c = qtx.matmul %a, %b : !qtx.qtensor<2x0xsi8, 0.5 : f32, 0 : i32>, !qtx.qtensor<0x3xsi8, 0.25 : f32, 0 : i32> -> !qtx.qtensor<2x3xsi8, 0.125 : f32, 0 : i32>
  return %c : !qtx.qtensor<2x3xsi8, 0.125 : f32, 0 : i32>
}

// Negative control: quantize followed by dequantize is NOT the identity when
// the input is not a constant, because quantization loses information.
// CHECK-LABEL: func.func @no_unsound_fold
// CHECK: qtx.quantize
// CHECK: qtx.dequantize
func.func @no_unsound_fold(%f: tensor<2xf32>) -> tensor<2xf32> {
  %q = qtx.quantize %f : tensor<2xf32> -> !qtx.qtensor<2xsi8, 0.5 : f32, 0 : i32>
  %d = qtx.dequantize %q : !qtx.qtensor<2xsi8, 0.5 : f32, 0 : i32> -> tensor<2xf32>
  return %d : tensor<2xf32>
}
