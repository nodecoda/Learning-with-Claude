// RUN: qtx-opt -split-input-file -verify-diagnostics %s

//===----------------------------------------------------------------------===//
// qtensor type verification.
//===----------------------------------------------------------------------===//

// expected-error @+1 {{scale must be finite and strictly positive, got 0.000000e+00}}
func.func @scale_zero(%a: !qtx.qtensor<2x2xsi8, 0.0 : f32, 0 : i32>) {}

// -----

// expected-error @+1 {{scale must be finite and strictly positive, got -5.000000e-01}}
func.func @scale_negative(%a: !qtx.qtensor<2x2xsi8, -0.5 : f32, 0 : i32>) {}

// -----

// expected-error @+1 {{scale must be finite and strictly positive, got nan}}
func.func @scale_nan(%a: !qtx.qtensor<2x2xsi8, 0x7FC00000 : f32, 0 : i32>) {}

// -----

// expected-error @+1 {{scale must be finite and strictly positive, got INF}}
func.func @scale_inf(%a: !qtx.qtensor<2x2xsi8, 0x7F800000 : f32, 0 : i32>) {}

// -----

// expected-error @+1 {{zero point 200 is out of range for storage type 'si8' (expected [-128, 127])}}
func.func @zp_signed(%a: !qtx.qtensor<2x2xsi8, 0.5 : f32, 200 : i32>) {}

// -----

// expected-error @+1 {{zero point 256 is out of range for storage type 'ui8' (expected [0, 255])}}
func.func @zp_unsigned(%a: !qtx.qtensor<2x2xui8, 0.5 : f32, 256 : i32>) {}

// -----

// expected-error @+1 {{expected static shape}}
func.func @dynamic_shape(%a: !qtx.qtensor<?x2xsi8, 0.5 : f32, 0 : i32>) {}

// -----

// expected-error @+1 {{storage element type must be an integer type, got 'f16'}}
func.func @float_storage(%a: !qtx.qtensor<2x2xf16, 0.5 : f32, 0 : i32>) {}

// -----

// expected-error @+1 {{storage element type must be an 8-, 16- or 32-bit integer type, got 'i64'}}
func.func @wide_storage(%a: !qtx.qtensor<2x2xi64, 0.5 : f32, 0 : i32>) {}

//===----------------------------------------------------------------------===//
// Operation verification.
//===----------------------------------------------------------------------===//

// -----

func.func @quantize_shape(%f: tensor<2x4xf32>) {
  // expected-error @+1 {{'qtx.quantize' op input shape 2, 4 does not match the result shape 2, 2}}
  %0 = qtx.quantize %f : tensor<2x4xf32> -> !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>
  return
}

// -----

func.func @quantize_element_type(%f: tensor<2x2xf64>) {
  // expected-error @+1 {{'qtx.quantize' op operand #0 must be tensor of 32-bit float values}}
  %0 = qtx.quantize %f : tensor<2x2xf64> -> !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>
  return
}

// -----

func.func @dequantize_shape(%q: !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>) {
  // expected-error @+1 {{'qtx.dequantize' op result shape 2, 2 does not match the operand shape 2, 4}}
  %0 = qtx.dequantize %q : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> tensor<2x2xf32>
  return
}

// -----

func.func @add_mismatch(%a: !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>,
                        %b: !qtx.qtensor<2x2xsi8, 0.25 : f32, 0 : i32>) {
  // expected-error @+1 {{'qtx.add' op expected the operand and result types to be identical}}
  %0 = qtx.add %a, %b : !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>, !qtx.qtensor<2x2xsi8, 0.25 : f32, 0 : i32> -> !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>
  return
}

// -----

func.func @constant_out_of_range() {
  // expected-error @+1 {{value is not a dense integer literal matching the result type and storage range}}
  %0 = qtx.constant dense<[[1, 200], [3, 4]]> : !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>
  return
}

// -----

func.func @constant_shape() {
  // expected-error @+1 {{value is not a dense integer literal matching the result type and storage range}}
  %0 = qtx.constant dense<[1, 2, 3]> : !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>
  return
}

// -----

func.func @requantize_shape(%q: !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>) {
  // expected-error @+1 {{'qtx.requantize' op operand shape 2, 4 does not match the result shape 2, 2}}
  %0 = qtx.requantize %q : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> !qtx.qtensor<2x2xsi8, 0.25 : f32, 0 : i32>
  return
}

// -----

func.func @matmul_dimension(%a: !qtx.qtensor<4x8xsi8, 0.5 : f32, 0 : i32>,
                            %b: !qtx.qtensor<7x2xsi8, 0.25 : f32, 0 : i32>) {
  // expected-error @+1 {{'qtx.matmul' op lhs inner dimension 8 does not match rhs outer dimension 7}}
  %0 = qtx.matmul %a, %b : !qtx.qtensor<4x8xsi8, 0.5 : f32, 0 : i32>, !qtx.qtensor<7x2xsi8, 0.25 : f32, 0 : i32> -> !qtx.qtensor<4x2xsi8, 0.125 : f32, 0 : i32>
  return
}

// -----

func.func @matmul_operand_zp(%a: !qtx.qtensor<4x8xsi8, 0.5 : f32, 1 : i32>,
                             %b: !qtx.qtensor<8x2xsi8, 0.25 : f32, 0 : i32>) {
  // expected-error @+1 {{only symmetric quantization is supported: operand zero points must be zero}}
  %0 = qtx.matmul %a, %b : !qtx.qtensor<4x8xsi8, 0.5 : f32, 1 : i32>, !qtx.qtensor<8x2xsi8, 0.25 : f32, 0 : i32> -> !qtx.qtensor<4x2xsi8, 0.125 : f32, 0 : i32>
  return
}

// -----

func.func @matmul_result_zp(%a: !qtx.qtensor<4x8xsi8, 0.5 : f32, 0 : i32>,
                            %b: !qtx.qtensor<8x2xsi8, 0.25 : f32, 0 : i32>) {
  // expected-error @+1 {{only symmetric quantization is supported: result zero point must be zero}}
  %0 = qtx.matmul %a, %b : !qtx.qtensor<4x8xsi8, 0.5 : f32, 0 : i32>, !qtx.qtensor<8x2xsi8, 0.25 : f32, 0 : i32> -> !qtx.qtensor<4x2xsi8, 0.125 : f32, 2 : i32>
  return
}

// -----

func.func @matmul_scale(%a: !qtx.qtensor<4x8xsi8, 0.5 : f32, 0 : i32>,
                        %b: !qtx.qtensor<8x2xsi8, 0.25 : f32, 0 : i32>) {
  // expected-error @+1 {{'qtx.matmul' op result scale 5.000000e-01 does not match the product of the operand scales 1.250000e-01}}
  %0 = qtx.matmul %a, %b : !qtx.qtensor<4x8xsi8, 0.5 : f32, 0 : i32>, !qtx.qtensor<8x2xsi8, 0.25 : f32, 0 : i32> -> !qtx.qtensor<4x2xsi8, 0.5 : f32, 0 : i32>
  return
}

// -----

func.func @matmul_storage(%a: !qtx.qtensor<4x8xsi8, 0.5 : f32, 0 : i32>,
                          %b: !qtx.qtensor<8x2xsi8, 0.25 : f32, 0 : i32>) {
  // expected-error @+1 {{'qtx.matmul' op result storage type 'si16' does not match the lhs storage type 'si8'}}
  %0 = qtx.matmul %a, %b : !qtx.qtensor<4x8xsi8, 0.5 : f32, 0 : i32>, !qtx.qtensor<8x2xsi8, 0.25 : f32, 0 : i32> -> !qtx.qtensor<4x2xsi16, 0.125 : f32, 0 : i32>
  return
}

// -----

func.func @matmul_rank(%a: !qtx.qtensor<4x2x8xsi8, 0.5 : f32, 0 : i32>,
                       %b: !qtx.qtensor<8x2xsi8, 0.25 : f32, 0 : i32>) {
  // expected-error @+1 {{'qtx.matmul' op only rank 2 tensors are supported, got ranks 3, 2 and 2}}
  %0 = qtx.matmul %a, %b : !qtx.qtensor<4x2x8xsi8, 0.5 : f32, 0 : i32>, !qtx.qtensor<8x2xsi8, 0.25 : f32, 0 : i32> -> !qtx.qtensor<4x2xsi8, 0.125 : f32, 0 : i32>
  return
}
