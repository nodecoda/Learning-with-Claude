//===- QtxOps.td - Qtx dialect operations -------------------*- tablegen -*-===//
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef QTX_IR_QTXOPS_TD
#define QTX_IR_QTXOPS_TD

include "QtxDialect.td"
include "QtxTypes.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// qtx.constant
//===----------------------------------------------------------------------===//

def Qtx_ConstantOp : Qtx_Op<"constant", [Pure, ConstantLike]> {
  let summary = "A constant quantized tensor";
  let description = [{
    Produces a quantized tensor from a dense elements attribute. The attribute
    element type must match the storage element type of the result and its
    shape must match the result shape. Every stored value must be representable
    by the storage element type.

    Example:

    ```mlir
    %q = qtx.constant dense<[[1, 2], [3, 4]]>
        : !qtx.qtensor<2x2xsi8, 5.000000e-01 : f32, 0 : i32>
    ```

    The element type of the dense literal may be omitted; it is then inferred
    from the storage element type of the result.
  }];

  let arguments = (ins ElementsAttr:$value);
  let results = (outs Qtx_QTensorType:$result);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  // `ConstantLike` operations must be foldable; folding returns the stored
  // attribute unchanged (there is no algebraic simplification).
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// qtx.quantize
//===----------------------------------------------------------------------===//

def Qtx_QuantizeOp : Qtx_Op<"quantize", [Pure]> {
  let summary = "Quantize a floating point tensor";
  let description = [{
    Converts a statically shaped `f32` tensor to a quantized tensor with the
    quantization parameters carried by the result type. The result type must be
    spelled out explicitly since the quantization parameters are not part of
    the operand type.

    Each element is computed as `clamp(round(x / scale) + zero_point, min, max)`
    where the result saturates at the storage type bounds and `round` follows
    the `round` attribute (ties to even by default).

    Example:

    ```mlir
    %q = qtx.quantize %f {round = #qtx.round<nearest_even>}
        : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
    ```
  }];

  let arguments = (ins TensorOf<[F32]>:$input, Qtx_DefaultRound:$round);
  let results = (outs Qtx_QTensorType:$result);

  let assemblyFormat = [{
    $input attr-dict `:` type($input) `->`
        custom<QtxTensorType>(type($result))
  }];

  let hasVerifier = 1;
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// qtx.dequantize
//===----------------------------------------------------------------------===//

def Qtx_DequantizeOp : Qtx_Op<"dequantize", [Pure,
    DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Dequantize a quantized tensor";
  let description = [{
    Converts a quantized tensor back to an `f32` tensor with the same static
    shape. Each element is computed as `(stored - zero_point) * scale`.

    The result type can be inferred from the operand and is optional in the
    text format, but the parser also accepts an explicit result type.

    Example:

    ```mlir
    %f = qtx.dequantize %q
        : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32> -> tensor<2x4xf32>
    ```
  }];

  let arguments = (ins Qtx_QTensorType:$input);
  let results = (outs RankedTensorOf<[F32]>:$result);

  let assemblyFormat = [{
    $input attr-dict `:` custom<QtxTensorType>(type($input)) `->` type($result)
  }];

  let hasVerifier = 1;
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// qtx.add
//===----------------------------------------------------------------------===//

def Qtx_AddOp : Qtx_Op<"add", [Pure,
    DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Add two quantized tensors in the stored domain";
  let description = [{
    Adds two quantized tensors with identical types elementwise. The addition
    happens on the stored values and wraps around on overflow (two's complement
    semantics); it deliberately does not saturate, which keeps `qtx.add`
    associative.

    Example:

    ```mlir
    %c = qtx.add %a, %b
        : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>,
          !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
       -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
    ```
  }];

  let arguments = (ins Qtx_QTensorType:$lhs, Qtx_QTensorType:$rhs);
  let results = (outs Qtx_QTensorType:$result);

  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` custom<QtxTensorType>(type($lhs)) `,`
        custom<QtxTensorType>(type($rhs)) `->` custom<QtxTensorType>(type($result))
  }];

  let hasVerifier = 1;
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// qtx.requantize
//===----------------------------------------------------------------------===//

def Qtx_RequantizeOp : Qtx_Op<"requantize", [Pure]> {
  let summary = "Requantize a quantized tensor with new parameters";
  let description = [{
    Recomputes the quantization parameters of a quantized tensor. The source
    values are first mapped back to the real line and then quantized again with
    the target parameters; the intermediate arithmetic is done in `f64` to
    avoid double rounding. The result type must be spelled out explicitly.

    Example:

    ```mlir
    %r = qtx.requantize %q {round = #qtx.round<nearest_even>}
        : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
       -> !qtx.qtensor<2x4xsi8, 2.500000e-01 : f32, -3 : i32>
    ```
  }];

  let arguments = (ins Qtx_QTensorType:$input, Qtx_DefaultRound:$round);
  let results = (outs Qtx_QTensorType:$result);

  let assemblyFormat = [{
    $input attr-dict `:` custom<QtxTensorType>(type($input)) `->`
        custom<QtxTensorType>(type($result))
  }];

  let hasVerifier = 1;
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// qtx.matmul
//===----------------------------------------------------------------------===//

def Qtx_MatmulOp : Qtx_Op<"matmul", [Pure,
    DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Matrix multiply two quantized tensors";
  let description = [{
    Multiplies two 2-D quantized tensors, `MxK` by `KxN`, producing an `MxN`
    quantized tensor. Only symmetric quantization is supported: both operand
    zero points and the result zero point must be zero, and the result scale
    must be the product of the operand scales. The accumulation happens in
    `i32` and the final result saturates to the storage type.

    The result type can be inferred from the operands (shape, storage type and
    scale are all determined by them), so it is optional in the text format.
    The parser also accepts an explicit result type.

    Example:

    ```mlir
    %c = qtx.matmul %a, %b
        : !qtx.qtensor<128x256xsi8, 5.000000e-01 : f32, 0 : i32>,
          !qtx.qtensor<256x64xsi8, 2.500000e-01 : f32, 0 : i32>
       -> !qtx.qtensor<128x64xsi8, 1.250000e-01 : f32, 0 : i32>
    ```
  }];

  let arguments = (ins Qtx_QTensorType:$lhs, Qtx_QTensorType:$rhs);
  let results = (outs Qtx_QTensorType:$result);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let hasFolder = 1;
}

#endif // QTX_IR_QTXOPS_TD
