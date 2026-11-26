//===- QtxDialect.td - Qtx dialect definition --------------*- tablegen -*-===//
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef QTX_IR_QTXDIALECT_TD
#define QTX_IR_QTXDIALECT_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/EnumAttr.td"

//===----------------------------------------------------------------------===//
// Qtx dialect definition.
//===----------------------------------------------------------------------===//

def Qtx_Dialect : Dialect {
  let name = "qtx";
  let cppNamespace = "::mlir::qtx";
  let summary = "A quantization boundary dialect for statically shaped tensors";
  let description = [{
    `qtx` (quantized tensor extension) models the boundary between floating
    point and fixed point values, plus a small set of operations on quantized
    tensors. It is deliberately not a general purpose tensor dialect: every
    value of type `!qtx.qtensor` carries its quantization parameters, so the
    real value of each stored element is computable from the `qtx` IR alone.

    v0.1 only supports per-tensor quantization of statically shaped ranked
    tensors.
  }];

  // Types are parsed and printed by `QtxDialect::parseType` / `printType`.
  let useDefaultTypePrinterParser = 1;

  // Attributes such as `#qtx.round<nearest_even>` are dispatched to the
  // generated attribute parsers.
  let useDefaultAttributePrinterParser = 1;

  // Accept inherent attributes (`round`) from the attribute dictionary, which
  // matches the syntax used in the specification, e.g.
  // `qtx.quantize %f {round = #qtx.round<nearest_even>}`.
  let useStrictPropertiesInAssemblyFormat = 0;

  // `qtx` values are materialized as `qtx.constant` when folding (and other
  // dialects' constants are materialized through `arith`).
  let hasConstantMaterializer = 1;

  let extraClassDeclaration = [{
    void registerTypes();
  }];
}

//===----------------------------------------------------------------------===//
// Base qtx operation definition.
//===----------------------------------------------------------------------===//

class Qtx_Op<string mnemonic, list<Trait> traits = []>
    : Op<Qtx_Dialect, mnemonic, traits>;

//===----------------------------------------------------------------------===//
// Rounding mode attribute.
//===----------------------------------------------------------------------===//

def Qtx_RoundMode : I32EnumAttr<
    "RoundMode",
    "rounding mode applied when converting real values to stored values",
    [
      I32EnumAttrCase<"NearestEven", 0, "nearest_even">,
      I32EnumAttrCase<"TowardZero", 1, "toward_zero">
    ]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::mlir::qtx";
}

def Qtx_RoundAttr : EnumAttr<Qtx_Dialect, Qtx_RoundMode, "round">;

// The rounding mode attribute used by `qtx.quantize` and `qtx.requantize`.
// The attribute is optional on purpose: when it is absent, the default
// (`nearest_even`) applies. Making it optional also makes the generated
// accessor fall back to the default instead of dereferencing a null attribute.
def Qtx_DefaultRound
    : DefaultValuedOptionalAttr<Qtx_RoundAttr,
                                "::mlir::qtx::RoundMode::NearestEven">;

#endif // QTX_IR_QTXDIALECT_TD
