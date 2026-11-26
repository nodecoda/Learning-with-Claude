//===- QtxTypes.td - Qtx dialect types ----------------------*- tablegen -*-===//
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef QTX_IR_QTXTYPES_TD
#define QTX_IR_QTXTYPES_TD

include "mlir/IR/AttrTypeBase.td"
include "QtxDialect.td"

//===----------------------------------------------------------------------===//
// Qtx type definitions.
//===----------------------------------------------------------------------===//

class Qtx_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<Qtx_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def Qtx_QTensorType : Qtx_Type<"QTensor", "qtensor"> {
  let summary = "A quantized tensor with per-tensor quantization parameters";
  let description = [{
    `!qtx.qtensor<shape, storageElem, scale, zeroPoint>` describes a
    statically shaped tensor of quantized values:

    ```
    real_value   = (stored_value - zero_point) * scale
    stored_value = round(real_value / scale) + zero_point
    ```

    The shape is a static dimension list; a zero dimensional tensor is written
    with an empty dimension list, e.g. `!qtx.qtensor<si8, 5.0e-1 : f32, 0 : i32>`.
    The storage element type must be an 8-, 16- or 32-bit integer type
    (`si8`, `ui8`, `i8`, `i16` or `i32`), the scale must be a finite `f32`
    greater than zero, and the zero point must be an `i32` that is
    representable by the storage element type.

    This is a value type: it has no layout, stride or memory space.
  }];

  let parameters = (ins
      ArrayRefParameter<"int64_t", "static shape">:$shape,
      "::mlir::Type":$storageType,
      "::mlir::FloatAttr":$scale,
      "::mlir::IntegerAttr":$zeroPoint
  );

  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    /// Return the rank of the described tensor.
    int64_t getRank() const { return getShape().size(); }

    /// Return the number of elements in the described tensor.
    int64_t getNumElements() const {
      return ::mlir::ShapedType::getNumElements(getShape());
    }

    /// Return the scale as a double precision value.
    double getScaleValue() const { return getScale().getValueAsDouble(); }

    /// Return the zero point as a 64-bit integer.
    int64_t getZeroPointValue() const { return getZeroPoint().getInt(); }

    /// Return the storage element type as an integer type.
    ::mlir::IntegerType getStorageIntegerType() const {
      return ::llvm::cast<::mlir::IntegerType>(getStorageType());
    }
  }];
}

#endif // QTX_IR_QTXTYPES_TD
