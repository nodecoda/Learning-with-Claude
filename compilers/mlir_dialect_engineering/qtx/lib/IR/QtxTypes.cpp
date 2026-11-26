//===- QtxTypes.cpp - Qtx dialect types -----------------------------------===//
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "qtx/IR/QtxTypes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "qtx/IR/QtxDialect.h"
#include "llvm/ADT/TypeSwitch.h"

#include <cmath>
#include <limits>

using namespace mlir;
using namespace mlir::qtx;

// Generated type definitions.
#define GET_TYPEDEF_CLASSES
#include "qtx/IR/QtxOpsTypes.cpp.inc"

void QtxDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "qtx/IR/QtxOpsTypes.cpp.inc"
      >();
}

//===----------------------------------------------------------------------===//
// Value range helpers.
//===----------------------------------------------------------------------===//

std::pair<int64_t, int64_t> qtx::getStorageValueRange(IntegerType type) {
  unsigned width = type.getWidth();
  if (type.isUnsigned()) {
    // Values wider than 63 bits cannot be represented by an int64_t.
    if (width >= 63)
      return {0, std::numeric_limits<int64_t>::max()};
    return {0, (int64_t(1) << width) - 1};
  }
  if (width >= 64)
    return {std::numeric_limits<int64_t>::min(),
            std::numeric_limits<int64_t>::max()};
  return {-(int64_t(1) << (width - 1)), (int64_t(1) << (width - 1)) - 1};
}

int64_t qtx::getStoredValue(const APInt &stored, IntegerType storageType) {
  return storageType.isUnsigned() ? stored.getZExtValue() : stored.getSExtValue();
}

//===----------------------------------------------------------------------===//
// QTensorType
//===----------------------------------------------------------------------===//

/// Parse a quantized tensor type:
///
///   !qtx.qtensor<shape, storage, scale, zero-point>
///   shape   ::= eps | dim (`x` dim)* `x`
///   storage ::= integer-type
///   scale   ::= float-literal `:` `f32`
///   zp      ::= integer-literal `:` `i32`
Type QTensorType::parse(AsmParser &parser) {
  if (parser.parseLess())
    return {};

  SmallVector<int64_t, 4> shape;
  if (parser.parseDimensionList(shape, /*allowDynamic=*/false,
                                /*withTrailingX=*/true))
    return {};

  Type storageType;
  if (parser.parseType(storageType))
    return {};

  Attribute scaleAttr;
  Attribute zeroPointAttr;
  if (parser.parseComma() || parser.parseAttribute(scaleAttr) ||
      parser.parseComma() || parser.parseAttribute(zeroPointAttr) ||
      parser.parseGreater())
    return {};

  auto scale = dyn_cast<FloatAttr>(scaleAttr);
  if (!scale) {
    parser.emitError(parser.getCurrentLocation(),
                     "expected a float attribute for the scale");
    return {};
  }
  auto zeroPoint = dyn_cast<IntegerAttr>(zeroPointAttr);
  if (!zeroPoint) {
    parser.emitError(parser.getCurrentLocation(),
                     "expected an integer attribute for the zero point");
    return {};
  }

  return QTensorType::getChecked(
      [&] { return parser.emitError(parser.getNameLoc()); }, parser.getContext(),
      shape, storageType, scale, zeroPoint);
}

void QTensorType::print(AsmPrinter &printer) const {
  printer << "<";
  for (int64_t dim : getShape())
    printer << dim << "x";
  printer.printType(getStorageType());
  printer << ", ";
  printer.printAttribute(getScale());
  printer << ", ";
  printer.printAttribute(getZeroPoint());
  printer << ">";
}

LogicalResult QTensorType::verify(
    function_ref<InFlightDiagnostic()> emitError, ArrayRef<int64_t> shape,
    Type storageType, FloatAttr scale, IntegerAttr zeroPoint) {
  for (int64_t dim : shape) {
    if (dim < 0)
      return emitError() << "qtensor dimensions must be static and "
                            "non-negative, got "
                         << dim;
  }

  auto intType = dyn_cast<IntegerType>(storageType);
  if (!intType)
    return emitError() << "storage element type must be an integer type, got "
                       << storageType;
  // v0.1 only defines 8-, 16- and 32-bit storage elements (`si8`, `ui8`, `i8`,
  // `i16` and `i32` in the specification).
  unsigned width = intType.getWidth();
  if (width != 8 && width != 16 && width != 32)
    return emitError() << "storage element type must be an 8-, 16- or 32-bit "
                          "integer type, got "
                       << intType;

  if (!scale.getType().isF32())
    return emitError() << "scale must be an f32 value, got " << scale.getType();
  double scaleValue = scale.getValueAsDouble();
  if (!std::isfinite(scaleValue) || scaleValue <= 0.0)
    return emitError() << "scale must be finite and strictly positive, got "
                       << scaleValue;

  if (!zeroPoint.getType().isInteger(32))
    return emitError() << "zero point must be an i32 value, got "
                       << zeroPoint.getType();
  auto [minValue, maxValue] = getStorageValueRange(intType);
  int64_t zeroPointValue = zeroPoint.getInt();
  if (zeroPointValue < minValue || zeroPointValue > maxValue)
    return emitError() << "zero point " << zeroPointValue
                       << " is out of range for storage type " << intType
                       << " (expected [" << minValue << ", " << maxValue
                       << "])";

  return success();
}
