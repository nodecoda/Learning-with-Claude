//===- QtxOps.cpp - Qtx dialect operation implementations -----------------===//
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "qtx/IR/QtxOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "qtx/IR/QtxDialect.h"
#include "qtx/IR/QtxTypes.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cmath>

using namespace mlir;
using namespace mlir::qtx;

//===----------------------------------------------------------------------===//
// Helpers.
//===----------------------------------------------------------------------===//

namespace {

/// Round `value` according to `mode`.
///
/// `nearest_even` picks the nearest integer and, on an exact tie, the even one.
/// `toward_zero` truncates.
double roundValue(double value, RoundMode mode) {
  if (mode == RoundMode::TowardZero)
    return std::trunc(value);

  double floorValue = std::floor(value);
  double fraction = value - floorValue;
  if (fraction > 0.5)
    return floorValue + 1.0;
  if (fraction < 0.5)
    return floorValue;
  // Exact tie: pick the even neighbor.
  return std::fmod(floorValue, 2.0) == 0.0 ? floorValue : floorValue + 1.0;
}

/// Saturate `value` into [minValue, maxValue].
int64_t saturate(double value, int64_t minValue, int64_t maxValue) {
  if (value <= static_cast<double>(minValue))
    return minValue;
  if (value >= static_cast<double>(maxValue))
    return maxValue;
  return static_cast<int64_t>(value);
}

/// Return the dense attribute behind `value` if it is defined by a
/// `qtx.constant`, or a null attribute otherwise.
DenseElementsAttr getConstantDenseValue(Value value) {
  auto constOp = value.getDefiningOp<ConstantOp>();
  if (!constOp)
    return {};
  return dyn_cast_or_null<DenseElementsAttr>(constOp.getValue());
}

/// Return true if `value` is a `qtx.constant` whose stored values are all
/// equal to the zero point of its type.
bool isZeroPointConstant(Value value) {
  auto type = dyn_cast<QTensorType>(value.getType());
  DenseElementsAttr dense = getConstantDenseValue(value);
  if (!type || !dense)
    return false;
  auto storage = type.getStorageIntegerType();
  int64_t zeroPoint = type.getZeroPointValue();
  return llvm::all_of(dense.getValues<APInt>(), [&](const APInt &stored) {
    return getStoredValue(stored, storage) == zeroPoint;
  });
}

/// Convert `raw` into a dense attribute whose type matches `type`. An untyped
/// literal such as `dense<[[1, 2], [3, 4]]>` is retyped to the storage element
/// type; every value must be representable by the storage type.
FailureOr<DenseElementsAttr> convertConstantValue(Attribute raw,
                                                  QTensorType type) {
  auto dense = dyn_cast<DenseElementsAttr>(raw);
  if (!dense)
    return failure();

  auto storage = cast<IntegerType>(type.getStorageType());
  auto targetType = RankedTensorType::get(type.getShape(), storage);
  if (dense.getType() == targetType)
    return dense;

  auto denseType = dyn_cast<ShapedType>(dense.getType());
  if (!denseType || !denseType.hasStaticShape() ||
      denseType.getShape() != type.getShape())
    return failure();
  auto sourceType = dyn_cast<IntegerType>(denseType.getElementType());
  if (!sourceType)
    return failure();

  auto [minValue, maxValue] = getStorageValueRange(storage);
  SmallVector<APInt> values;
  values.reserve(dense.getNumElements());
  for (const APInt &value : dense.getValues<APInt>()) {
    int64_t extended = getStoredValue(value, sourceType);
    if (extended < minValue || extended > maxValue)
      return failure();
    values.push_back(APInt(storage.getWidth(), extended, /*isSigned=*/true));
  }
  return DenseElementsAttr::get(targetType, values);
}

/// Interpret `value` as a stored value of `storage` and check that it fits the
/// storage range.
FailureOr<APInt> getStoredAPInt(int64_t value, IntegerType storage) {
  auto [minValue, maxValue] = getStorageValueRange(storage);
  if (value < minValue || value > maxValue)
    return failure();
  return APInt(storage.getWidth(), value, /*isSigned=*/true);
}

/// Recursively collect the values of a nested array literal into `values`.
LogicalResult collectLiteralValues(Attribute literal, ArrayRef<int64_t> shape,
                                   IntegerType storage,
                                   SmallVectorImpl<APInt> &values) {
  if (shape.empty()) {
    auto intAttr = dyn_cast<IntegerAttr>(literal);
    if (!intAttr)
      return failure();
    FailureOr<APInt> value = getStoredAPInt(intAttr.getInt(), storage);
    if (failed(value))
      return failure();
    values.push_back(*value);
    return success();
  }

  auto array = dyn_cast<ArrayAttr>(literal);
  if (!array || int64_t(array.size()) != shape.front())
    return failure();
  for (Attribute element : array)
    if (failed(
            collectLiteralValues(element, shape.drop_front(), storage, values)))
      return failure();
  return success();
}

/// Build a dense attribute with the shape and storage element type of `type`
/// from an untyped literal such as `[[1, 2], [3, 4]]` or `7`.
FailureOr<DenseElementsAttr> buildDenseFromLiteral(Attribute literal,
                                                   QTensorType type) {
  auto storage = cast<IntegerType>(type.getStorageType());
  auto targetType = RankedTensorType::get(type.getShape(), storage);

  // A bare integer literal is a splat.
  if (auto intAttr = dyn_cast<IntegerAttr>(literal)) {
    FailureOr<APInt> value = getStoredAPInt(intAttr.getInt(), storage);
    if (failed(value))
      return failure();
    return DenseElementsAttr::get(targetType, *value);
  }

  SmallVector<APInt> values;
  if (failed(collectLiteralValues(literal, type.getShape(), storage, values)))
    return failure();
  if (values.size() != static_cast<size_t>(type.getNumElements()))
    return failure();
  return DenseElementsAttr::get(targetType, values);
}

/// Return the rounded real value of `stored` for `type`.
double toRealValue(int64_t stored, QTensorType type) {
  return static_cast<double>(stored - type.getZeroPointValue()) *
         type.getScaleValue();
}

} // namespace

//===----------------------------------------------------------------------===//
// Custom assembly directives.
//===----------------------------------------------------------------------===//

/// Parse a `!qtx.qtensor` type. The type is printed with its full dialect
/// prefix so that the custom assembly output is self-contained and can be
/// parsed back without relying on dialect prefix elision.
static ParseResult parseQtxTensorType(OpAsmParser &parser, Type &type) {
  return parser.parseType(type);
}

static void printQtxTensorType(OpAsmPrinter &printer, Operation *, Type type) {
  printer.printType(type);
}

//===----------------------------------------------------------------------===//
// qtx.constant
//===----------------------------------------------------------------------===//

ParseResult ConstantOp::parse(OpAsmParser &parser, OperationState &result) {
  // The result type is a `!qtx.qtensor`, which is not a builtin shaped type.
  // The generic `dense<...>` parser therefore cannot use it as the type context
  // of the literal, so the literal is parsed here and rebuilt with the storage
  // element type and shape of the result.
  Attribute rawValue;
  bool isDenseLiteral = succeeded(parser.parseOptionalKeyword("dense"));
  if (isDenseLiteral) {
    Attribute literal;
    Type literalType;
    bool hasLiteralType = false;
    if (parser.parseLess())
      return failure();
    if (succeeded(parser.parseOptionalGreater())) {
      // Empty literal, e.g. for a zero element tensor.
      literal = parser.getBuilder().getArrayAttr({});
    } else {
      if (parser.parseAttribute(literal))
        return failure();
      if (succeeded(parser.parseOptionalColon())) {
        hasLiteralType = true;
        if (parser.parseType(literalType))
          return failure();
      }
      if (parser.parseGreater())
        return failure();
    }

    if (hasLiteralType) {
      auto shapedType = dyn_cast<RankedTensorType>(literalType);
      auto elementType =
          shapedType ? dyn_cast<IntegerType>(shapedType.getElementType())
                     : IntegerType();
      if (!elementType || !shapedType.hasStaticShape())
        return parser.emitError(parser.getNameLoc(),
                                "expected a statically shaped integer tensor "
                                "type in the dense literal");
      SmallVector<APInt> values;
      if (failed(collectLiteralValues(literal, shapedType.getShape(),
                                      elementType, values)) ||
          values.size() != static_cast<size_t>(shapedType.getNumElements()))
        return parser.emitError(parser.getNameLoc(),
                                "malformed dense literal for type ")
               << literalType;
      rawValue = DenseElementsAttr::get(shapedType, values);
    } else {
      rawValue = literal;
    }
  } else {
    if (parser.parseAttribute(rawValue))
      return failure();
  }

  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();

  Type resultType;
  if (parser.parseColonType(resultType))
    return failure();

  auto qType = dyn_cast<QTensorType>(resultType);
  if (!qType)
    return parser.emitError(parser.getNameLoc(),
                            "expected a qtx.qtensor result type, got ")
           << resultType;

  FailureOr<DenseElementsAttr> value = isa<DenseElementsAttr>(rawValue)
                                           ? convertConstantValue(rawValue, qType)
                                           : buildDenseFromLiteral(rawValue, qType);
  if (failed(value))
    return parser.emitError(parser.getNameLoc(),
                            "value is not a dense integer literal matching the "
                            "result type and storage range");

  result.addAttribute("value", *value);
  result.addTypes(resultType);
  return success();
}

OpFoldResult ConstantOp::fold(FoldAdaptor /*adaptor*/) { return getValue(); }

void ConstantOp::print(OpAsmPrinter &printer) {
  printer << " ";
  printer.printAttributeWithoutType(getValue());
  printer.printOptionalAttrDict((*this)->getAttrs(),
                                /*elidedAttrs=*/{"value"});
  printer << " : " << getResult().getType();
}

LogicalResult ConstantOp::verify() {
  auto type = dyn_cast<QTensorType>(getResult().getType());
  if (!type)
    return emitOpError("result must be a qtx.qtensor type");

  auto dense = dyn_cast<DenseElementsAttr>(getValue());
  if (!dense)
    return emitOpError("expected a dense elements attribute");

  auto denseType = dyn_cast<ShapedType>(dense.getType());
  if (!denseType || !denseType.hasStaticShape() ||
      denseType.getShape() != type.getShape())
    return emitOpError("value shape ")
           << (denseType ? denseType.getShape() : ArrayRef<int64_t>())
           << " does not match the result shape " << type.getShape();

  auto storage = cast<IntegerType>(type.getStorageType());
  if (denseType.getElementType() != storage)
    return emitOpError("value element type ")
           << denseType.getElementType()
           << " does not match the storage element type " << storage;

  auto [minValue, maxValue] = getStorageValueRange(storage);
  for (const APInt &value : dense.getValues<APInt>()) {
    int64_t stored = getStoredValue(value, storage);
    if (stored < minValue || stored > maxValue)
      return emitOpError("stored value ")
             << stored << " is out of range for storage type " << storage;
  }
  return success();
}

//===----------------------------------------------------------------------===//
// qtx.quantize
//===----------------------------------------------------------------------===//

LogicalResult QuantizeOp::verify() {
  auto inputType = dyn_cast<RankedTensorType>(getInput().getType());
  if (!inputType || !inputType.hasStaticShape())
    return emitOpError("input must be a ranked tensor with a static shape");
  if (!inputType.getElementType().isF32())
    return emitOpError("input element type must be f32, got ")
           << inputType.getElementType();

  auto resultType = dyn_cast<QTensorType>(getResult().getType());
  if (!resultType)
    return emitOpError("result must be a qtx.qtensor type");
  if (inputType.getShape() != resultType.getShape())
    return emitOpError("input shape ")
           << inputType.getShape() << " does not match the result shape "
           << resultType.getShape();
  return success();
}

OpFoldResult QuantizeOp::fold(FoldAdaptor adaptor) {
  auto resultType = cast<QTensorType>(getResult().getType());
  auto constant = getInput().getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return {};
  auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
  if (!dense || !dense.getElementType().isF32() ||
      dense.getNumElements() == 0)
    return {};

  auto storage = cast<IntegerType>(resultType.getStorageType());
  auto [minValue, maxValue] = getStorageValueRange(storage);
  double scale = resultType.getScaleValue();
  int64_t zeroPoint = resultType.getZeroPointValue();
  RoundMode mode = getRound();

  SmallVector<APInt> stored;
  stored.reserve(dense.getNumElements());
  for (const APFloat &input : dense.getValues<APFloat>()) {
    double value = input.convertToDouble();
    // Do not fold non-finite inputs: their saturated value is not defined by
    // the v0.1 semantics.
    if (!std::isfinite(value))
      return {};
    double quantized = roundValue(value / scale, mode) + zeroPoint;
    if (!std::isfinite(quantized))
      return {};
    stored.push_back(APInt(storage.getWidth(), saturate(quantized, minValue, maxValue),
                           /*isSigned=*/true));
  }

  return DenseElementsAttr::get(
      RankedTensorType::get(resultType.getShape(), storage), stored);
}

//===----------------------------------------------------------------------===//
// qtx.dequantize
//===----------------------------------------------------------------------===//

LogicalResult DequantizeOp::verify() {
  auto inputType = dyn_cast<QTensorType>(getInput().getType());
  if (!inputType)
    return emitOpError("operand must be a qtx.qtensor type");

  auto resultType = dyn_cast<RankedTensorType>(getResult().getType());
  if (!resultType || !resultType.hasStaticShape())
    return emitOpError("result must be a ranked tensor with a static shape");
  if (!resultType.getElementType().isF32())
    return emitOpError("result element type must be f32, got ")
           << resultType.getElementType();
  if (resultType.getShape() != inputType.getShape())
    return emitOpError("result shape ")
           << resultType.getShape() << " does not match the operand shape "
           << inputType.getShape();
  return success();
}

LogicalResult DequantizeOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> /*location*/,
    ValueRange operands, DictionaryAttr /*attributes*/,
    PropertyRef /*properties*/, RegionRange /*regions*/,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  auto inputType = dyn_cast<QTensorType>(operands[0].getType());
  if (!inputType)
    return failure();
  inferredReturnTypes.push_back(RankedTensorType::get(
      inputType.getShape(), Float32Type::get(context)));
  return success();
}

OpFoldResult DequantizeOp::fold(FoldAdaptor adaptor) {
  auto inputType = cast<QTensorType>(getInput().getType());
  auto resultType = cast<RankedTensorType>(getResult().getType());
  DenseElementsAttr dense = getConstantDenseValue(getInput());
  if (!dense || dense.getNumElements() == 0)
    return {};

  auto storage = inputType.getStorageIntegerType();
  SmallVector<APFloat> values;
  values.reserve(dense.getNumElements());
  for (const APInt &stored : dense.getValues<APInt>()) {
    double real = toRealValue(getStoredValue(stored, storage), inputType);
    values.push_back(APFloat(static_cast<float>(real)));
  }
  return DenseElementsAttr::get(resultType, values);
}

//===----------------------------------------------------------------------===//
// qtx.add
//===----------------------------------------------------------------------===//

LogicalResult AddOp::verify() {
  auto lhsType = dyn_cast<QTensorType>(getLhs().getType());
  auto rhsType = dyn_cast<QTensorType>(getRhs().getType());
  auto resultType = dyn_cast<QTensorType>(getResult().getType());
  if (!lhsType || !rhsType || !resultType)
    return emitOpError("operands and result must be qtx.qtensor types");
  if (lhsType != rhsType || lhsType != resultType)
    return emitOpError("expected the operand and result types to be identical, "
                       "got ")
           << lhsType << ", " << rhsType << " and " << resultType;
  return success();
}

LogicalResult AddOp::inferReturnTypes(MLIRContext * /*context*/,
                                      std::optional<Location> /*location*/,
                                      ValueRange operands,
                                      DictionaryAttr /*attributes*/,
                                      PropertyRef /*properties*/,
                                      RegionRange /*regions*/,
                                      SmallVectorImpl<Type> &inferredReturnTypes) {
  if (!isa<QTensorType>(operands[0].getType()))
    return failure();
  inferredReturnTypes.push_back(operands[0].getType());
  return success();
}

OpFoldResult AddOp::fold(FoldAdaptor adaptor) {
  // add(x, zero) -> x
  if (isZeroPointConstant(getLhs()))
    return getRhs();
  // add(zero, x) -> x
  if (isZeroPointConstant(getRhs()))
    return getLhs();
  return {};
}

//===----------------------------------------------------------------------===//
// qtx.requantize
//===----------------------------------------------------------------------===//

LogicalResult RequantizeOp::verify() {
  auto inputType = dyn_cast<QTensorType>(getInput().getType());
  auto resultType = dyn_cast<QTensorType>(getResult().getType());
  if (!inputType || !resultType)
    return emitOpError("operand and result must be qtx.qtensor types");
  if (inputType.getShape() != resultType.getShape())
    return emitOpError("operand shape ")
           << inputType.getShape() << " does not match the result shape "
           << resultType.getShape();
  return success();
}

OpFoldResult RequantizeOp::fold(FoldAdaptor adaptor) {
  // Requantizing to the same parameters is the identity: no rounding happens.
  if (getInput().getType() == getResult().getType())
    return getInput();
  return {};
}

//===----------------------------------------------------------------------===//
// qtx.matmul
//===----------------------------------------------------------------------===//

ParseResult MatmulOp::parse(OpAsmParser &parser, OperationState &result) {
  SmallVector<OpAsmParser::UnresolvedOperand, 2> operands;
  if (parser.parseOperandList(operands, /*requiredOperandCount=*/2) ||
      parser.parseOptionalAttrDict(result.attributes))
    return failure();

  Type lhsType;
  Type rhsType;
  if (parser.parseColonType(lhsType) || parser.parseComma() ||
      parser.parseType(rhsType))
    return failure();

  if (parser.resolveOperands(operands, {lhsType, rhsType}, parser.getNameLoc(),
                             result.operands))
    return failure();

  // The result type is optional: it is inferred when omitted.
  if (succeeded(parser.parseOptionalArrow())) {
    Type resultType;
    if (parser.parseType(resultType))
      return failure();
    result.addTypes(resultType);
    return success();
  }

  SmallVector<Type, 1> inferredTypes;
  if (failed(inferReturnTypes(
          parser.getContext(), result.location, result.operands,
          result.attributes.getDictionary(parser.getContext()),
          result.getRawProperties(), result.regions, inferredTypes)))
    return parser.emitError(parser.getNameLoc(),
                            "failed to infer the result type of qtx.matmul");
  result.addTypes(inferredTypes);
  return success();
}

void MatmulOp::print(OpAsmPrinter &printer) {
  printer << " " << getLhs() << ", " << getRhs();
  printer.printOptionalAttrDict((*this)->getAttrs());
  printer << " : " << getLhs().getType() << ", " << getRhs().getType();
  printer << " -> " << getResult().getType();
}

LogicalResult MatmulOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> /*location*/,
    ValueRange operands, DictionaryAttr /*attributes*/,
    PropertyRef /*properties*/, RegionRange /*regions*/,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  auto lhsType = dyn_cast<QTensorType>(operands[0].getType());
  auto rhsType = dyn_cast<QTensorType>(operands[1].getType());
  if (!lhsType || !rhsType || lhsType.getRank() != 2 || rhsType.getRank() != 2)
    return failure();

  SmallVector<int64_t, 2> shape = {lhsType.getShape()[0], rhsType.getShape()[1]};
  double scale = lhsType.getScaleValue() * rhsType.getScaleValue();
  auto scaleAttr = FloatAttr::get(Float32Type::get(context), scale);
  auto zeroPointAttr =
      IntegerAttr::get(IntegerType::get(context, 32), 0);
  inferredReturnTypes.push_back(QTensorType::get(
      context, shape, lhsType.getStorageType(), scaleAttr, zeroPointAttr));
  return success();
}

LogicalResult MatmulOp::verify() {
  auto lhsType = dyn_cast<QTensorType>(getLhs().getType());
  auto rhsType = dyn_cast<QTensorType>(getRhs().getType());
  auto resultType = dyn_cast<QTensorType>(getResult().getType());
  if (!lhsType || !rhsType || !resultType)
    return emitOpError("operands and result must be qtx.qtensor types");

  if (lhsType.getRank() != 2 || rhsType.getRank() != 2 ||
      resultType.getRank() != 2)
    return emitOpError("only rank 2 tensors are supported, got ranks ")
           << lhsType.getRank() << ", " << rhsType.getRank() << " and "
           << resultType.getRank();

  ArrayRef<int64_t> lhsShape = lhsType.getShape();
  ArrayRef<int64_t> rhsShape = rhsType.getShape();
  ArrayRef<int64_t> resultShape = resultType.getShape();
  if (lhsShape[1] != rhsShape[0])
    return emitOpError("lhs inner dimension ")
           << lhsShape[1] << " does not match rhs outer dimension "
           << rhsShape[0];
  if (resultShape[0] != lhsShape[0] || resultShape[1] != rhsShape[1])
    return emitOpError("result shape ")
           << resultShape << " does not match " << lhsShape[0] << "x"
           << rhsShape[1];

  if (lhsType.getZeroPointValue() != 0 || rhsType.getZeroPointValue() != 0)
    return emitOpError("only symmetric quantization is supported: operand zero "
                       "points must be zero");
  if (resultType.getZeroPointValue() != 0)
    return emitOpError("only symmetric quantization is supported: result zero "
                       "point must be zero");

  double expectedScale = lhsType.getScaleValue() * rhsType.getScaleValue();
  double actualScale = resultType.getScaleValue();
  double tolerance = 1e-6 * std::max(1.0, std::abs(expectedScale));
  if (std::abs(expectedScale - actualScale) > tolerance)
    return emitOpError("result scale ")
           << actualScale << " does not match the product of the operand scales "
           << expectedScale;

  if (resultType.getStorageType() != lhsType.getStorageType())
    return emitOpError("result storage type ")
           << resultType.getStorageType() << " does not match the lhs storage "
           << "type " << lhsType.getStorageType();
  return success();
}

OpFoldResult MatmulOp::fold(FoldAdaptor /*adaptor*/) {
  auto resultType = cast<QTensorType>(getResult().getType());
  auto lhsType = cast<QTensorType>(getLhs().getType());
  // The contraction dimension is zero: every result element is an empty sum,
  // i.e. the zero real value, which is represented by the zero point.
  if (lhsType.getShape()[1] != 0)
    return {};

  auto storage = resultType.getStorageIntegerType();
  int64_t numElements = resultType.getNumElements();
  if (numElements == 0)
    return {};
  SmallVector<APInt> values(
      numElements,
      APInt(storage.getWidth(), resultType.getZeroPointValue(),
            /*isSigned=*/true));
  return DenseElementsAttr::get(
      RankedTensorType::get(resultType.getShape(), storage), values);
}

//===----------------------------------------------------------------------===//
// Generated operation definitions.
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "qtx/IR/QtxOps.cpp.inc"
