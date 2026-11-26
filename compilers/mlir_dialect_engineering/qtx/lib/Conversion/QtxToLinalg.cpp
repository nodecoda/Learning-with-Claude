//===- QtxToLinalg.cpp - Qtx to linalg conversion -------------------------===//
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lowers the `qtx` dialect to `linalg` and `arith`. Every quantized tensor is
// converted to a ranked tensor of the storage element type; the quantization
// parameters are folded into the arithmetic of the lowered operations.
//
//===----------------------------------------------------------------------===//

#include "qtx/Conversion/QtxToLinalg.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "qtx/IR/QtxOps.h"
#include "qtx/IR/QtxTypes.h"
#include "llvm/ADT/STLExtras.h"

#include <cmath>
#include <limits>
#include <memory>

namespace mlir {
namespace qtx {
namespace {

//===----------------------------------------------------------------------===//
// Type converter.
//===----------------------------------------------------------------------===//

/// Converts `!qtx.qtensor<SxE, ...>` to `tensor<SxE>`.
class QtxToLinalgTypeConverter : public TypeConverter {
public:
  QtxToLinalgTypeConverter() {
    // Every type that is not a quantized tensor is already legal; register the
    // identity conversion first so that the `QTensorType` conversion below is
    // tried first (conversions are matched in reverse registration order).
    addConversion([](Type type) -> Type { return type; });
    addConversion([](QTensorType type) -> Type {
      // The lowered element type is signless: `arith` and `linalg` operate on
      // signless integers. The signedness of the storage type is still
      // available through the `qtx.qtensor` type for range computations.
      auto storage = cast<IntegerType>(type.getStorageType());
      auto signless = IntegerType::get(type.getContext(), storage.getWidth());
      return RankedTensorType::get(type.getShape(), signless);
    });
  }
};

//===----------------------------------------------------------------------===//
// Lowering helpers.
//===----------------------------------------------------------------------===//

/// The lowerings compute quantization parameters in `f64` and convert through
/// `i32`, so the storage range has to fit in an `i32`.
LogicalResult checkStorageSupported(Operation *op, QTensorType type) {
  auto storage = cast<IntegerType>(type.getStorageType());
  auto [minValue, maxValue] = getStorageValueRange(storage);
  if (minValue < std::numeric_limits<int32_t>::min() ||
      maxValue > std::numeric_limits<int32_t>::max())
    return op->emitError("storage type ")
           << storage
           << " is not supported by the qtx-to-linalg lowering (its value "
              "range must fit in i32)";
  return success();
}

Value createF64Constant(OpBuilder &builder, Location loc, double value) {
  return arith::ConstantOp::create(builder, loc,
                                   builder.getF64FloatAttr(value));
}

/// Clamp an `f64` value into [lower, upper].
Value createClampF64(OpBuilder &builder, Location loc, Value value,
                     double lower, double upper) {
  Value clampedLow = arith::MaximumFOp::create(
      builder, loc, value, createF64Constant(builder, loc, lower));
  return arith::MinimumFOp::create(builder, loc, clampedLow,
                                   createF64Constant(builder, loc, upper));
}

/// Truncate a bounded `f64` value toward zero. The input is expected to be
/// within the `i64` range, which the callers guarantee by clamping first.
Value createTruncTowardZero(OpBuilder &builder, Location loc, Value value) {
  Value truncated = arith::FPToSIOp::create(builder, loc, builder.getI64Type(),
                                            value);
  return arith::SIToFPOp::create(builder, loc, builder.getF64Type(), truncated);
}

/// Round a bounded `f64` value according to `mode`.
Value createRound(OpBuilder &builder, Location loc, Value value,
                  RoundMode mode) {
  Value truncated = createTruncTowardZero(builder, loc, value);
  if (mode == RoundMode::TowardZero)
    return truncated;

  // `fraction` is in (-1, 1); the value rounds up when it is above one half (or
  // exactly one half and the truncated value is odd) and down symmetrically.
  Value fraction = arith::SubFOp::create(builder, loc, value, truncated);
  Value zero = createF64Constant(builder, loc, 0.0);
  Value one = createF64Constant(builder, loc, 1.0);
  Value two = createF64Constant(builder, loc, 2.0);
  Value half = createF64Constant(builder, loc, 0.5);
  Value negativeHalf = createF64Constant(builder, loc, -0.5);

  Value isOdd = arith::CmpFOp::create(
      builder, loc, arith::CmpFPredicate::UNE,
      arith::RemFOp::create(builder, loc, truncated, two), zero);
  Value aboveHalf = arith::CmpFOp::create(builder, loc, arith::CmpFPredicate::OGT,
                                          fraction, half);
  Value belowHalf = arith::CmpFOp::create(builder, loc, arith::CmpFPredicate::OLT,
                                          fraction, negativeHalf);
  Value onHalf = arith::CmpFOp::create(builder, loc, arith::CmpFPredicate::OEQ,
                                       fraction, half);
  Value onNegativeHalf = arith::CmpFOp::create(
      builder, loc, arith::CmpFPredicate::OEQ, fraction, negativeHalf);

  Value roundUp = arith::OrIOp::create(
      builder, loc, aboveHalf,
      arith::AndIOp::create(builder, loc, onHalf, isOdd));
  Value roundDown = arith::OrIOp::create(
      builder, loc, belowHalf,
      arith::AndIOp::create(builder, loc, onNegativeHalf, isOdd));

  Value up = arith::AddFOp::create(builder, loc, truncated, one);
  Value down = arith::SubFOp::create(builder, loc, truncated, one);
  Value result = arith::SelectOp::create(builder, loc, roundDown, down, truncated);
  return arith::SelectOp::create(builder, loc, roundUp, up, result);
}

/// Saturate a bounded `f64` value into the storage range and convert it to the
/// storage type.
Value createSaturatingF64ToStorage(OpBuilder &builder, Location loc,
                                   Value value, IntegerType storage) {
  auto [minValue, maxValue] = getStorageValueRange(storage);
  Value clamped =
      createClampF64(builder, loc, value, static_cast<double>(minValue),
                     static_cast<double>(maxValue));
  Value converted =
      arith::FPToSIOp::create(builder, loc, builder.getI32Type(), clamped);
  if (storage.getWidth() == 32)
    return converted;
  return arith::TruncIOp::create(
      builder, loc, IntegerType::get(builder.getContext(), storage.getWidth()),
      converted);
}

/// Saturate an `i32` accumulator into the storage range and truncate it to the
/// storage type.
Value createSaturatingI32ToStorage(OpBuilder &builder, Location loc,
                                   Value value, IntegerType storage) {
  auto [minValue, maxValue] = getStorageValueRange(storage);
  Value lower =
      arith::ConstantOp::create(builder, loc, builder.getI32IntegerAttr(minValue));
  Value upper =
      arith::ConstantOp::create(builder, loc, builder.getI32IntegerAttr(maxValue));
  Value clamped;
  if (storage.isUnsigned()) {
    clamped = arith::MinUIOp::create(
        builder, loc, arith::MaxUIOp::create(builder, loc, value, lower), upper);
  } else {
    clamped = arith::MinSIOp::create(
        builder, loc, arith::MaxSIOp::create(builder, loc, value, lower), upper);
  }
  if (storage.getWidth() == 32)
    return clamped;
  return arith::TruncIOp::create(
      builder, loc, IntegerType::get(builder.getContext(), storage.getWidth()),
      clamped);
}

/// Extend a storage value to `i32` according to the signedness of the storage
/// type.
Value createExtendToI32(OpBuilder &builder, Location loc, Value value,
                        IntegerType storage) {
  if (storage.getWidth() == 32)
    return value;
  if (storage.isUnsigned())
    return arith::ExtUIOp::create(builder, loc, builder.getI32Type(), value);
  return arith::ExtSIOp::create(builder, loc, builder.getI32Type(), value);
}

/// Create an elementwise `linalg.generic` op producing a fresh tensor of
/// `resultType`. `body` receives the elementwise block arguments (one per
/// input plus the output) and returns the yielded value.
Value createElementwiseLinalg(
    OpBuilder &builder, Location loc, ValueRange inputs,
    RankedTensorType resultType,
    function_ref<Value(OpBuilder &, Location, ValueRange)> body) {
  MLIRContext *context = builder.getContext();
  int64_t rank = resultType.getRank();

  SmallVector<AffineMap> indexingMaps(
      inputs.size() + 1, AffineMap::getMultiDimIdentityMap(rank, context));
  SmallVector<utils::IteratorType> iteratorTypes(rank,
                                                 utils::IteratorType::parallel);

  Value init = tensor::EmptyOp::create(builder, loc, resultType.getShape(),
                                       resultType.getElementType());
  auto genericOp = linalg::GenericOp::create(
      builder, loc, TypeRange{resultType}, inputs, ValueRange{init},
      indexingMaps, iteratorTypes);

  SmallVector<Type> argumentTypes;
  SmallVector<Location> argumentLocs;
  for (Value input : inputs) {
    argumentTypes.push_back(
        cast<RankedTensorType>(input.getType()).getElementType());
    argumentLocs.push_back(loc);
  }
  argumentTypes.push_back(resultType.getElementType());
  argumentLocs.push_back(loc);

  // `createBlock` moves the insertion point into the new block, so save the
  // outer insertion point first and restore it when the helper returns.
  OpBuilder::InsertionGuard guard(builder);
  Block *bodyBlock =
      builder.createBlock(&genericOp.getRegion(), {}, argumentTypes, argumentLocs);
  builder.setInsertionPointToStart(bodyBlock);
  Value yielded = body(builder, loc, bodyBlock->getArguments());
  linalg::YieldOp::create(builder, loc, yielded);
  return genericOp.getResult(0);
}

//===----------------------------------------------------------------------===//
// Conversion patterns.
//===----------------------------------------------------------------------===//

/// Lower `qtx.constant` to `arith.constant` on the converted tensor type.
struct ConstantOpLowering : OpConversionPattern<ConstantOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ConstantOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getResult().getType()));
    auto value = dyn_cast<DenseElementsAttr>(op.getValue());
    if (!resultType || !value)
      return failure();
    // The lowered element type is signless, so retype the attribute with the
    // same bit values.
    SmallVector<APInt> values(value.getValues<APInt>());
    auto loweredValue = DenseElementsAttr::get(resultType, values);
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, resultType, loweredValue);
    return success();
  }
};

/// Lower `qtx.quantize` to a `linalg.generic` that rounds, adds the zero point
/// and saturates into the storage type.
struct QuantizeOpLowering : OpConversionPattern<QuantizeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(QuantizeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto qType = cast<QTensorType>(op.getResult().getType());
    if (failed(checkStorageSupported(op, qType)))
      return failure();
    auto resultType = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(qType));
    if (!resultType)
      return failure();

    Location loc = op.getLoc();
    RoundMode mode = op.getRound();
    double scale = qType.getScaleValue();
    int64_t zeroPoint = qType.getZeroPointValue();
    auto storage = cast<IntegerType>(qType.getStorageType());
    auto [minValue, maxValue] = getStorageValueRange(storage);

    Value lowered = createElementwiseLinalg(
        rewriter, loc, ValueRange{adaptor.getInput()}, resultType,
        [&](OpBuilder &builder, Location loc, ValueRange arguments) {
          Value input = arith::ExtFOp::create(
              builder, loc, builder.getF64Type(), arguments[0],
              arith::FastMathFlagsAttr());
          Value quantized = arith::DivFOp::create(
              builder, loc, input, createF64Constant(builder, loc, scale));

          // Pre-clamping by one quantization step keeps `round` exact and
          // bounds the value so that it can be converted to an integer.
          double lower = static_cast<double>(minValue - zeroPoint - 1);
          double upper = static_cast<double>(maxValue - zeroPoint + 1);
          Value bounded = createClampF64(builder, loc, quantized, lower, upper);
          Value rounded = createRound(builder, loc, bounded, mode);
          Value shifted = arith::AddFOp::create(
              builder, loc, rounded,
              createF64Constant(builder, loc, static_cast<double>(zeroPoint)));
          return createSaturatingF64ToStorage(builder, loc, shifted, storage);
        });
    rewriter.replaceOp(op, lowered);
    return success();
  }
};

/// Lower `qtx.dequantize` to a `linalg.generic` computing
/// `(stored - zero_point) * scale` in `f64` and truncating to `f32`.
struct DequantizeOpLowering : OpConversionPattern<DequantizeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(DequantizeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto qType = cast<QTensorType>(op.getInput().getType());
    auto resultType = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getResult().getType()));
    if (!resultType)
      return failure();

    Location loc = op.getLoc();
    auto storage = cast<IntegerType>(qType.getStorageType());
    double scale = qType.getScaleValue();
    int64_t zeroPoint = qType.getZeroPointValue();

    Value lowered = createElementwiseLinalg(
        rewriter, loc, ValueRange{adaptor.getInput()}, resultType,
        [&](OpBuilder &builder, Location loc, ValueRange arguments) {
          Value extended = createExtendToI32(builder, loc, arguments[0], storage);
          Value shifted = arith::SubIOp::create(
              builder, loc, extended,
              arith::ConstantOp::create(builder, loc,
                                        builder.getI32IntegerAttr(zeroPoint)));
          Value asFloat = arith::SIToFPOp::create(
              builder, loc, builder.getF64Type(), shifted);
          Value scaled = arith::MulFOp::create(
              builder, loc, asFloat, createF64Constant(builder, loc, scale));
          return arith::TruncFOp::create(builder, loc, builder.getF32Type(),
                                         scaled);
        });
    rewriter.replaceOp(op, lowered);
    return success();
  }
};

/// Lower `qtx.add` to a `linalg.generic` performing wrapping integer addition
/// in the stored domain.
struct AddOpLowering : OpConversionPattern<AddOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(AddOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getResult().getType()));
    if (!resultType)
      return failure();

    Value lowered = createElementwiseLinalg(
        rewriter, op.getLoc(),
        ValueRange{adaptor.getLhs(), adaptor.getRhs()}, resultType,
        [&](OpBuilder &builder, Location loc, ValueRange arguments) {
          return arith::AddIOp::create(builder, loc, arguments[0], arguments[1]);
        });
    rewriter.replaceOp(op, lowered);
    return success();
  }
};

/// Lower `qtx.requantize` to a `linalg.generic` that goes through the real
/// value in `f64` before quantizing with the destination parameters.
struct RequantizeOpLowering : OpConversionPattern<RequantizeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(RequantizeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto sourceType = cast<QTensorType>(op.getInput().getType());
    auto resultQType = cast<QTensorType>(op.getResult().getType());
    if (failed(checkStorageSupported(op, resultQType)))
      return failure();
    auto resultType = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(resultQType));
    if (!resultType)
      return failure();

    Location loc = op.getLoc();
    RoundMode mode = op.getRound();
    auto sourceStorage = cast<IntegerType>(sourceType.getStorageType());
    auto resultStorage = cast<IntegerType>(resultQType.getStorageType());
    double sourceScale = sourceType.getScaleValue();
    double resultScale = resultQType.getScaleValue();
    int64_t sourceZeroPoint = sourceType.getZeroPointValue();
    int64_t resultZeroPoint = resultQType.getZeroPointValue();
    auto [minValue, maxValue] = getStorageValueRange(resultStorage);

    Value lowered = createElementwiseLinalg(
        rewriter, loc, ValueRange{adaptor.getInput()}, resultType,
        [&](OpBuilder &builder, Location loc, ValueRange arguments) {
          Value extended =
              createExtendToI32(builder, loc, arguments[0], sourceStorage);
          Value shifted = arith::SubIOp::create(
              builder, loc, extended,
              arith::ConstantOp::create(builder, loc,
                                        builder.getI32IntegerAttr(sourceZeroPoint)));
          Value real = arith::MulFOp::create(
              builder, loc,
              arith::SIToFPOp::create(builder, loc, builder.getF64Type(), shifted),
              createF64Constant(builder, loc, sourceScale));
          Value quantized = arith::DivFOp::create(
              builder, loc, real, createF64Constant(builder, loc, resultScale));

          double lower = static_cast<double>(minValue - resultZeroPoint - 1);
          double upper = static_cast<double>(maxValue - resultZeroPoint + 1);
          Value bounded = createClampF64(builder, loc, quantized, lower, upper);
          Value rounded = createRound(builder, loc, bounded, mode);
          Value destination = arith::AddFOp::create(
              builder, loc, rounded,
              createF64Constant(builder, loc,
                                static_cast<double>(resultZeroPoint)));
          return createSaturatingF64ToStorage(builder, loc, destination,
                                              resultStorage);
        });
    rewriter.replaceOp(op, lowered);
    return success();
  }
};

/// Lower `qtx.matmul` to an `i32` accumulating `linalg.matmul` followed by a
/// saturating conversion back to the storage type.
struct MatmulOpLowering : OpConversionPattern<MatmulOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(MatmulOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto lhsQType = cast<QTensorType>(op.getLhs().getType());
    auto rhsQType = cast<QTensorType>(op.getRhs().getType());
    auto resultQType = cast<QTensorType>(op.getResult().getType());
    if (failed(checkStorageSupported(op, lhsQType)) ||
        failed(checkStorageSupported(op, rhsQType)))
      return failure();
    auto resultType = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(resultQType));
    if (!resultType)
      return failure();

    Location loc = op.getLoc();
    Type accumulatorType = rewriter.getI32Type();

    // Extend both operands to i32 according to their storage signedness before
    // the multiplication. This keeps the accumulator arithmetic correct for
    // unsigned storage as well (`linalg.matmul` would otherwise interpret the
    // signless storage as signed).
    auto extendOperand = [&](Value input, QTensorType type) -> Value {
      auto inputType = cast<RankedTensorType>(input.getType());
      auto extendedType =
          RankedTensorType::get(inputType.getShape(), accumulatorType);
      auto storage = cast<IntegerType>(type.getStorageType());
      return createElementwiseLinalg(
          rewriter, loc, ValueRange{input}, extendedType,
          [&](OpBuilder &builder, Location loc, ValueRange arguments) {
            return createExtendToI32(builder, loc, arguments[0], storage);
          });
    };
    Value lhs = extendOperand(adaptor.getLhs(), lhsQType);
    Value rhs = extendOperand(adaptor.getRhs(), rhsQType);

    Value empty = tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                          accumulatorType);
    Value zero = arith::ConstantOp::create(rewriter, loc,
                                           rewriter.getI32IntegerAttr(0));
    Value init =
        linalg::FillOp::create(rewriter, loc, ValueRange{zero}, ValueRange{empty})
            .getResult(0);
    auto accumulatorTensor = RankedTensorType::get(
        resultType.getShape(), accumulatorType);
    Value accumulator =
        linalg::MatmulOp::create(rewriter, loc, TypeRange{accumulatorTensor},
                                 ValueRange{lhs, rhs}, ValueRange{init})
            .getResult(0);

    auto storage = cast<IntegerType>(resultQType.getStorageType());
    Value lowered = createElementwiseLinalg(
        rewriter, loc, ValueRange{accumulator}, resultType,
        [&](OpBuilder &builder, Location loc, ValueRange arguments) {
          return createSaturatingI32ToStorage(builder, loc, arguments[0], storage);
        });
    rewriter.replaceOp(op, lowered);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pass.
//===----------------------------------------------------------------------===//

class ConvertQtxToLinalgPass
    : public PassWrapper<ConvertQtxToLinalgPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertQtxToLinalgPass)

  StringRef getArgument() const final { return "convert-qtx-to-linalg"; }
  StringRef getDescription() const final {
    return "Lower qtx operations to linalg and arith";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() override;
};

void ConvertQtxToLinalgPass::runOnOperation() {
  MLIRContext *context = &getContext();
  QtxToLinalgTypeConverter converter;

  ConversionTarget target(*context);
  target.addIllegalDialect<QtxDialect>();
  target.addLegalDialect<arith::ArithDialect, linalg::LinalgDialect,
                         tensor::TensorDialect>();
  target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
    return converter.isSignatureLegal(op.getFunctionType()) &&
           converter.isLegal(&op.getBody());
  });
  target.addDynamicallyLegalOp<func::ReturnOp>(
      [&](func::ReturnOp op) { return converter.isLegal(op); });

  RewritePatternSet patterns(context);
  patterns.add<ConstantOpLowering, QuantizeOpLowering, DequantizeOpLowering,
               AddOpLowering, RequantizeOpLowering, MatmulOpLowering>(converter,
                                                                     context);
  populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns,
                                                                converter);
  populateReturnOpTypeConversionPattern(patterns, converter);

  if (failed(applyPartialConversion(getOperation(), target,
                                    std::move(patterns))))
    signalPassFailure();
}

} // namespace

std::unique_ptr<Pass> createConvertQtxToLinalgPass() {
  return std::make_unique<ConvertQtxToLinalgPass>();
}

void registerQtxToLinalgPass() {
  static PassRegistration<ConvertQtxToLinalgPass> registration;
}

} // namespace qtx
} // namespace mlir
