//===- QtxDialect.cpp - Qtx dialect implementation ------------------------===//
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "qtx/IR/QtxDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "qtx/IR/QtxOps.h"
#include "qtx/IR/QtxTypes.h"

using namespace mlir;
using namespace mlir::qtx;

#include "qtx/IR/QtxOpsDialect.cpp.inc"

// Definitions of the generated enum classes and their string conversion
// helpers (e.g. `symbolizeRoundMode` / `stringifyRoundMode`).
#include "qtx/IR/QtxOpsEnums.cpp.inc"

// Definitions of the generated dialect attributes.
#define GET_ATTRDEF_CLASSES
#include "qtx/IR/QtxOpsAttributes.cpp.inc"

void QtxDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "qtx/IR/QtxOps.cpp.inc"
      >();
  addAttributes<
#define GET_ATTRDEF_LIST
#include "qtx/IR/QtxOpsAttributes.cpp.inc"
      >();
  registerTypes();
}

Operation *QtxDialect::materializeConstant(OpBuilder &builder, Attribute value,
                                           Type type, Location loc) {
  if (isa<QTensorType>(type)) {
    auto dense = dyn_cast<DenseElementsAttr>(value);
    if (!dense)
      return nullptr;
    return ConstantOp::create(builder, loc, type, dense);
  }

  // Results with builtin types (for example the `f32` tensor produced by
  // folding `qtx.dequantize`) are materialized as `arith.constant`.
  return arith::ConstantOp::materialize(builder, value, type, loc);
}
