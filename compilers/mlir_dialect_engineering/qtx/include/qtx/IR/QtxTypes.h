//===- QtxTypes.h - Qtx dialect types ---------------------------*- C++ -*-===//
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef QTX_IR_QTXTYPES_H
#define QTX_IR_QTXTYPES_H

#include "mlir/IR/BuiltinTypes.h"
#include "qtx/IR/QtxDialect.h"

// Generated type declarations.
#define GET_TYPEDEF_CLASSES
#include "qtx/IR/QtxOpsTypes.h.inc"

namespace mlir {
namespace qtx {

/// Returns the inclusive range of integral values representable by `type`.
/// Signless integers are interpreted as two's complement values.
std::pair<int64_t, int64_t> getStorageValueRange(IntegerType type);

/// Returns the value of `stored` interpreted according to the signedness of
/// `storageType`.
int64_t getStoredValue(const APInt &stored, IntegerType storageType);

} // namespace qtx
} // namespace mlir

#endif // QTX_IR_QTXTYPES_H
