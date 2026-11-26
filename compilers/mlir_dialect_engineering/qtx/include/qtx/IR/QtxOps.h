//===- QtxOps.h - Qtx dialect operations ------------------------*- C++ -*-===//
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef QTX_IR_QTXOPS_H
#define QTX_IR_QTXOPS_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "qtx/IR/QtxDialect.h"
#include "qtx/IR/QtxTypes.h"

// Generated enum declarations and conversion helpers.
#include "qtx/IR/QtxOpsEnums.h.inc"

// Generated attribute declarations (e.g. `#qtx.round`).
#define GET_ATTRDEF_CLASSES
#include "qtx/IR/QtxOpsAttributes.h.inc"

// Generated operation declarations.
#define GET_OP_CLASSES
#include "qtx/IR/QtxOps.h.inc"

#endif // QTX_IR_QTXOPS_H
