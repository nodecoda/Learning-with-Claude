//===- QtxToLinalg.h - Qtx to linalg conversion -----------------*- C++ -*-===//
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef QTX_CONVERSION_QTXTOLINALG_H
#define QTX_CONVERSION_QTXTOLINALG_H

#include <memory>

namespace mlir {

class Pass;

namespace qtx {

/// Create the pass that lowers `qtx` operations to `linalg` and `arith`.
std::unique_ptr<Pass> createConvertQtxToLinalgPass();

/// Register `-convert-qtx-to-linalg` with the global pass registry.
void registerQtxToLinalgPass();

} // namespace qtx
} // namespace mlir

#endif // QTX_CONVERSION_QTXTOLINALG_H
