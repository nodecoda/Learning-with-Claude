//===- qtx-opt.cpp - The qtx optimizer driver ----------------------------===//
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/DialectRegistry.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "qtx/Conversion/QtxToLinalg.h"
#include "qtx/IR/QtxDialect.h"

int main(int argc, char **argv) {
  mlir::registerAllPasses();
  mlir::qtx::registerQtxToLinalgPass();

  mlir::DialectRegistry registry;
  // Register the qtx dialect and all core dialects so that tests can compose
  // qtx with the rest of MLIR (func, arith, linalg, tensor, ...).
  mlir::registerAllDialects(registry);
  registry.insert<mlir::qtx::QtxDialect>();

  return mlir::asMainReturnCode(mlir::MlirOptMain(
      argc, argv, "qtx optimizer driver\n", registry));
}
