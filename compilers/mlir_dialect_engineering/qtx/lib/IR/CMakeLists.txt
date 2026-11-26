add_mlir_dialect_library(MLIRQtxIR
  QtxDialect.cpp
  QtxTypes.cpp
  QtxOps.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/qtx/IR

  DEPENDS
  MLIRQtxOpsIncGen
  MLIRQtxOpsEnumsIncGen
  MLIRQtxOpsAttributesIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRArithDialect
  MLIRInferTypeOpInterface
  MLIRSideEffectInterfaces
  )
