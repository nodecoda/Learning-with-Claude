add_mlir_library(MLIRQtxToLinalg
  QtxToLinalg.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/qtx/Conversion

  LINK_LIBS PUBLIC
  MLIRQtxIR
  MLIRArithDialect
  MLIRFuncDialect
  MLIRFuncTransforms
  MLIRLinalgDialect
  MLIRTensorDialect
  MLIRPass
  MLIRTransforms
  )
