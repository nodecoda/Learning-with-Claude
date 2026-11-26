add_mlir_dialect(QtxOps qtx)

set(LLVM_TARGET_DEFINITIONS QtxOps.td)
mlir_tablegen(QtxOpsAttributes.h.inc -gen-attrdef-decls -attrdefs-dialect=qtx)
mlir_tablegen(QtxOpsAttributes.cpp.inc -gen-attrdef-defs -attrdefs-dialect=qtx)
add_public_tablegen_target(MLIRQtxOpsAttributesIncGen)

mlir_tablegen(QtxOpsEnums.h.inc -gen-enum-decls)
mlir_tablegen(QtxOpsEnums.cpp.inc -gen-enum-defs)
add_public_tablegen_target(MLIRQtxOpsEnumsIncGen)

add_mlir_doc(QtxDialect QtxDialect Qtx/ -gen-dialect-doc)
add_mlir_doc(QtxOps QtxOps Qtx/ -gen-op-doc)
