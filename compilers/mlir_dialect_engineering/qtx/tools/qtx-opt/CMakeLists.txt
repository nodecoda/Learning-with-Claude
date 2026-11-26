set(LIBS
  MLIRQtxIR
  MLIRQtxToLinalg
  MLIROptLib
  MLIRRegisterAllDialects
  MLIRRegisterAllPasses
  )
add_llvm_executable(qtx-opt qtx-opt.cpp)

llvm_update_compile_flags(qtx-opt)
target_link_libraries(qtx-opt PRIVATE ${LIBS})

mlir_check_link_libraries(qtx-opt)
