cmake_minimum_required(VERSION 3.20.0)
project(qtx-dialect LANGUAGES CXX C)

set(CMAKE_BUILD_WITH_INSTALL_NAME_DIR ON)

set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard to conform to")

if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  message(FATAL_ERROR "qtx is an out-of-tree project; configure it with "
                      "-S <qtx source dir>")
endif()

find_package(MLIR REQUIRED CONFIG)

# Define the default arguments to use by `lit` when testing.
set(LLVM_LIT_ARGS "-sv" CACHE STRING "Default options for lit")

message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

# LLVM_DEFINITIONS is a space-separated string of command-line flags, so split
# it into a CMake list before passing it to add_definitions().
separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
add_definitions(${LLVM_DEFINITIONS_LIST})

include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

option(QTX_ENABLE_TESTS "Build the qtx regression test suite" ON)

set(QTX_SOURCE_DIR ${PROJECT_SOURCE_DIR})
set(QTX_BINARY_DIR ${PROJECT_BINARY_DIR})

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${QTX_SOURCE_DIR}/include)
include_directories(${QTX_BINARY_DIR}/include)
link_directories(${LLVM_BUILD_LIBRARY_DIR})

add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(tools/qtx-opt)
if(QTX_ENABLE_TESTS)
  add_subdirectory(test)
endif()
