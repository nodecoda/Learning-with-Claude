// RUN: qtx-opt --show-dialects | FileCheck %s --check-prefix=DIALECTS
// RUN: qtx-opt --help | FileCheck %s --check-prefix=PASSES

// The qtx dialect is registered with the tool.
// DIALECTS: Available Dialects:
// DIALECTS-SAME: qtx

// The conversion pass is registered with the tool.
// PASSES: --convert-qtx-to-linalg
