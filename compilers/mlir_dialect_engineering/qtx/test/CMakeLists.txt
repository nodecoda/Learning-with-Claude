configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
  )

set(QTX_TEST_DEPENDS
  FileCheck
  qtx-opt
  )

add_lit_testsuite(check-qtx "Running the qtx regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${QTX_TEST_DEPENDS}
  )
set_target_properties(check-qtx PROPERTIES FOLDER "Tests")

add_lit_testsuites(QTX ${CMAKE_CURRENT_SOURCE_DIR} DEPENDS ${QTX_TEST_DEPENDS})
