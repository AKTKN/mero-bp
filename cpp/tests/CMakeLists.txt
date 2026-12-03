foreach(phase RANGE 1 3)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_phase${phase}.cpp")
    add_executable(test_phase${phase} test_phase${phase}.cpp)
    target_link_libraries(test_phase${phase} PRIVATE mero_core)
    add_test(NAME phase${phase} COMMAND test_phase${phase})
  endif()
endforeach()

if(TARGET test_phase3)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_FOUND)
    foreach(tier tiny historical)
      add_test(NAME golden_${tier}
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/run_core_fixtures.py"
                "$<TARGET_FILE:test_phase3>" "${PROJECT_SOURCE_DIR}/tests/fixtures" --tier ${tier})
    endforeach()
    set_tests_properties(golden_historical PROPERTIES LABELS regression TIMEOUT 600)
  endif()
endif()
