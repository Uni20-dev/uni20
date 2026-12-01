# Ask CMake for the objects of the targets declared under tests/ and examples/.
# This includes compile-only OBJECT libraries and generated source files.
function(uni20_collect_header_audit_objects directory output)
  get_property(targets DIRECTORY "${directory}" PROPERTY BUILDSYSTEM_TARGETS)
  set(objects "")
  foreach(target IN LISTS targets)
    get_target_property(type "${target}" TYPE)
    if(type MATCHES "^(EXECUTABLE|STATIC_LIBRARY|SHARED_LIBRARY|MODULE_LIBRARY|OBJECT_LIBRARY)$")
      string(APPEND objects "target ${target}\n$<JOIN:$<TARGET_OBJECTS:${target}>,\n>\n")
    endif()
  endforeach()
  get_property(children DIRECTORY "${directory}" PROPERTY SUBDIRECTORIES)
  foreach(child IN LISTS children)
    uni20_collect_header_audit_objects("${child}" child_objects)
    string(APPEND objects "${child_objects}")
  endforeach()
  set("${output}" "${objects}" PARENT_SCOPE)
endfunction()

cmake_file_api(QUERY API_VERSION 1 CODEMODEL 2)
uni20_collect_header_audit_objects("${PROJECT_SOURCE_DIR}/tests" audit_objects)
if(UNI20_BUILD_EXAMPLES)
  uni20_collect_header_audit_objects("${PROJECT_SOURCE_DIR}/examples" example_objects)
  string(APPEND audit_objects "${example_objects}")
endif()
set(audit_manifest "${PROJECT_BINARY_DIR}/CMakeFiles/cuda-header-objects-$<CONFIG>.txt")
file(GENERATE OUTPUT "${audit_manifest}" CONTENT "${audit_objects}")

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME CudaHeaders.HostTargets
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_LIST_DIR}/check_cuda_headers.py"
    --build "${CMAKE_BINARY_DIR}" --config "$<CONFIG>" --manifest "${audit_manifest}"
    --generator "${CMAKE_GENERATOR}" --make-program "${CMAKE_MAKE_PROGRAM}"
    --includes ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
set_tests_properties(CudaHeaders.HostTargets PROPERTIES LABELS cmake)
