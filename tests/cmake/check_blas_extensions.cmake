foreach(case IN ITEMS enabled disabled missing_headers wrong_vendor without_blas mixed wrong_width runtime_width
    parent_auto parent_on parent_off parent_opaque_auto parent_opaque_on imported_alias_auto imported_alias_on imported_alias_off
    headers_direct headers_transitive headers_fallback headers_conditional headers_fallback_conditional
    headers_ilp64_multiarch header_width_auto header_width_on single_release multi_plain multi_config_auto multi_config_on
    mkl_layer_sequential mkl_layer_tbb_thread mkl_layer_intel_thread mkl_layer_gnu_thread mkl_layer_missing_setter)
  set(generator_args "")
  if(case MATCHES "^multi_")
    set(generator_args -G "Ninja Multi-Config")
  elseif(case STREQUAL "single_release")
    set(generator_args -G Ninja -DCMAKE_BUILD_TYPE=Release)
  endif()
  execute_process(COMMAND "${CMAKE_COMMAND}" --fresh ${generator_args}
    -S "${CMAKE_CURRENT_LIST_DIR}/blas_extensions" -B "${test_binary_dir}/${case}"
    "-DUNI20_SOURCE_DIR=${UNI20_SOURCE_DIR}" "-Dcase=${case}"
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
  if(case STREQUAL "wrong_vendor" OR case STREQUAL "without_blas")
    set(expected "requires usable")
  elseif(case STREQUAL "mkl_layer_missing_setter")
    set(expected "mkl_set_num_threads_local")
  elseif(case STREQUAL "multi_config_on")
    set(expected "configuration-dependent BLAS::BLAS")
  elseif(case STREQUAL "parent_opaque_on")
    set(expected "parent-owned BLAS::BLAS")
  elseif(case STREQUAL "mixed")
    set(expected "Conflicting BLAS providers")
  elseif(case MATCHES "width$" OR case STREQUAL "header_width_on")
    set(expected "integer ABI")
  else()
    set(expected "")
  endif()
  if(expected)
    if(result EQUAL 0 OR NOT error MATCHES "${expected}")
      message(FATAL_ERROR "${case}: expected '${expected}': ${output}\n${error}")
    endif()
  elseif(case STREQUAL "multi_config_auto" AND NOT error MATCHES "configuration-dependent BLAS::BLAS")
    message(FATAL_ERROR "${case}: missing warning: ${error}")
  elseif(NOT result EQUAL 0)
    message(FATAL_ERROR "${case}: ${output}\n${error}")
  endif()
  if(case MATCHES "^(single_release|multi_config_auto)$")
    execute_process(COMMAND "${CMAKE_COMMAND}" --build "${test_binary_dir}/${case}"
      --config Release --target consumer COMMAND_ERROR_IS_FATAL ANY)
  endif()
endforeach()
