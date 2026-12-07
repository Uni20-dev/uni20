
# src/uni20/async/CMakeLists.txt

# Carry the startup check through static libraries to the final executable or module.
add_library(uni20_tbb_runtime_check OBJECT tbb_runtime.cpp)
if(UNI20_ENABLE_DISPATCH_DIAGNOSTICS)
  target_compile_definitions(uni20_tbb_runtime_check PRIVATE UNI20_TBB_PROFILE_CONTEXT=1)
endif()
set_target_properties(uni20_tbb_runtime_check PROPERTIES POSITION_INDEPENDENT_CODE ON)
# A parent can build oneTBB without marking its headers as system includes.
target_include_directories(uni20_tbb_runtime_check SYSTEM PRIVATE
  "$<TARGET_PROPERTY:TBB::tbb,INTERFACE_INCLUDE_DIRECTORIES>")
target_link_libraries(uni20_tbb_runtime_check PUBLIC TBB::tbb ${CMAKE_DL_LIBS})
add_library(uni20_tbb INTERFACE)
target_link_libraries(uni20_tbb INTERFACE uni20_tbb_runtime_check $<TARGET_OBJECTS:uni20_tbb_runtime_check>)

if(UNI20_TBB_SOURCE STREQUAL "fetched" AND TARGET tbbmalloc)
  target_compile_definitions(uni20_tbb_runtime_check PRIVATE UNI20_LINK_TBBMALLOC)
  target_link_libraries(uni20_tbb_runtime_check PUBLIC TBB::tbbmalloc)
endif()

if(UNI20_DEBUG_ASYNC_TASKS)
    find_package(Threads REQUIRED)
    add_library(uni20_async)
    target_sources(uni20_async PRIVATE task_registry_debug.cpp)
    target_link_libraries(uni20_async PUBLIC uni20_common Threads::Threads)
    target_compile_definitions(uni20_async PUBLIC TBB_PREVIEW_PARALLEL_PHASE=1)
else()
  add_library(uni20_async INTERFACE)
  target_link_libraries(uni20_async INTERFACE uni20_common)
  target_compile_definitions(uni20_async INTERFACE TBB_PREVIEW_PARALLEL_PHASE=1)
endif()
