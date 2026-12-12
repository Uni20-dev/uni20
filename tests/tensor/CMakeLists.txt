# tests/tensor/CMakeLists.txt

if(UNI20_HAS_MPREAL)
  add_test_module(tensor_precision SOURCES test_tensor_precision.cpp LIBS uni20_common uni20_core uni20_linalg
                                   uni20_async)
endif()

add_test_module(tensor
  SOURCES
    test_tensor.cpp
    test_tensor_conjugate.cpp
    test_tensor_output.cpp
    test_tensor_initialization.cpp
    test_tensor_permute.cpp
    test_tensor_strings.cpp
  LIBS uni20_common uni20_core uni20_linalg
)

add_test_module(tensor_async
  SOURCES test_tensor_async.cpp test_tensor_permute_async.cpp
  LIBS uni20_linalg uni20_async
)
