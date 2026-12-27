# src/uni20/symmetry/CMakeLists.txt

add_library(uni20_symmetry STATIC charge_arithmetic.cpp charge_packing.cpp bounded_cantor_packing.cpp exact_symbol.cpp symbols.cpp su2.cpp)

target_link_libraries(uni20_symmetry
    PUBLIC
        uni20_async
        uni20_common
        uni20_core
        uni20_linalg
)
