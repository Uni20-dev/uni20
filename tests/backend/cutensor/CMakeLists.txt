add_test_module(cutensor SOURCES test_contraction.cpp test_reduction.cpp test_arithmetic_permutation.cpp LIBS uni20_linalg uni20_async TBB::tbb)
