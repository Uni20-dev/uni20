#include <complex.h>
#include <string_view>

// Some C++ libraries omit I even in GNU mode. Exercise a caller definition there too.
#ifndef I
#define I caller_imaginary_unit
#endif
#define UNI20_TEST_STRING_IMPL(x) #x
#define UNI20_TEST_STRING(x) UNI20_TEST_STRING_IMPL(x)
constexpr std::string_view imaginary_unit_before = UNI20_TEST_STRING(I);

#include <uni20/linalg/linalg.hpp>

static_assert(UNI20_TEST_STRING(I) == imaginary_unit_before);
