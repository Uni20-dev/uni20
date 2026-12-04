// This translation unit must exercise the consumer header independently of
// the translation unit that initializes the default debug scheduler.
#include <uni20/tensor/copy.hpp>

#include <gtest/gtest.h>

namespace
{
double const last_element = [] {
  uni20::Tensor<double, 1> input(20001), output(20001);
  input[20000] = 7;
  uni20::copy(output, input);
  return output[20000];
}();

TEST(TiledPermutation, CopiesBeforeMain) { EXPECT_EQ(last_element, 7); }
} // namespace
