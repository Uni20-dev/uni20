#include <iostream>
#include <stdexcept>
#include <uni20/core/math.hpp>
#include <uni20/tensor/tensor.hpp>

int main()
{
  using namespace uni20;
  using namespace uni20::literals;
  auto p = Precision::bits(256), low = Precision::bits(3);
  DenseMatrix<mpreal> values(2, 2, p);
  values[0, 0] = mpreal("1.125", p);
  values[1, 0] = mpreal("1.375", p);
  values[0, 1] = mpreal{1} / mpreal{3}; // An exact value is rounded into the element.
  bool rejected = false;
  try
  {
    values[1, 1] = mpreal("0.5", low);
  }
  catch (std::invalid_argument const&)
  {
    rejected = true;
  }
  auto view = reshape_view(values, 4);
  std::cout << "Every element of a tensor has the precision of the tensor: " << values.default_precision().bit_count()
            << " bits.\n"
            << "The exact value 1/3 was rounded into its element, which has " << values[0, 1].precision().bit_count()
            << " bits.\n"
            << "Storing a 3-bit value was " << (rejected ? "rejected" : "accepted")
            << ": a value of another precision must be converted first.\n"
            << "A view reports the precision of its tensor, " << view.default_precision().bit_count() << " bits.\n";
  auto converted = at_precision(values, low);
  std::cout << "Explicit conversion to 3 bits builds another tensor. It rounds 1.125 to " << converted[0, 0]
            << " and 1.375 to " << converted[1, 0] << " (nearest-even ties).\n"
            << "The source values remain " << values[0, 0] << " and " << values[1, 0] << ".\n";
  return rejected && converted[0, 0] == 1 && converted[1, 0] == 1.5_mp ? 0 : 1;
}
