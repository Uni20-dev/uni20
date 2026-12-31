#include <iostream>
#include <stdexcept>
#include <uni20/core/math.hpp>
#include <uni20/linalg/ops/gemm.hpp>
#include <uni20/tensor/tensor.hpp>

int main()
{
  using namespace uni20;
  auto const low = Precision::bits(128), high = Precision::bits(256);
  auto const angle = uni20::pi<mpreal>.at(low);
  auto const coupling = mpreal("0.1", high);
  std::cout << "Rounded to 128 bits   " << coupling.at(low) << '\n';

  auto refused = [](auto convert) {
    try
    {
      (void)convert();
      return false;
    }
    catch (std::invalid_argument const& e)
    {
      std::cout << "Refused   " << e.what() << '\n';
      return true;
    }
  };
  if (!refused([&] { return angle.at(high); }) || !refused([&] { return mpreal(0.1, high); })) return 1;

  // Measure the residual of the stored system at higher precision.
  DenseMatrix<mpreal> A(1, 1, low), x(1, 1, low), b(1, 1, low);
  A[0, 0] = mpreal{3};
  x[0, 0] = mpreal(1, low) / 3;
  b[0, 0] = mpreal{1};
  auto r = at_precision(assume_exact(b), high);
  linalg::gemm(r, -1, assume_exact(A), assume_exact(x), 1, high);
  std::cout << "Residual of the stored values at 256 bits   " << r[0, 0] << '\n';
  return r[0, 0] == 1 - 3 * assume_exact(mpreal(x[0, 0])).at(high) && r[0, 0] != 0 ? 0 : 1;
}
