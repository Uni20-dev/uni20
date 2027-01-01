#include "krylov_precision.hpp"
#include <uni20/krylov/tridiagonal.hpp>

#include <gtest/gtest.h>

#include <array>
#include <span>
#include <vector>

namespace
{

UNI20_PRECISION_TEST_FOR(SymmetricTridiagonalView, IndexesDiagonalOffdiagonalAndZeros, KrylovCases::Real)
{
  using C = TypeParam;
  using R = typename C::real_type;
  std::array<R, 4> diagonal{C::real(1), C::real(2), C::real(3), C::real(4)};
  std::array<R, 3> offdiagonal{C::real(1) / C::real(2), C::real(1) / C::real(4), C::real(1) / C::real(8)};

  auto matrix = uni20::krylov::symmetric_tridiagonal(std::span<R const>(diagonal), std::span<R const>(offdiagonal));

  EXPECT_EQ(matrix.size(), 4);
  EXPECT_FALSE(matrix.empty());
  EXPECT_EQ((matrix[0, 0]), C::real(1));
  EXPECT_EQ((matrix[3, 3]), C::real(4));
  EXPECT_EQ((matrix[0, 1]), C::real(1) / C::real(2));
  EXPECT_EQ((matrix[1, 0]), C::real(1) / C::real(2));
  EXPECT_EQ((matrix[2, 3]), C::real(1) / C::real(8));
  EXPECT_EQ((matrix[3, 2]), C::real(1) / C::real(8));
  EXPECT_EQ((matrix[0, 2]), C::real(0));
  EXPECT_EQ((matrix[3, 0]), C::real(0));
}

TEST(SymmetricTridiagonalView, RejectsInvalidShape)
{
  std::array<double, 3> diagonal{1.0, 2.0, 3.0};
  std::array<double, 3> too_long{0.5, 0.25, 0.125};
  std::array<double, 1> too_short{0.5};
  std::array<double, 1> nonempty_offdiagonal{0.5};

  EXPECT_DEATH((void)(uni20::krylov::symmetric_tridiagonal(std::span<double const>(diagonal),
                                                           std::span<double const>(too_long))),
               "PRECONDITION");
  EXPECT_DEATH((void)(uni20::krylov::symmetric_tridiagonal(std::span<double const>(diagonal),
                                                           std::span<double const>(too_short))),
               "PRECONDITION");
  EXPECT_DEATH((void)(uni20::krylov::symmetric_tridiagonal(std::span<double const>(),
                                                           std::span<double const>(nonempty_offdiagonal))),
               "PRECONDITION");
}

TEST(SymmetricTridiagonalView, RejectsOutOfRangeIndex)
{
  std::array<double, 2> diagonal{1.0, 2.0};
  std::array<double, 1> offdiagonal{0.5};
  auto matrix =
      uni20::krylov::symmetric_tridiagonal(std::span<double const>(diagonal), std::span<double const>(offdiagonal));

  EXPECT_DEATH((void)(matrix[2, 0]), "PRECONDITION");
  EXPECT_DEATH((void)(matrix[0, 2]), "PRECONDITION");
}

UNI20_PRECISION_TEST_FOR(SymmetricTridiagonalMatrix, OwnsMutableFixedSizeStorage, KrylovCases::Real)
{
  using C = TypeParam;
  using R = typename C::real_type;
  uni20::krylov::symmetric_tridiagonal_matrix<R> matrix(3);
  matrix.diagonal[0] = C::real(1);
  matrix.diagonal[1] = C::real(2);
  matrix.diagonal[2] = C::real(3);
  matrix.offdiagonal[0] = C::real(1) / C::real(2);
  matrix.offdiagonal[1] = C::real(1) / C::real(4);

  EXPECT_EQ(matrix.size(), 3);
  EXPECT_EQ((matrix[0, 0]), C::real(1));
  EXPECT_EQ((matrix[1, 2]), C::real(1) / C::real(4));
  EXPECT_EQ((matrix.view()[2, 1]), C::real(1) / C::real(4));

  auto const gap = C::gap();
  matrix.diagonal[1] = C::real(1) + gap;
  matrix.offdiagonal[0] = gap;
  expect_equal(matrix[1, 1], C::real(1) + gap);
  expect_equal(matrix.view()[0, 1], gap);
  expect_equal(matrix.view()[1, 0], gap);
}

UNI20_PRECISION_TEST_FOR(SymmetricTridiagonalMatrix, CopyAndMoveRebindSpansToOwnedStorage, KrylovCases::Real)
{
  using C = TypeParam;
  using R = typename C::real_type;
  uni20::krylov::symmetric_tridiagonal_matrix<R> original(2);
  original.diagonal[0] = C::real(1);
  original.diagonal[1] = C::real(2);
  original.offdiagonal[0] = C::real(1) / C::real(2);

  uni20::krylov::symmetric_tridiagonal_matrix<R> copied(original);
  original.diagonal[0] = C::real(10);
  original.offdiagonal[0] = C::real(7);

  EXPECT_EQ((copied[0, 0]), C::real(1));
  EXPECT_EQ((copied[0, 1]), C::real(1) / C::real(2));

  uni20::krylov::symmetric_tridiagonal_matrix<R> moved(std::move(copied));
  EXPECT_EQ((moved[0, 0]), C::real(1));
  EXPECT_EQ((moved[0, 1]), C::real(1) / C::real(2));
  moved.diagonal[0] = C::real(11);
  moved.offdiagonal[0] = C::real(8);
  EXPECT_EQ((moved[0, 0]), C::real(11));
  EXPECT_EQ((moved[1, 0]), C::real(8));
}

} // namespace
