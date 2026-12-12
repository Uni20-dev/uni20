#include <gtest/gtest.h>
#include <uni20/async/debug_scheduler.hpp>
#include <uni20/core/math.hpp>
#include <uni20/linalg/async/matrix_norm.hpp>
#include <uni20/linalg/async/reductions.hpp>
#include <uni20/linalg/ops/matrix_norm.hpp>
#include <uni20/tensor/reductions.hpp>
#include <uni20/tensor/tensor.hpp>

#include <algorithm>
#include <concepts>
#include <utility>

using namespace uni20;
using namespace uni20::literals;

TEST(TensorPrecision, ElementsKeepThePrecisionOfTheirTensor)
{
  auto p = Precision::bits(256), q = Precision::bits(80), high = Precision::bits(512);
  DenseMatrix<mpreal> a(2, 3, p);
  EXPECT_EQ(a.default_precision(), p);
  for (auto const& x : a.storage())
  {
    EXPECT_EQ(x, 0);
    EXPECT_EQ(x.precision(), p);
    EXPECT_EQ(x.declared_precision(), p);
  }

  // An exact value is rounded once, to nearest, into the element.
  a[0, 0] = mpreal{1} / mpreal{3};
  EXPECT_EQ((a[0, 0].precision()), p);
  EXPECT_EQ((a[0, 0]), mpreal(mpreal{1} / mpreal{3}, p));
  a[0, 1] = mpreal("0.1", p);
  EXPECT_EQ((a[0, 1]), mpreal("0.1", p));

  // A value of another finite precision is rejected, lower or higher, and the element is unchanged.
  EXPECT_THROW((a[0, 1] = mpreal("0.2", q)), std::invalid_argument);
  EXPECT_THROW((a[0, 1] = mpreal("0.2", high)), std::invalid_argument);
  EXPECT_EQ((a[0, 1]), mpreal("0.1", p));
  a[0, 1] = mpreal("0.2", q).at(p); // An explicit conversion is accepted.
  EXPECT_EQ((a[0, 1].precision()), p);
  EXPECT_EQ((a[0, 1]), mpreal("0.2", q).at(p));

  // Arithmetic is unchanged: an exact operand is neutral and another finite precision is an error.
  a[1, 0] = mpreal(2, p);
  a[1, 0] += mpreal{1};
  a[1, 0] *= mpreal("0.5", p);
  EXPECT_EQ((a[1, 0]), mpreal("1.5", p));
  EXPECT_EQ((a[1, 0].precision()), p);
  EXPECT_THROW((a[1, 0] += mpreal(1, q)), std::invalid_argument);

  // Reshaping keeps the precision.
  a.reset_shape(decltype(a)::extents_type(3, 4));
  EXPECT_EQ(a.default_precision(), p);
  EXPECT_EQ((a[2, 3]), 0);
  EXPECT_EQ((a[2, 3].precision()), p);
  EXPECT_EQ((a[2, 3].declared_precision()), p);
}

TEST(TensorPrecision, CopiesOfElementsAreOrdinaryValues)
{
  auto p = Precision::bits(128), q = Precision::bits(256);
  DenseMatrix<mpreal> a(2, 2, p);
  a[0, 0] = mpreal(3, p);
  a[1, 1] = mpreal(1, p);

  auto x = a[0, 0]; // A copy adopts on assignment, as any value does.
  EXPECT_FALSE(x.declared_precision());
  x = mpreal("0.1", q);
  EXPECT_EQ(x.precision(), q);
  EXPECT_EQ((a[0, 0]), 3);

  mpreal& r = a[0, 0]; // A reference is the element.
  EXPECT_THROW(r = mpreal("0.1", q), std::invalid_argument);
  r = mpreal{7};
  EXPECT_EQ((a[0, 0]), 7);
  EXPECT_EQ((a[0, 0].precision()), p);

  // Moving a value out leaves an unset element that still has the tensor's precision.
  auto moved = std::move(a[0, 0]);
  EXPECT_EQ(moved, 7);
  EXPECT_FALSE(moved.declared_precision());
  EXPECT_FALSE((a[0, 0].initialized()));
  EXPECT_EQ((a[0, 0].declared_precision()), p);
  a[0, 0] = mpreal{2};
  EXPECT_EQ((a[0, 0].precision()), p);

  // A temporary at the element's precision is moved in.
  a[0, 1] = mpreal(5, p) - mpreal{1};
  EXPECT_EQ((a[0, 1]), 4);
  a[1, 0] = mpreal(5, p);

  // Standard algorithms work on elements.
  std::swap(a[0, 0], a[1, 1]);
  EXPECT_EQ((a[0, 0]), 1);
  EXPECT_EQ((a[1, 1]), 2);
  std::sort(a.storage().begin(), a.storage().end());
  EXPECT_TRUE(std::is_sorted(a.storage().begin(), a.storage().end()));
  std::fill(a.storage().begin(), a.storage().end(), mpreal{9});
  for (auto const& value : a.storage())
  {
    EXPECT_EQ(value, 9);
    EXPECT_EQ(value.precision(), p);
  }

  // A swap that would change an element's precision is refused and changes nothing.
  mpreal other("0.5", q);
  EXPECT_THROW((a[0, 0].swap(other)), std::invalid_argument);
  EXPECT_EQ((a[0, 0]), 9);
  EXPECT_EQ(other, mpreal("0.5", q));
  EXPECT_EQ(other.precision(), q);
  mpreal exact{4}; // An exact value can be swapped in: it is rounded, and the old value moves out.
  a[0, 0].swap(exact);
  EXPECT_EQ((a[0, 0]), 4);
  EXPECT_EQ((a[0, 0].precision()), p);
  EXPECT_EQ(exact, 9);
}

namespace
{
// Two ordinary values swap everything. An element keeps the precision of its tensor, so a swap that
// would change it is refused.
template <class S> void check_swaps()
{
  auto p = Precision::bits(128), q = Precision::bits(256);
  auto const at = [](int value, Precision precision) { return scalar_at_precision<S>(value, precision); };

  // Two ordinary values exchange their values and their precisions, by every spelling.
  S x = at(3, p), y = at(5, q);
  std::swap(x, y);
  EXPECT_EQ(x, at(5, q));
  EXPECT_EQ(precision_of(x), q);
  EXPECT_EQ(y, at(3, p));
  EXPECT_EQ(precision_of(y), p);
  std::ranges::swap(x, y);
  EXPECT_EQ(precision_of(x), p);
  EXPECT_EQ(precision_of(y), q);
  x.swap(y);
  EXPECT_EQ(precision_of(x), q);
  EXPECT_EQ(precision_of(y), p);

  DenseMatrix<S> a(2, 2, p), same(2, 2, p), wide(2, 2, q);
  for (auto& value : a.storage())
    value = S{9};
  for (auto& value : same.storage())
    value = S{2};
  for (auto& value : wide.storage())
    value = S{7};

  // Elements at one precision swap, within a tensor and between two, also through the generic
  // std::swap.
  a[0, 0] = S{1};
  std::swap(a[0, 0], a[1, 1]);
  EXPECT_EQ((a[0, 0]), S{9});
  EXPECT_EQ((a[1, 1]), S{1});
  std::swap_ranges(a.storage().begin(), a.storage().end(), same.storage().begin());
  EXPECT_EQ((a[0, 0]), S{2});
  EXPECT_EQ((same[1, 1]), S{1});
  std::swap(a[0, 0], same[1, 1]);
  EXPECT_EQ((a[0, 0]), S{1});
  EXPECT_EQ((same[1, 1]), S{2});

  // An element and a value at its precision.
  S value = at(4, p);
  std::swap(a[0, 0], value);
  EXPECT_EQ((a[0, 0]), S{4});
  EXPECT_EQ(value, S{1});

  // An element and an exact value: the element takes it rounded, and its old value moves out.
  S exact{6};
  std::swap(a[0, 1], exact);
  EXPECT_EQ((a[0, 1]), S{6});
  EXPECT_EQ((precision_of(a[0, 1])), p);
  EXPECT_EQ(exact, S{2});
  EXPECT_EQ(precision_of(exact), p);

  // A swap that would change an element's precision is refused, with a value or with an element
  // of a tensor at another precision. Every spelling that finds the type's own swap checks before
  // it changes anything.
  S other = at(5, q);
  auto const expect_unchanged = [&] {
    EXPECT_EQ((a[0, 0]), S{4});
    EXPECT_EQ((precision_of(a[0, 0])), p);
    EXPECT_EQ((a[0, 1]), S{6});
    EXPECT_EQ(other, at(5, q));
    EXPECT_EQ(precision_of(other), q);
    for (auto const& element : wide.storage())
    {
      EXPECT_EQ(element, S{7});
      EXPECT_EQ(precision_of(element), q);
    }
  };
  EXPECT_THROW((a[0, 0].swap(other)), std::invalid_argument);
  EXPECT_THROW(other.swap(a[0, 0]), std::invalid_argument);
  EXPECT_THROW(std::ranges::swap(a[0, 0], other), std::invalid_argument);
  EXPECT_THROW(std::ranges::swap(other, a[0, 0]), std::invalid_argument);
  EXPECT_THROW(std::ranges::swap(a[0, 0], wide[0, 0]), std::invalid_argument);
  EXPECT_THROW(
      {
        using std::swap;
        swap(a[0, 0], other);
      },
      std::invalid_argument);
  EXPECT_THROW(std::swap_ranges(a.storage().begin(), a.storage().end(), wide.storage().begin()), std::invalid_argument);
  EXPECT_THROW(std::iter_swap(a.storage().begin(), wide.storage().begin()), std::invalid_argument);
  expect_unchanged();

  // An element of an exact tensor cannot take an approximation, so it swaps only with exact values
  // and with other elements of exact tensors.
  DenseMatrix<S> rational(2, 2, Precision::exact());
  auto const restore = [&] {
    a[0, 0] = S{4};
    wide[0, 0] = S{7};
    rational[0, 0] = S{3};
    other = at(5, q);
  };
  restore();
  EXPECT_THROW(std::ranges::swap(a[0, 0], rational[0, 0]), std::invalid_argument);
  EXPECT_THROW(std::ranges::swap(rational[0, 0], a[0, 0]), std::invalid_argument);
  EXPECT_THROW(std::ranges::swap(rational[0, 0], other), std::invalid_argument);
  EXPECT_THROW(std::ranges::swap(other, rational[0, 0]), std::invalid_argument);
  expect_unchanged();
  EXPECT_EQ((rational[0, 0]), S{3});
  EXPECT_TRUE((rational[0, 0].is_exact()));
  S whole{8};
  std::ranges::swap(rational[0, 0], whole);
  EXPECT_EQ((rational[0, 0]), S{8});
  EXPECT_EQ(whole, S{3});
  std::ranges::swap(rational[0, 0], rational[1, 1]);
  EXPECT_EQ((rational[1, 1]), S{8});
  EXPECT_TRUE((rational[1, 1].is_exact()));

  // A qualified std::swap(x, y) is the generic exchange through a temporary: tmp = move(x), then
  // x = move(y), then y = move(tmp). It cannot check first. It is refused in the same cases, but
  // only after it has moved values, and one value is lost.
  //
  // The first assignment is refused, because x is an element that cannot take the value of y:
  // x is left unset, with its precision, and y is unchanged.
  restore();
  EXPECT_THROW(std::swap(a[0, 0], other), std::invalid_argument);
  EXPECT_FALSE((a[0, 0].initialized()));
  EXPECT_EQ((a[0, 0].declared_precision()), p);
  EXPECT_EQ(other, at(5, q));
  EXPECT_EQ(precision_of(other), q);
  restore();
  EXPECT_THROW(std::swap(a[0, 0], wide[0, 0]), std::invalid_argument);
  EXPECT_FALSE((a[0, 0].initialized()));
  EXPECT_EQ((wide[0, 0]), S{7});
  EXPECT_EQ((precision_of(wide[0, 0])), q);
  restore();
  EXPECT_THROW(std::swap(rational[0, 0], a[0, 0]), std::invalid_argument);
  EXPECT_FALSE((rational[0, 0].initialized()));
  EXPECT_EQ((rational[0, 0].declared_precision()), Precision::exact());
  EXPECT_EQ((a[0, 0]), S{4});
  EXPECT_EQ((precision_of(a[0, 0])), p);
  restore();
  EXPECT_THROW(std::swap(rational[0, 0], other), std::invalid_argument);
  EXPECT_FALSE((rational[0, 0].initialized()));
  EXPECT_EQ(other, at(5, q));
  EXPECT_EQ(precision_of(other), q);

  // The second assignment is refused, because y is an element that cannot take the old value of
  // x: x holds the old value of y, rounded if x is an element, and y is left unset.
  restore();
  EXPECT_THROW(std::swap(other, a[0, 0]), std::invalid_argument);
  EXPECT_EQ(other, S{4});
  EXPECT_EQ(precision_of(other), p);
  EXPECT_FALSE((a[0, 0].initialized()));
  EXPECT_EQ((a[0, 0].declared_precision()), p);
  restore();
  EXPECT_THROW(std::swap(a[0, 0], rational[0, 0]), std::invalid_argument);
  EXPECT_EQ((a[0, 0]), S{3});
  EXPECT_EQ((precision_of(a[0, 0])), p);
  EXPECT_FALSE((rational[0, 0].initialized()));
  restore();
  EXPECT_THROW(std::swap(other, rational[0, 0]), std::invalid_argument);
  EXPECT_EQ(other, S{3});
  EXPECT_TRUE(other.is_exact());
  EXPECT_FALSE((rational[0, 0].initialized()));
  restore();
  expect_unchanged();
}
} // namespace

TEST(TensorPrecision, ASwapNeverChangesThePrecisionOfAnElement)
{
  check_swaps<mpreal>();
  check_swaps<complex<mpreal>>();
}

TEST(TensorPrecision, ExactTensorsHoldOnlyExactValues)
{
  auto p = Precision::bits(64);
  DenseMatrix<mpreal> a(2, 2, Precision::exact());
  a[0, 0] = mpreal{1} / mpreal{3};
  EXPECT_TRUE((a[0, 0].is_exact()));
  EXPECT_THROW((a[0, 1] = mpreal("0.1", p)), std::invalid_argument);
  EXPECT_THROW((a[0, 0] += mpreal("0.1", p)), std::invalid_argument);
  EXPECT_EQ((a[0, 0]), mpreal{1} / mpreal{3});
  EXPECT_TRUE((a[0, 1].is_exact()));
  EXPECT_EQ((a[0, 1]), 0);
}

TEST(TensorPrecision, UnsetStorageAndEmptyShapesCarryThePrecision)
{
  auto p = Precision::bits(256);
  DenseMatrix<mpreal> a(uninitialized, 2, 3, p);
  EXPECT_FALSE((a[1, 2].initialized()));
  EXPECT_EQ((a[1, 2].declared_precision()), p);
  EXPECT_EQ(a.default_precision(), p);
  a[1, 2] = mpreal(7, p);
  a[0, 1] = mpreal{5}; // An unset element takes its precision from the tensor.
  EXPECT_EQ((a[0, 1].precision()), p);
  auto copy = a;
  EXPECT_EQ((copy[1, 2]), 7);
  EXPECT_FALSE((copy[0, 0].initialized()));
  EXPECT_EQ((copy[0, 0].declared_precision()), p);
  EXPECT_EQ(copy.default_precision(), p);
  DenseMatrix<mpreal> empty(0, 3, p);
  EXPECT_EQ(empty.default_precision(), p);
  auto moved = std::move(empty);
  EXPECT_EQ(moved.default_precision(), p);
  ScalarTensor<mpreal> scalar(p);
  EXPECT_EQ(scalar[], 0);
  EXPECT_EQ(scalar.default_precision(), p);
  HostBuffer<mpreal> buffer(1, StorageInitialization::Zero, p);
  buffer[0] = mpreal(3, p);
  buffer.resize(4, StorageInitialization::Zero);
  EXPECT_EQ(buffer[0], 3);
  EXPECT_EQ(buffer[3], 0);
  EXPECT_EQ(buffer[3].precision(), p);
  EXPECT_EQ(buffer[3].declared_precision(), p);
  HostBuffer<mpreal> filled(3, mpreal("0.5", p)); // The fill value gives the precision.
  EXPECT_EQ(filled.default_precision(), p);
  EXPECT_EQ(filled[2].declared_precision(), p);
}

TEST(TensorPrecision, TensorsWithoutAPrecisionHoldOrdinaryValues)
{
  auto check = []<class S>() {
    auto q = Precision::bits(80), high = Precision::bits(128);
    DenseMatrix<S> a;
    using Extents = typename decltype(a)::extents_type;
    a.reset_shape(uninitialized, Extents(2, 3));
    EXPECT_FALSE(a.default_precision_if_set());
    for (auto const& value : a.storage())
    {
      EXPECT_FALSE(value.initialized());
      EXPECT_FALSE(value.declared_precision());
    }
    // Its elements adopt on assignment, and nothing guarantees a common precision.
    a[0, 0] = S(mpreal(1, q));
    a[0, 0] = S(mpreal(2, high));
    EXPECT_EQ((precision_of(S(a[0, 0]))), high);
    // Ordinary zero initialization needs a precision, and failure preserves a.
    EXPECT_THROW(a.reset_shape(Extents(3, 4)), std::logic_error);
    EXPECT_EQ(a.extent(0), 2);
    EXPECT_EQ(a.extent(1), 3);
    a.reset_shape(uninitialized, Extents(0, 3));
    EXPECT_FALSE(a.default_precision_if_set());

    // A tensor built with a precision keeps it through an uninitialized reset.
    for (auto p : {Precision::exact(), Precision::bits(80)})
    {
      DenseMatrix<S> b(0, 3, p);
      b.reset_shape(uninitialized, Extents(1, 2));
      EXPECT_EQ(b.default_precision(), p);
      for (auto const& value : b.storage())
      {
        EXPECT_FALSE(value.initialized());
        EXPECT_EQ(value.declared_precision(), p);
      }
    }
  };
  check.operator()<mpreal>();
#if UNI20_HAS_MPREAL
  check.operator()<complex<mpreal>>();
#endif
}

#if UNI20_HAS_MPREAL
TEST(TensorPrecision, ViewsFollowTheirTensorAndMaterializationCopiesThePrecision)
{
  auto p = Precision::bits(256), q = Precision::bits(80);
  DenseMatrix<complex<mpreal>> a(2, 3, p);
  a[0, 0] = complex<mpreal>("1", "2", p);
  auto c = conj(a);
  auto r = reshape_view(a, 6);
  EXPECT_EQ(c.default_precision(), p);
  EXPECT_EQ(r.default_precision(), p);

  // A view writes into the elements of its tensor.
  r[1] = complex<mpreal>(mpreal{3}, mpreal{4});
  EXPECT_EQ((a[1, 0].precision()), p);
  EXPECT_THROW((r[1] = complex<mpreal>("1", "2", q)), std::invalid_argument);
  EXPECT_EQ((a[1, 0]), complex<mpreal>("3", "4", p));

  // An operation that prepares the tensor as its output at another precision changes it, and
  // its views follow. The values it held are discarded.
  prepare_output(a, a.extents(), q);
  EXPECT_EQ(a.default_precision(), q);
  EXPECT_FALSE((a[0, 0].initialized()));
  for (auto& value : a.storage())
    value = complex<mpreal>{};
  a[0, 0] = complex<mpreal>("1", "2", q);
  EXPECT_EQ((a[0, 0].precision()), q);
  EXPECT_EQ(c.default_precision(), q);
  EXPECT_EQ(r.default_precision(), q);
  auto twice = conj(c);
  EXPECT_EQ(twice.default_precision(), q);
  auto copy = Tensor(c);
  EXPECT_EQ(copy.default_precision(), q);
  EXPECT_EQ((copy[0, 0]), complex<mpreal>("1", "-2", q));
  EXPECT_EQ((copy[0, 0].declared_precision()), q);
  auto nested = conj(r);
  auto restored = conj(nested);
  prepare_output(a, a.extents(), p);
  EXPECT_EQ(nested.default_precision(), p);
  EXPECT_EQ(restored.default_precision(), p);
  EXPECT_EQ(copy.default_precision(), q); // A materialized tensor owns its precision.
  for (auto& value : a.storage())
    value = complex<mpreal>("5", "6", p);
  auto flat = reshape(std::move(a), 6);
  EXPECT_EQ(flat.default_precision(), p);
  EXPECT_EQ(flat[0].precision(), p);
}
#endif

TEST(TensorPrecision, RealViewsFollowTheirTensor)
{
  auto p = Precision::bits(256), q = Precision::bits(80);
  DenseMatrix<mpreal> a(2, 3, p);
  auto const& c = conj(a);
  IndirectReshapedTensorView<DenseMatrix<mpreal>, uni20::layout_left, int> r(a, 6);
  auto flat = [&a] {
    auto transposed = permute<1, 0>(a);
    return reshape_view_right(transposed, 6);
  }();
  prepare_output(a, a.extents(), q);
  EXPECT_EQ(c.default_precision(), q);
  EXPECT_EQ(r.default_precision(), q);
  EXPECT_EQ(flat.default_precision(), q);
  auto copy = Tensor(r);
  EXPECT_EQ(copy.default_precision(), q);
  auto deferred = ConstTensorView<DenseMatrix<mpreal>>(&a);
  EXPECT_EQ(deferred.default_precision_if_set(), q);
  prepare_output(a, a.extents(), p);
  EXPECT_EQ(deferred.default_precision(), p);
  EXPECT_EQ(r.default_precision(), p);
  EXPECT_EQ(flat.default_precision(), p);
  EXPECT_EQ(copy.default_precision(), q);

  DenseMatrix<mpreal> empty;
  auto const& empty_view = conj(empty);
  EXPECT_FALSE(empty_view.default_precision_if_set());
  EXPECT_THROW((void)empty_view.default_precision(), std::logic_error);
  prepare_output(empty, empty.extents(), q);
  EXPECT_EQ(empty_view.default_precision(), q);
}

TEST(TensorPrecision, ConversionBuildsAnotherTensor)
{
  auto p = Precision::bits(256), low = Precision::bits(3);
  DenseMatrix<mpreal> a(2, 2, p);
  a[0, 0] = mpreal("1.125", p);
  a[1, 0] = mpreal("1.375", p);
  auto b = at_precision(a, low);
  EXPECT_EQ((a[0, 0]), 1.125_mp);
  EXPECT_EQ(a.default_precision(), p);
  EXPECT_EQ((b[0, 0]), 1);
  EXPECT_EQ((b[1, 0]), 1.5_mp);
  EXPECT_EQ(b.default_precision(), low);
  for (auto const& value : b.storage())
  {
    EXPECT_EQ(value.precision(), low);
    EXPECT_EQ(value.declared_precision(), low);
  }
  EXPECT_THROW((void)common_default_precision(a, b), std::invalid_argument);

  // Converting back up cannot restore the digits that were rounded away.
  auto c = at_precision(b, p);
  EXPECT_EQ(common_default_precision(a, c), p);
  EXPECT_EQ((c[1, 0]), 1.5_mp);
  EXPECT_EQ((c[1, 0].precision()), p);

  // An unset element has no value to convert, and an approximation cannot become exact.
  DenseMatrix<mpreal> unset(uninitialized, 1, 1, p);
  EXPECT_THROW((void)at_precision(unset, low), std::logic_error);
  EXPECT_THROW((void)at_precision(a, Precision::exact()), std::invalid_argument);
  EXPECT_EQ(a.default_precision(), p);
}

TEST(TensorPrecision, OutputPreparationGivesAnOwningOutputThePrecisionAndRejectsAViewAtAnother)
{
  auto p = Precision::bits(256), q = Precision::bits(80);
  DenseMatrix<mpreal> a(2, 2, p);
  a[0, 0] = mpreal("0.1", p);
  auto* original = a.storage().data();
  prepare_output(a, a.extents(), p);
  EXPECT_EQ((a[0, 0]), mpreal("0.1", p)); // The same precision retains the values.
  prepare_output(a, a.extents(), q);
  EXPECT_EQ(a.storage().data(), original); // The storage is reused.
  EXPECT_EQ(a.default_precision(), q);
  EXPECT_FALSE((a[0, 0].initialized())); // Values at another precision are discarded.
  EXPECT_EQ((a[0, 0].declared_precision()), q);
  a[0, 0] = mpreal{1} / mpreal{3};
  EXPECT_EQ((a[0, 0].precision()), q);
  // An output that held approximations can take exact results.
  prepare_output(a, a.extents(), Precision::exact());
  a[0, 0] = mpreal{1} / mpreal{3};
  EXPECT_TRUE((a[0, 0].is_exact()));
  prepare_output(a, decltype(a)::extents_type(3, 2), p);
  EXPECT_EQ(a.default_precision(), p);
  EXPECT_FALSE((a[0, 0].initialized()));
  EXPECT_EQ((a[0, 0].declared_precision()), p);
  auto storage = async::make_shared_storage<DenseMatrix<mpreal>>();
  auto& result = prepare_output(storage, a.extents(), q);
  EXPECT_EQ(result.default_precision(), q);
  EXPECT_FALSE((result[0, 0].initialized()));
  EXPECT_EQ((result[0, 0].declared_precision()), q);

  // A view cannot change the precision of its tensor.
  auto view = reshape_view(a, 6);
  EXPECT_THROW(prepare_output(view, view.extents(), q), std::invalid_argument);
  EXPECT_EQ(a.default_precision(), p);
  EXPECT_NO_THROW(prepare_output(view, view.extents(), p));
}

namespace
{
// A tensor returned by a reduction has the precision of its input, so that its elements have it,
// also where the reduction is over no elements or the norm of zeros.
template <class S> void check_reduction_results()
{
  auto p = Precision::bits(256);
  auto const has_p = [&](auto const& tensor) {
    EXPECT_EQ(tensor.default_precision_if_set(), p);
    for (auto const& value : tensor.storage())
    {
      EXPECT_FALSE(value.is_exact());
      EXPECT_EQ(precision_of(value), p);
    }
  };

  DenseMatrix<S> a(3, 2, p), empty(3, 0, p), none(0, 0, p);
  a[0, 0] = S{1};
  a[2, 1] = S{2};
  auto rows = sum(a, 1);
  has_p(rows);
  EXPECT_EQ((rows[0]), S{1});
  EXPECT_EQ((rows[2]), S{2});
  has_p(sum(empty, 1));
  EXPECT_EQ(sum(empty, 1).extent(0), 3);
  has_p(sum(none));
  has_p(sum(a));
  has_p(inner_product(none, none));
  has_p(inner_product(a, a));
  has_p(norm(none));
  has_p(norm(DenseMatrix<S>(3, 2, p)));
  has_p(linalg::matrix_norm(DenseMatrix<S>(3, 2, p), linalg::MatrixNorm::Frobenius));

  // An input without a precision gives a result without one.
  DenseMatrix<S> unlabelled(uninitialized, 1, 1);
  unlabelled[0, 0] = S{3};
  EXPECT_FALSE(sum(unlabelled).default_precision_if_set());
  EXPECT_FALSE(norm(unlabelled).default_precision_if_set());

  // The same for the asynchronous forms.
  async::DebugScheduler scheduler;
  async::ScopedScheduler scope(&scheduler);
  async::Async<DenseMatrix<S>> input(DenseMatrix<S>(3, 0, p)), zeros(DenseMatrix<S>(3, 2, p));
  auto async_rows = sum(input, 1);
  auto async_total = sum(input);
  auto async_inner = inner_product(input, input);
  auto async_norm = norm(input);
  auto async_matrix_norm = linalg::matrix_norm(zeros, linalg::MatrixNorm::Frobenius);
  has_p(async_rows.get_wait(scheduler));
  has_p(async_total.get_wait(scheduler));
  has_p(async_inner.get_wait(scheduler));
  has_p(async_norm.get_wait(scheduler));
  has_p(async_matrix_norm.get_wait(scheduler));
}
} // namespace

TEST(TensorPrecision, ReductionResultsHaveThePrecisionOfTheirInput)
{
  check_reduction_results<mpreal>();
  check_reduction_results<complex<mpreal>>();
}
