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

TEST(TensorPrecision, TypedConversionUsesLogicalComponents)
{
  auto q = Precision::bits(256);
  DenseMatrix<complex<double>> a(1, 1);
  a[0, 0] = complex<double>(0.25, -0.125);
  EXPECT_THROW((void)at_precision<complex<mpreal>>(a, q), std::invalid_argument);
  auto raised = at_precision<complex<mpreal>>(assume_exact(conj(a)), q);
  EXPECT_EQ(precision_of(raised), q);
  EXPECT_EQ((raised[0, 0].real()), mpreal("1/4", q));
  EXPECT_EQ((raised[0, 0].imag()), mpreal("1/8", q));
  auto rounded = at_precision<complex<float>>(raised);
  EXPECT_EQ((rounded[0, 0]), complex<float>(0.25f, 0.125f));
  DenseMatrix<double> empty(0, 3);
  EXPECT_THROW((void)at_precision<mpreal>(empty, q), std::invalid_argument);
  auto wide = at_precision<mpreal>(assume_exact(empty), q);
  EXPECT_EQ(precision_of(wide), q);
  EXPECT_EQ(wide.extent(1), 3);
}

TEST(TensorPrecision, ElementsKeepThePrecisionOfTheirTensor)
{
  auto p = Precision::bits(256), q = Precision::bits(80), high = Precision::bits(512);
  DenseMatrix<mpreal> a(2, 3, p);
  EXPECT_EQ(a.default_precision(), p);
  for (auto const& x : a.storage())
  {
    EXPECT_EQ(x, 0);
    EXPECT_EQ(x.precision(), p);
    EXPECT_EQ(x.fixed_precision(), p);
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
  a[0, 1] = assume_exact(mpreal("0.2", q)).at(p); // An explicit conversion is accepted.
  EXPECT_EQ((a[0, 1].precision()), p);
  EXPECT_EQ((a[0, 1]), assume_exact(mpreal("0.2", q)).at(p));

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
  EXPECT_EQ((a[2, 3].fixed_precision()), p);
}

TEST(TensorPrecision, CopiesOfElementsKeepTheirPrecision)
{
  auto p = Precision::bits(128), q = Precision::bits(256);
  DenseMatrix<mpreal> a(2, 2, p);
  a[0, 0] = mpreal(3, p);
  a[1, 1] = mpreal(1, p);

  auto x = a[0, 0]; // A copy is a value with the same precision.
  EXPECT_EQ(x.fixed_precision(), p);
  EXPECT_THROW(x = mpreal("0.1", q), std::invalid_argument);
  x.reset(); // A reset value adopts on the next assignment.
  x = mpreal("0.1", q);
  EXPECT_EQ(x.precision(), q);
  EXPECT_EQ((a[0, 0]), 3);

  mpreal& r = a[0, 0]; // A reference is the element.
  EXPECT_THROW(r = mpreal("0.1", q), std::invalid_argument);
  r = mpreal{7};
  EXPECT_EQ((a[0, 0]), 7);
  EXPECT_EQ((a[0, 0].precision()), p);

  // Moving a value out takes its precision along and leaves the element unset, without one.
  auto moved = std::move(a[0, 0]);
  EXPECT_EQ(moved, 7);
  EXPECT_EQ(moved.fixed_precision(), p);
  EXPECT_FALSE((a[0, 0].initialized()));
  EXPECT_FALSE((a[0, 0].fixed_precision()));
  a[0, 0] = std::move(moved); // Moving back restores the value and its precision.
  EXPECT_EQ((a[0, 0].precision()), p);

  // A temporary at the element's precision is moved in.
  a[0, 1] = mpreal(5, p) - mpreal{1};
  EXPECT_EQ((a[0, 1]), 4);
  a[1, 0] = mpreal(5, p);

  // Standard algorithms work on elements, and move each value with its precision.
  std::swap(a[0, 0], a[1, 1]);
  EXPECT_EQ((a[0, 0]), 1);
  EXPECT_EQ((a[1, 1]), 7);
  std::sort(a.storage().begin(), a.storage().end());
  EXPECT_TRUE(std::is_sorted(a.storage().begin(), a.storage().end()));
  std::fill(a.storage().begin(), a.storage().end(), mpreal{9});
  for (auto const& value : a.storage())
  {
    EXPECT_EQ(value, 9);
    EXPECT_EQ(value.precision(), p);
  }
}

// A swap exchanges two values together with their precisions, and is never refused. Swapping a
// tensor element with a value at another precision therefore changes the precision of that element,
// which the documentation advises against.
TEST(TensorPrecision, ASwapExchangesValuesWithTheirPrecisions)
{
  auto check = []<class S>() {
    auto p = Precision::bits(128), q = Precision::bits(256);
    auto at = [](int value, Precision precision) { return scalar_at_precision<S>(value, precision); };
    DenseMatrix<S> a(1, 2, p);
    a[0, 0] = at(4, p);
    a[0, 1] = at(6, p);
    S other = at(5, q);
    std::swap(a[0, 0], other);
    EXPECT_EQ((a[0, 0]), at(5, q));
    EXPECT_EQ((precision_of(a[0, 0])), q);
    EXPECT_EQ(other, at(4, p));
    std::ranges::swap(a[0, 0], other);
    EXPECT_EQ((precision_of(a[0, 0])), p);
    a[0, 0].swap(a[0, 1]);
    EXPECT_EQ((a[0, 0]), at(6, p));
    EXPECT_EQ((a[0, 1]), at(4, p));
  };
  check.operator()<mpreal>();
  check.operator()<complex<mpreal>>();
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

  // A copy of an element is an ordinary exact value: arithmetic on it is not restricted.
  auto copy = a[0, 0];
  EXPECT_FALSE(copy.fixed_precision());
  copy += mpreal("0.1", p);
  EXPECT_EQ(copy.precision(), p);
  mpreal assigned(uninitialized);
  assigned = a[0, 1];
  assigned *= mpreal("0.5", p);
  EXPECT_EQ(assigned.precision(), p);
  DenseMatrix<complex<mpreal>> c(1, 1, Precision::exact());
  c[0, 0] = complex<mpreal>(mpreal{1}, mpreal{2});
  auto z = c[0, 0];
  z.real(mpreal("0.5", p));
  EXPECT_EQ(z.precision(), p);

  // A move takes the restriction along, so moving an element out and back keeps it.
  auto moved = std::move(a[0, 0]);
  EXPECT_THROW(moved += mpreal("0.1", p), std::invalid_argument);
  a[0, 0] = std::move(moved);
  EXPECT_THROW((a[0, 0] = mpreal("0.1", p)), std::invalid_argument);
}

TEST(TensorPrecision, UnsetStorageAndEmptyShapesCarryThePrecision)
{
  auto p = Precision::bits(256);
  DenseMatrix<mpreal> a(uninitialized, 2, 3, p);
  EXPECT_FALSE((a[1, 2].initialized()));
  EXPECT_EQ((a[1, 2].fixed_precision()), p);
  EXPECT_EQ(a.default_precision(), p);
  a[1, 2] = mpreal(7, p);
  a[0, 1] = mpreal{5}; // An unset element takes its precision from the tensor.
  EXPECT_EQ((a[0, 1].precision()), p);
  auto copy = a;
  EXPECT_EQ((copy[1, 2]), 7);
  EXPECT_FALSE((copy[0, 0].initialized()));
  EXPECT_EQ((copy[0, 0].fixed_precision()), p);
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
  EXPECT_EQ(buffer[3].fixed_precision(), p);
  HostBuffer<mpreal> filled(3, mpreal("0.5", p)); // The fill value gives the precision.
  EXPECT_EQ(filled.default_precision(), p);
  EXPECT_EQ(filled[2].fixed_precision(), p);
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
      EXPECT_FALSE(value.fixed_precision());
    }
    // Its elements take the precision of the first value assigned, and nothing guarantees a
    // common precision across elements.
    a[0, 0] = S(mpreal(1, q));
    a[0, 1] = S(mpreal(2, high));
    EXPECT_EQ((precision_of(S(a[0, 0]))), q);
    EXPECT_EQ((precision_of(S(a[0, 1]))), high);
    EXPECT_THROW((a[0, 0] = S(mpreal(2, high))), std::invalid_argument);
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
        EXPECT_EQ(value.fixed_precision(), p);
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
  EXPECT_EQ((copy[0, 0].fixed_precision()), q);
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
    EXPECT_EQ(value.fixed_precision(), low);
  }
  EXPECT_THROW((void)common_default_precision(a, b), std::invalid_argument);

  // Converting back up cannot restore the digits that were rounded away.
  EXPECT_THROW((void)at_precision(b, p), std::invalid_argument);
  auto c = at_precision(assume_exact(b), p);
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
  EXPECT_EQ((a[0, 0].fixed_precision()), q);
  a[0, 0] = mpreal{1} / mpreal{3};
  EXPECT_EQ((a[0, 0].precision()), q);
  // An output that held approximations can take exact results.
  prepare_output(a, a.extents(), Precision::exact());
  a[0, 0] = mpreal{1} / mpreal{3};
  EXPECT_TRUE((a[0, 0].is_exact()));
  prepare_output(a, decltype(a)::extents_type(3, 2), p);
  EXPECT_EQ(a.default_precision(), p);
  EXPECT_FALSE((a[0, 0].initialized()));
  EXPECT_EQ((a[0, 0].fixed_precision()), p);
  auto storage = async::make_shared_storage<DenseMatrix<mpreal>>();
  auto& result = prepare_output(storage, a.extents(), q);
  EXPECT_EQ(result.default_precision(), q);
  EXPECT_FALSE((result[0, 0].initialized()));
  EXPECT_EQ((result[0, 0].fixed_precision()), q);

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
