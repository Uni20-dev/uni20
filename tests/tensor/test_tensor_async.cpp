#include <array>
#include <concepts>
#include <gtest/gtest.h>
#include <stdexcept>
#include <type_traits>
#include <uni20/async/async_task.hpp>
#include <uni20/async/debug_scheduler.hpp>
#include <uni20/common/trace.hpp>
#include <uni20/core/types.hpp>
#include <uni20/tensor/async.hpp>
#include <uni20/tensor/reshape.hpp>
#include <uni20/tensor/tensor.hpp>
#include <utility>

namespace
{

using matrix_type = uni20::DenseMatrix<uni20::complex<double>>;
using conjugated_view_type = uni20::ConjugatedTensorView<matrix_type>;
using async_view_type = uni20::async::Async<conjugated_view_type>;
using double_conjugated_view_type = uni20::ConjugatedTensorView<conjugated_view_type>;
using async_double_conjugated_view_type = uni20::async::Async<double_conjugated_view_type>;
using real_matrix_type = uni20::DenseMatrix<double>;
using strided_matrix_type = uni20::StridedTensor<uni20::complex<double>, 2>;
using const_real_view_type = uni20::ConstTensorView<real_matrix_type>;
using async_const_real_view_type = uni20::async::Async<const_real_view_type>;
using async_reshaped_view_type =
    decltype(uni20::async::reshape_view(std::declval<uni20::async::Async<matrix_type>&>(), 1, 4));
using reshaped_view_type = uni20::async::async_value_t<async_reshaped_view_type>;
using async_const_reshaped_view_type =
    decltype(uni20::async::reshape_view(std::declval<uni20::async::Async<matrix_type> const&>(), 1, 4));
using const_reshaped_view_type = uni20::async::async_value_t<async_const_reshaped_view_type>;
using async_explicit_left_reshape_type =
    decltype(uni20::async::reshape_view_left(std::declval<uni20::async::Async<strided_matrix_type>&>(), 1, 4));

struct AsyncReshapeFailure
{};

static_assert(uni20::ImmediateTensorView<conjugated_view_type>);
static_assert(!uni20::MutableImmediateTensorView<conjugated_view_type>);
static_assert(!std::default_initializable<async_view_type>);
static_assert(!std::constructible_from<async_view_type, conjugated_view_type>);
static_assert(std::same_as<decltype(uni20::async::conj(std::declval<uni20::async::Async<matrix_type> const&>())),
                           async_view_type>);
static_assert(std::same_as<decltype(uni20::async::conj(std::declval<async_view_type const&>())),
                           async_double_conjugated_view_type>);
static_assert(std::same_as<decltype(uni20::async::conj(std::declval<uni20::async::Async<real_matrix_type> const&>())),
                           async_const_real_view_type>);
static_assert(uni20::ImmediateTensorView<const_real_view_type>);
static_assert(!uni20::MutableImmediateTensorView<const_real_view_type>);
static_assert(!uni20::async::is_async_alias_v<matrix_type>);
static_assert(uni20::async::is_async_alias_v<conjugated_view_type>);
static_assert(uni20::async::is_async_alias_v<const_real_view_type>);
static_assert(uni20::async::is_async_alias_v<reshaped_view_type>);
static_assert(
    std::same_as<decltype(uni20::async::reshape_view(std::declval<uni20::async::Async<matrix_type>&>(), 1, 4)),
                 async_reshaped_view_type>);
static_assert(
    std::same_as<decltype(uni20::async::reshape_view(std::declval<uni20::async::Async<matrix_type> const&>(), 1, 4)),
                 async_const_reshaped_view_type>);
static_assert(std::is_copy_constructible_v<async_view_type>);
static_assert(std::is_move_constructible_v<async_view_type>);
static_assert(!std::is_copy_assignable_v<async_view_type>);
static_assert(!std::is_move_assignable_v<async_view_type>);
static_assert(!std::is_assignable_v<async_view_type&, matrix_type>);
static_assert(!std::is_assignable_v<async_view_type&, uni20::async::Async<matrix_type> const&>);
static_assert(!std::is_copy_assignable_v<async_const_real_view_type>);
static_assert(!std::is_move_assignable_v<async_const_real_view_type>);
static_assert(uni20::async::async_reader<async_view_type>);
static_assert(!uni20::async::async_writer<async_view_type>);
static_assert(uni20::async::async_reader<async_const_real_view_type>);
static_assert(!uni20::async::async_writer<async_const_real_view_type>);
static_assert(uni20::MutableImmediateTensorView<reshaped_view_type>);
static_assert(std::is_const_v<typename uni20::immediate_tensor_mdspan_t<reshaped_view_type>::element_type>);
static_assert(!std::is_const_v<typename uni20::mutable_immediate_tensor_mdspan_t<reshaped_view_type>::element_type>);
static_assert(std::is_copy_assignable_v<async_reshaped_view_type>);
static_assert(std::is_move_assignable_v<async_reshaped_view_type>);
static_assert(std::is_assignable_v<async_reshaped_view_type&, uni20::async::Async<matrix_type> const&>);
static_assert(!uni20::async::async_writer<async_reshaped_view_type>);
static_assert(!uni20::MutableImmediateTensorView<const_reshaped_view_type>);
static_assert(!std::is_copy_assignable_v<async_const_reshaped_view_type>);
static_assert(!std::is_move_assignable_v<async_const_reshaped_view_type>);
static_assert(std::same_as<typename uni20::async::async_value_t<async_explicit_left_reshape_type>::layout_type,
                           uni20::ColumnMajor>);

template <class Tensor>
concept HasAutomaticAsyncReshape =
    requires(uni20::async::Async<Tensor>& tensor) { uni20::async::reshape_view(tensor, 1, 4); };

static_assert(!HasAutomaticAsyncReshape<strided_matrix_type>);

matrix_type make_matrix()
{
  matrix_type matrix(2, 2);
  auto span = matrix.mdspan();
  span[0, 0] = {1.0, 2.0};
  span[0, 1] = {3.0, -4.0};
  span[1, 0] = {-5.0, 6.0};
  span[1, 1] = {7.0, 8.0};
  return matrix;
}

class ErrorModeGuard {
  public:
    ErrorModeGuard() : previous_(tracer::get_formatting_options().errors_abort())
    {
      tracer::get_formatting_options().set_errors_abort(false);
    }

    ~ErrorModeGuard() { tracer::get_formatting_options().set_errors_abort(previous_); }

  private:
    bool previous_;
};

} // namespace

TEST(TensorAsyncTest, ConjugatedAliasSharesOwnerAndQueue)
{
  uni20::async::Async<matrix_type> parent(make_matrix());
  auto alias = uni20::async::conj(parent);

  EXPECT_EQ(parent.storage().use_count(), 2);
  EXPECT_EQ(alias.storage().use_count(), 1);
  EXPECT_EQ(&alias.queue(), &parent.queue());

  auto copy = alias;
  EXPECT_EQ(parent.storage().use_count(), 2);
  EXPECT_EQ(alias.storage().use_count(), 2);
  EXPECT_EQ(copy.storage().control_address(), alias.storage().control_address());
  EXPECT_EQ(&copy.queue(), &parent.queue());
}

TEST(TensorAsyncTest, OwningTensorAssignmentRebindsFreshTimeline)
{
  uni20::async::Async<matrix_type> matrix(make_matrix());
  uni20::async::DebugScheduler sched;
  auto* const old_storage = matrix.storage().control_address();
  auto const* const old_queue = &matrix.queue();
  uni20::complex<double> old_value;
  uni20::complex<double> new_value;

  sched.schedule([](uni20::async::ReadBuffer<matrix_type> reader,
                    uni20::complex<double>& observation) static -> uni20::async::AsyncTask {
    observation = (co_await reader).mdspan()[0, 0];
    co_return;
  }(matrix.read(), old_value));

  matrix_type replacement(1, 1);
  replacement.mdspan()[0, 0] = {9.0, -2.0};
  matrix = std::move(replacement);

  EXPECT_NE(matrix.storage().control_address(), old_storage);
  EXPECT_NE(&matrix.queue(), old_queue);

  sched.schedule([](uni20::async::ReadBuffer<matrix_type> reader,
                    uni20::complex<double>& observation) static -> uni20::async::AsyncTask {
    observation = (co_await reader).mdspan()[0, 0];
    co_return;
  }(matrix.read(), new_value));

  sched.run_all();
  EXPECT_EQ(old_value, uni20::complex<double>(1.0, 2.0));
  EXPECT_EQ(new_value, uni20::complex<double>(9.0, -2.0));
}

TEST(TensorAsyncTest, MutableReshapeAliasSharesOwnerAndQueue)
{
  uni20::async::Async<matrix_type> parent(make_matrix());
  auto alias = uni20::async::reshape_view(parent, 1, 4);

  EXPECT_EQ(parent.storage().use_count(), 2);
  EXPECT_EQ(alias.storage().use_count(), 1);
  EXPECT_EQ(&alias.queue(), &parent.queue());

  auto copy = alias;
  EXPECT_EQ(alias.storage().use_count(), 2);
  EXPECT_EQ(copy.storage().control_address(), alias.storage().control_address());
  EXPECT_EQ(&copy.queue(), &parent.queue());
}

TEST(TensorAsyncTest, ExplicitAsyncReshapeSelectsCanonicalOrderForStridedParent)
{
  strided_matrix_type matrix(strided_matrix_type::extents_type{2, 2}, std::array<uni20::index_type, 2>{1, 2});
  matrix[0, 0] = {1.0, 0.0};
  matrix[1, 0] = {2.0, 0.0};
  matrix[0, 1] = {3.0, 0.0};
  matrix[1, 1] = {4.0, 0.0};
  uni20::async::Async<strided_matrix_type> parent(std::move(matrix));

  auto alias = uni20::async::reshape_view_left(parent, 1, 4);

  EXPECT_EQ(&alias.queue(), &parent.queue());
  auto const values = alias.get_wait().mdspan();
  EXPECT_EQ((values[0, 0]), uni20::complex<double>(1.0, 0.0));
  EXPECT_EQ((values[0, 1]), uni20::complex<double>(2.0, 0.0));
  EXPECT_EQ((values[0, 2]), uni20::complex<double>(3.0, 0.0));
  EXPECT_EQ((values[0, 3]), uni20::complex<double>(4.0, 0.0));
}

TEST(TensorAsyncTest, MutableReshapeAliasAssignmentCopiesValuesWithoutRetargeting)
{
  uni20::async::DebugScheduler sched;
  uni20::async::ScopedScheduler scoped(&sched);
  uni20::async::Async<matrix_type> parent(make_matrix());
  auto alias = uni20::async::reshape_view(parent, 1, 4);
  auto* const alias_storage = alias.storage().control_address();
  auto const* const alias_queue = &alias.queue();

  matrix_type replacement(1, 4);
  auto replacement_span = replacement.mdspan();
  replacement_span[0, 0] = {10.0, 1.0};
  replacement_span[0, 1] = {20.0, 2.0};
  replacement_span[0, 2] = {30.0, 3.0};
  replacement_span[0, 3] = {40.0, 4.0};
  uni20::async::Async<matrix_type> source(std::move(replacement));

  alias = source;
  sched.run_all();

  auto const values = alias.get_wait().mdspan();
  EXPECT_EQ((values[0, 0]), uni20::complex<double>(10.0, 1.0));
  EXPECT_EQ((values[0, 1]), uni20::complex<double>(20.0, 2.0));
  EXPECT_EQ((values[0, 2]), uni20::complex<double>(30.0, 3.0));
  EXPECT_EQ((values[0, 3]), uni20::complex<double>(40.0, 4.0));
  EXPECT_EQ(alias.storage().control_address(), alias_storage);
  EXPECT_EQ(&alias.queue(), alias_queue);
}

TEST(TensorAsyncTest, ReshapeAliasRejectsSourcesOnItsParentQueue)
{
  uni20::async::DebugScheduler sched;
  uni20::async::ScopedScheduler scoped(&sched);
  uni20::async::Async<matrix_type> parent(make_matrix());
  auto alias = uni20::async::reshape_view(parent, 1, 4);
  auto sibling = uni20::async::reshape_view(parent, 1, 4);
  ErrorModeGuard const error_mode;

  // Writing the parent through its own alias would be an in-place relayout,
  // and the shared epoch queue could deadlock; both are rejected at submission.
  EXPECT_THROW(alias = parent, std::runtime_error);
  EXPECT_THROW(alias = sibling, std::runtime_error);

  auto const values = parent.get_wait().mdspan();
  EXPECT_EQ((values[0, 0]), uni20::complex<double>(1.0, 2.0));
  EXPECT_EQ((values[1, 0]), uni20::complex<double>(-5.0, 6.0));
  EXPECT_EQ((values[0, 1]), uni20::complex<double>(3.0, -4.0));
  EXPECT_EQ((values[1, 1]), uni20::complex<double>(7.0, 8.0));
}

TEST(TensorAsyncTest, ReshapeAliasCanWriteBackAnExplicitSnapshot)
{
  uni20::async::DebugScheduler sched;
  uni20::async::ScopedScheduler scoped(&sched);
  uni20::async::Async<matrix_type> parent(make_matrix());
  auto alias = uni20::async::reshape_view(parent, 1, 4);
  uni20::async::Async<matrix_type> snapshot(parent);
  auto source = uni20::async::reshape_view(snapshot, 1, 4);

  // Overwrite the existing parent timeline after the snapshot enrolled its read.
  async_assign(parent, matrix_type(2, 2));
  alias = source;
  auto const restored = parent.get_wait().mdspan();
  EXPECT_EQ((restored[0, 0]), uni20::complex<double>(1.0, 2.0));
  EXPECT_EQ((restored[1, 1]), uni20::complex<double>(7.0, 8.0));
}

TEST(TensorAsyncTest, ReshapeAliasOutlivesParentHandle)
{
  auto make_alias = [] {
    uni20::async::Async<matrix_type> parent(make_matrix());
    return uni20::async::reshape_view(parent, 4, 1);
  };

  auto alias = make_alias();
  auto const values = alias.get_wait().mdspan();
  EXPECT_EQ((values[0, 0]), uni20::complex<double>(1.0, 2.0));
  EXPECT_EQ((values[1, 0]), uni20::complex<double>(-5.0, 6.0));
  EXPECT_EQ((values[2, 0]), uni20::complex<double>(3.0, -4.0));
  EXPECT_EQ((values[3, 0]), uni20::complex<double>(7.0, 8.0));
}

TEST(TensorAsyncTest, PendingParentWriterPrecedesReshapeAliasReader)
{
  uni20::async::Async<matrix_type> parent;
  auto alias = uni20::async::reshape_view(parent, 1, 4);
  uni20::async::DebugScheduler sched;

  sched.schedule([](uni20::async::WriteBuffer<matrix_type> writer) static -> uni20::async::AsyncTask {
    auto& matrix = (co_await writer).emplace(make_matrix());
    matrix.mdspan()[0, 0] = {11.0, -2.0};
    co_return;
  }(parent.write()));

  auto const values = alias.get_wait(sched).mdspan();
  EXPECT_EQ((values[0, 0]), uni20::complex<double>(11.0, -2.0));
  EXPECT_EQ((values[0, 1]), uni20::complex<double>(-5.0, 6.0));
  EXPECT_EQ((values[0, 2]), uni20::complex<double>(3.0, -4.0));
  EXPECT_EQ((values[0, 3]), uni20::complex<double>(7.0, 8.0));
}

TEST(TensorAsyncTest, NestedReshapeAliasesRetainTheCompleteOwnerChain)
{
  auto make_nested_alias = [] {
    uni20::async::Async<matrix_type> parent(make_matrix());
    auto first = uni20::async::reshape_view(parent, 1, 4);
    return uni20::async::reshape_view(first, 2, 2);
  };

  auto alias = make_nested_alias();
  auto const values = alias.get_wait().mdspan();
  EXPECT_EQ((values[0, 0]), uni20::complex<double>(1.0, 2.0));
  EXPECT_EQ((values[0, 1]), uni20::complex<double>(3.0, -4.0));
  EXPECT_EQ((values[1, 0]), uni20::complex<double>(-5.0, 6.0));
  EXPECT_EQ((values[1, 1]), uni20::complex<double>(7.0, 8.0));
}

TEST(TensorAsyncTest, NestedReshapeThroughConjugationPreservesOrderAndOwnerChain)
{
  auto make_nested_alias = [] {
    uni20::async::Async<matrix_type> parent(make_matrix());
    auto flattened = uni20::async::reshape_view(parent, 1, 4);
    auto conjugated = uni20::async::conj(flattened);
    return uni20::async::reshape_view(conjugated, 2, 2);
  };

  auto alias = make_nested_alias();
  auto const values = alias.get_wait().mdspan();
  EXPECT_EQ((values[0, 0]), uni20::complex<double>(1.0, -2.0));
  EXPECT_EQ((values[0, 1]), uni20::complex<double>(3.0, 4.0));
  EXPECT_EQ((values[1, 0]), uni20::complex<double>(-5.0, -6.0));
  EXPECT_EQ((values[1, 1]), uni20::complex<double>(7.0, -8.0));
}

TEST(TensorAsyncTest, ConstReshapeAliasIsReadOnly)
{
  uni20::async::Async<matrix_type> parent(make_matrix());
  auto alias = uni20::async::reshape_view(std::as_const(parent), 4, 1);

  EXPECT_EQ(&alias.queue(), &parent.queue());
  auto const values = alias.get_wait().mdspan();
  EXPECT_EQ((values[0, 0]), uni20::complex<double>(1.0, 2.0));
  EXPECT_EQ((values[3, 0]), uni20::complex<double>(7.0, 8.0));
}

TEST(TensorAsyncTest, ReshapeAliasPropagatesParentFailure)
{
  uni20::async::Async<matrix_type> parent;
  auto alias = uni20::async::reshape_view(parent, 1, 4);
  uni20::async::DebugScheduler sched;

  sched.schedule([](uni20::async::WriteBuffer<matrix_type> writer) static -> uni20::async::AsyncTask {
    static_cast<void>(writer);
    throw AsyncReshapeFailure{};
    co_return;
  }(parent.write()));

  EXPECT_THROW(static_cast<void>(alias.get_wait(sched)), AsyncReshapeFailure);
}

TEST(TensorAsyncTest, ConjugatedAliasOutlivesParentHandle)
{
  auto make_alias = [] {
    uni20::async::Async<matrix_type> parent(make_matrix());
    return uni20::async::conj(parent);
  };

  auto alias = make_alias();
  uni20::async::DebugScheduler sched;
  sched.schedule([](uni20::async::ReadBuffer<conjugated_view_type> reader) static -> uni20::async::AsyncTask {
    auto const& view = co_await reader;
    auto span = view.mdspan();
    auto const value_00 = span[0, 0];
    auto const value_01 = span[0, 1];
    auto const value_10 = span[1, 0];
    auto const value_11 = span[1, 1];
    EXPECT_EQ(value_00, uni20::complex<double>(1.0, -2.0));
    EXPECT_EQ(value_01, uni20::complex<double>(3.0, 4.0));
    EXPECT_EQ(value_10, uni20::complex<double>(-5.0, -6.0));
    EXPECT_EQ(value_11, uni20::complex<double>(7.0, -8.0));
    co_return;
  }(alias.read()));

  sched.run_all();
}

TEST(TensorAsyncTest, DoubleConjugationRetainsAliasChainAndCancelsTransform)
{
  auto make_alias = [] {
    uni20::async::Async<matrix_type> parent(make_matrix());
    return uni20::async::conj(uni20::async::conj(parent));
  };

  auto alias = make_alias();
  uni20::async::DebugScheduler sched;
  sched.schedule([](uni20::async::ReadBuffer<double_conjugated_view_type> reader) static -> uni20::async::AsyncTask {
    auto const values = (co_await reader).mdspan();
    auto const value_00 = values[0, 0];
    auto const value_01 = values[0, 1];
    auto const value_10 = values[1, 0];
    auto const value_11 = values[1, 1];
    EXPECT_EQ(value_00, uni20::complex<double>(1.0, 2.0));
    EXPECT_EQ(value_01, uni20::complex<double>(3.0, -4.0));
    EXPECT_EQ(value_10, uni20::complex<double>(-5.0, 6.0));
    EXPECT_EQ(value_11, uni20::complex<double>(7.0, 8.0));
    co_return;
  }(alias.read()));

  sched.run_all();
}

TEST(TensorAsyncTest, PendingParentWriterPrecedesConjugatedAliasReader)
{
  uni20::async::Async<matrix_type> parent;
  auto alias = uni20::async::conj(parent);
  uni20::async::DebugScheduler sched;

  sched.schedule([](uni20::async::WriteBuffer<matrix_type> writer) static -> uni20::async::AsyncTask {
    auto& matrix = (co_await writer).emplace(2, 2);
    auto span = matrix.mdspan();
    span[0, 0] = {2.0, 3.0};
    span[0, 1] = {0.0, 0.0};
    span[1, 0] = {0.0, 0.0};
    span[1, 1] = {-4.0, 5.0};
    co_return;
  }(parent.write()));

  sched.schedule([](uni20::async::ReadBuffer<conjugated_view_type> reader) static -> uni20::async::AsyncTask {
    auto const& view = co_await reader;
    auto span = view.mdspan();
    auto const value_00 = span[0, 0];
    auto const value_11 = span[1, 1];
    EXPECT_EQ(value_00, uni20::complex<double>(2.0, -3.0));
    EXPECT_EQ(value_11, uni20::complex<double>(-4.0, -5.0));
    co_return;
  }(alias.read()));

  sched.run_all();
}

TEST(TensorAsyncTest, RealConjugationProducesReadOnlyIdentityAlias)
{
  real_matrix_type matrix(1, 2);
  auto span = matrix.mdspan();
  span[0, 0] = 2.5;
  span[0, 1] = -3.0;

  uni20::async::Async<real_matrix_type> parent(std::move(matrix));
  auto alias = uni20::async::conj(parent);
  EXPECT_EQ(&alias.queue(), &parent.queue());

  uni20::async::DebugScheduler sched;
  sched.schedule([](uni20::async::ReadBuffer<const_real_view_type> reader) static -> uni20::async::AsyncTask {
    auto const values = (co_await reader).mdspan();
    auto const value_0 = values[0, 0];
    auto const value_1 = values[0, 1];
    EXPECT_EQ(value_0, 2.5);
    EXPECT_EQ(value_1, -3.0);
    co_return;
  }(alias.read()));

  sched.run_all();
}

TEST(TensorAsyncTest, PreservingOwningReshapeReturnsIndependentAsyncValue)
{
  uni20::async::DebugScheduler scheduler;
  uni20::async::ScopedScheduler scoped(&scheduler);
  uni20::async::Async<matrix_type> matrix(make_matrix());

  auto reshaped = uni20::reshape(matrix, 1, 4);

  auto const& values = reshaped.get_wait(scheduler);
  static_assert(std::same_as<typename decltype(reshaped)::value_type, uni20::Tensor<uni20::complex<double>, 2>>);
  EXPECT_EQ((values[0, 0]), uni20::complex<double>(1.0, 2.0));
  EXPECT_EQ((values[0, 1]), uni20::complex<double>(-5.0, 6.0));
  EXPECT_EQ((values[0, 2]), uni20::complex<double>(3.0, -4.0));
  EXPECT_EQ((values[0, 3]), uni20::complex<double>(7.0, 8.0));
  EXPECT_EQ((matrix.get_wait(scheduler)[1, 1]), uni20::complex<double>(7.0, 8.0));
}

TEST(TensorAsyncTest, ConsumingOwningReshapeTransfersAllocation)
{
  uni20::async::DebugScheduler scheduler;
  uni20::async::ScopedScheduler scoped(&scheduler);
  matrix_type matrix_value = make_matrix();
  auto* const original_handle = matrix_value.mutable_handle();
  uni20::async::Async<matrix_type> matrix(std::move(matrix_value));

  auto reshaped = uni20::reshape(std::move(matrix), 4, 1);

  EXPECT_EQ(reshaped.get_wait(scheduler).handle(), original_handle);
  EXPECT_THROW((void)matrix.get_wait(scheduler), uni20::async::buffer_read_uninitialized);
}

TEST(TensorAsyncTest, ReshapeInplacePublishesMappingChangeThroughWriterEpoch)
{
  uni20::async::DebugScheduler scheduler;
  uni20::async::ScopedScheduler scoped(&scheduler);
  matrix_type matrix_value = make_matrix();
  auto* const original_handle = matrix_value.mutable_handle();
  uni20::async::Async<matrix_type> matrix(std::move(matrix_value));

  uni20::reshape_inplace(matrix, 1, 4);

  auto const& reshaped = matrix.get_wait(scheduler);
  EXPECT_EQ(reshaped.handle(), original_handle);
  EXPECT_EQ(reshaped.extent(0), 1);
  EXPECT_EQ(reshaped.extent(1), 4);
}
