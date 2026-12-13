// Per-phase timing of the U(1) HOTRG engine, for the XY example's --profile option (#339).
//
// The engine opens a `scope` around each phase.  Time is charged to the innermost open scope, so
// the exclusive times of all phases add up to the time spent inside any scope, and a phase nested
// in another is not counted twice.  Inclusive times count a phase with everything nested in it.
// While no `collection` is active every scope is a single pointer test.
//
// The engine runs its phases on one thread.  Library operations inside a phase may use more
// threads, and their time is charged to the phase that waited for them.
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>
#include <utility>

namespace uni20::examples::hotrg_profile
{
/// \brief A part of the engine that the profile reports separately.
enum class phase : std::size_t
{
  gram,                ///< Gram contractions of a coarse-graining step.
  cut_svd,             ///< block_svd of the Gram.
  cut_selection,       ///< Choosing the kept states and building the selection.
  cut_materialization, ///< Materializing the isometry from the decomposition.
  update,              ///< Contractions that apply the isometry.
  operand_copy,        ///< Copies of permuted, bent or adjoint views made only to speed up a contraction.
  result_copy,         ///< Other copies into owning tensors: results, closing tensors and Krylov scratch.
  normalization,       ///< Frobenius norm and rescaling.
  ring_one,            ///< The one-tensor transfer spectrum.
  ring_setup,          ///< Setting up a multi-tensor ring: states, start vector and closing tensor.
  ring_matvec,         ///< Applications of the multi-tensor ring operator.
  arnoldi,             ///< The Arnoldi solver outside the operator applications.
  count
};

inline constexpr std::size_t phase_count = static_cast<std::size_t>(phase::count);

/// \brief The name of each phase in the profile table.
inline constexpr std::array<std::string_view, phase_count> phase_names = {
    "gram",        "cut_svd",       "cut_selection", "cut_materialization", "update",      "operand_copy",
    "result_copy", "normalization", "ring_one",      "ring_setup",          "ring_matvec", "arnoldi"};

/// \brief Accumulated measurements per phase.
struct totals
{
    // Optional non-throwing device wait. Installed only for a profiled CUDA run.
    std::function<void()> synchronize = {};
    std::array<double, phase_count> exclusive_seconds{};
    std::array<double, phase_count> inclusive_seconds{};
    std::array<std::uint64_t, phase_count> calls{};
    std::array<std::uint64_t, phase_count> bytes{};
};

namespace detail
{
using clock = std::chrono::steady_clock;

// The totals being collected, or null when profiling is off.
inline totals* active = nullptr;
} // namespace detail

/// \brief Collect profile totals while this object is alive.
class collection {
  public:
    explicit collection(totals& out) noexcept : previous_(std::exchange(detail::active, &out)) {}
    collection(collection const&) = delete;
    collection& operator=(collection const&) = delete;
    ~collection() { detail::active = previous_; }

  private:
    totals* previous_;
};

/// \brief Charge the time until the end of the enclosing block to a phase.
class scope {
  public:
    explicit scope(phase p) noexcept : totals_(detail::active), phase_(p)
    {
      if (totals_ == nullptr) return;
      if (totals_->synchronize) totals_->synchronize();
      parent_ = std::exchange(innermost(), this);
      start_ = detail::clock::now();
    }
    scope(scope const&) = delete;
    scope& operator=(scope const&) = delete;
    ~scope()
    {
      if (totals_ == nullptr) return;
      if (totals_->synchronize) totals_->synchronize();
      double const elapsed = std::chrono::duration<double>(detail::clock::now() - start_).count();
      auto const i = static_cast<std::size_t>(phase_);
      totals_->inclusive_seconds[i] += elapsed;
      totals_->exclusive_seconds[i] += elapsed - nested_;
      ++totals_->calls[i];
      innermost() = parent_;
      if (parent_ != nullptr) parent_->nested_ += elapsed;
    }

  private:
    static auto innermost() -> scope*&
    {
      static thread_local scope* current = nullptr;
      return current;
    }

    totals* totals_;
    phase phase_;
    scope* parent_ = nullptr;
    detail::clock::time_point start_{};
    double nested_ = 0.0;
};

/// \brief Run a function as one call of a phase and return its result.
template <class Function> decltype(auto) timed(phase p, Function&& function)
{
  scope const timer(p);
  return std::forward<Function>(function)();
}

/// \brief Add copied scalar payload to a phase.
inline void add_bytes(phase p, std::uint64_t bytes) noexcept
{
  if (detail::active != nullptr) detail::active->bytes[static_cast<std::size_t>(p)] += bytes;
}
} // namespace uni20::examples::hotrg_profile
