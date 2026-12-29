#pragma once

#include <uni20/linalg/backends/cuda/elementwise_copy.hpp>
#include <uni20/linalg/backends/cuda/mdspec_traits.hpp>
#include <uni20/linalg/backends/cuda/segmented_copy_kernel.hpp>
#include <uni20/mdspan/iteration_plan.hpp>
#include <uni20/tensor/cuda_access.hpp>

#include <bit>
#include <cfloat>
#include <limits>
#include <memory>
#include <tuple>
#include <unordered_map>
#include <variant>

namespace uni20::linalg::detail::cuda_reference
{
void enqueue_segmented_copy(SegmentedCopyTable table, CopyRepresentation representation, cuda::Stream const& stream,
                            bool pools);

template <class Scalar> consteval CopyRepresentation copy_representation()
{
  using Words = ElementwiseCopyWords<Scalar>;
  CopyRepresentation rep{Words::word_size, Words::count, CopyConjugation::none, 0};
  if constexpr (std::same_as<Scalar, uni20::cfloat>)
    rep.conjugation = CopyConjugation::complex_float;
  else if constexpr (std::same_as<Scalar, uni20::cdouble>)
    rep.conjugation = CopyConjugation::complex_double;
  else if constexpr (std::same_as<Scalar, uni20::complex<long double>>
#if UNI20_HAS_FLOAT128
                     || std::same_as<Scalar, uni20::complex256>
#endif
  )
  {
    // Derive the storage layout in the host translation unit. CUDA device
    // long double has different precision and cannot describe x87 padding.
    using Real = make_real_t<Scalar>;
    static_assert(sizeof(Scalar) == 2 * sizeof(Real));
    rep.conjugation = CopyConjugation::extended;
    rep.imaginary_sign_byte = std::endian::native == std::endian::little ? sizeof(Scalar) - 1 : sizeof(Real);
    if constexpr (std::same_as<Real, long double>)
    {
      if constexpr (LDBL_MANT_DIG == 64 && LDBL_MAX_EXP == 16384 && std::endian::native == std::endian::little)
        rep.imaginary_sign_byte = sizeof(Real) + 9;
      else if constexpr (!((LDBL_MANT_DIG == 53 && sizeof(Real) == 8) || (LDBL_MANT_DIG == 113 && sizeof(Real) == 16)))
        rep.conjugation = CopyConjugation::none;
    }
  }
  return rep;
}

/// \brief Bind logical buffers once for one or more segmented copies on a stream.
/// \pre Bind all destinations before sources. Disjoint source and destination
///      views of a single buffer then share its write access.
template <class Scalar> class SegmentedCopyAccess {
    using Buffer = cuda::CudaBuffer<Scalar>;
    using Access = std::variant<cuda::ReadAccess<Scalar>, cuda::WriteAccess<Scalar>>;

  public:
    SegmentedCopyAccess(cuda::Stream const& stream, std::size_t count) : stream_(stream) { accesses_.reserve(count); }

    Scalar* destination(cuda::CudaBufferView<Scalar> view)
    {
      auto* buffer = &view.buffer();
      auto it = accesses_.find(buffer);
      if (it == accesses_.end()) it = accesses_.emplace(buffer, buffer->write_synchronized_with(stream_)).first;
      return std::get<1>(it->second).data() + view.element_offset();
    }

    Scalar const* source(cuda::CudaBufferView<Scalar const> view)
    {
      auto const* buffer = &view.buffer();
      auto it = accesses_.find(buffer);
      if (it == accesses_.end()) it = accesses_.emplace(buffer, buffer->read_synchronized_with(stream_)).first;
      return std::visit([](auto const& access) -> Scalar const* { return access.data(); }, it->second) +
             view.element_offset();
    }

    void release() &&
    {
      cuda::AccessCompletion const completion(stream_);
      for (auto& [buffer, access] : accesses_)
        std::visit([&](auto& lease) { completion.release(lease); }, access);
    }

  private:
    cuda::Stream const& stream_;
    std::unordered_map<Buffer const*, Access> accesses_;
};

/// \brief Collect strided, same-device copies of a single stored element type.
/// \details Ranks may differ between segments. Empty segments need no
///          storage. Acquire each touched buffer once and publish one shared
///          completion, even when several segments use the same child.
/// \pre The logical buffers live until enqueue returns. All destination
///      elements are disjoint and none overlaps any source element.
template <class Scalar>
  requires supports_elementwise_copy<Scalar>
class SegmentedCopy {
    struct Binding
    {
        cuda::CudaBufferView<Scalar> destination;
        cuda::CudaBufferView<Scalar const> source;
    };
    static constexpr auto representation = copy_representation<Scalar>();

  public:
    /// \brief Add one pair of affine views. A decline leaves the collection unchanged.
    template <AffineMdspecLike Output, AffineMdspecLike Input>
      requires(is_raw_mutable_cuda_mdspec<Output> && is_supported_cuda_mdspan<Input> &&
               Output::rank() == Input::rank() && std::same_as<typename Output::element_type, Scalar> &&
               std::same_as<std::remove_const_t<typename Input::element_type>, Scalar>)
    [[nodiscard]] bool try_append(Output const& output, Input const& input)
    {
      for (std::size_t i = 0; i < Output::rank(); ++i)
        if (output.extent(i) != input.extent(i)) return false;
      auto const plan = make_multi_iteration_plan(std::tuple{output.mapping(), input.mapping()});
      if (!plan.representable) return false;
      if (plan.empty()) return true;
      constexpr bool conjugate = is_conjugated_cuda_mdspan<Input> && is_complex_v<Scalar>;
      if constexpr (conjugate && representation.conjugation == CopyConjugation::none) return false;
      if (!output.mapping().is_unique() || plan.reachable_offsets[0].minimum < 0 ||
          plan.reachable_offsets[1].minimum < 0 ||
          plan.element_count > std::numeric_limits<std::size_t>::max() - this->size())
        return false;

      uni20::detail::validate_cuda_descriptor_range(output);
      uni20::detail::validate_cuda_descriptor_range(input);
      auto dst = output.data_descriptor();
      auto src = input.data_descriptor();
      int const device = dst.buffer().device().ordinal();
      if (device != src.buffer().device().ordinal() ||
          (!bindings_.empty() && device != bindings_.front().destination.buffer().device().ordinal()))
        return false;

      auto const begin = this->size();
      table_.segments.push_back({nullptr, nullptr, plan.base_offsets[0], plan.base_offsets[1], begin,
                                 begin + plan.element_count, table_.axes.size(), plan.rank(), conjugate});
      for (std::size_t i = plan.rank(); i > 0; --i)
      {
        auto const& d = plan.dimensions[i - 1];
        table_.axes.push_back({static_cast<std::size_t>(d.extent), d.strides[0], d.strides[1]});
      }
      bindings_.push_back({dst, src});
      return true;
    }

    [[nodiscard]] std::size_t size() const noexcept { return table_.segments.empty() ? 0 : table_.segments.back().end; }

    /// \brief Submit the collected copies on the caller's stream.
    void enqueue(cuda::Stream const& stream) &&
    {
      if (bindings_.empty()) return;
      auto const device = bindings_.front().destination.buffer().device();
      CHECK_EQUAL(device.ordinal(), stream.device());
      cuda::ScopedDevice guard(stream.device());
      SegmentedCopyAccess<Scalar> accesses(stream, bindings_.size());
      for (std::size_t i = 0; i < bindings_.size(); ++i)
        table_.segments[i].destination = accesses.destination(bindings_[i].destination);
      for (std::size_t i = 0; i < bindings_.size(); ++i)
        table_.segments[i].source = accesses.source(bindings_[i].source);
      enqueue_segmented_copy(std::move(table_), representation, stream, device.capabilities().memory_pools_supported);
      std::move(accesses).release();
      bindings_.clear();
    }

  private:
    SegmentedCopyTable table_;
    std::vector<Binding> bindings_;
};
} // namespace uni20::linalg::detail::cuda_reference
