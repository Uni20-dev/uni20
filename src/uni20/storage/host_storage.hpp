#pragma once

#include <uni20/common/aligned_buffer.hpp>
#include <uni20/config.hpp>
#include <uni20/core/runtime_precision.hpp>
#include <uni20/linalg/backend_selector.hpp>
#include <uni20/mdspan/mdspan.hpp>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace uni20
{

/// \brief Owning contiguous host buffer used by `HostStorage`.
/// \details Allocation and growth leave `uninitialized_ok` elements unspecified.
///          Other element types are value-constructed and destroyed normally.
///          Copying preserves every stored object representation, and resizing
///          preserves the common prefix just like `std::vector::resize`.
///          A buffer of runtime-precision scalars built with a precision declares
///          it on every element, so each element keeps it on assignment.
/// \tparam ElementType Element type held in pageable host memory.
template <typename ElementType> class HostBuffer {
  public:
    using value_type = ElementType;
    using size_type = std::size_t;
    using iterator = value_type*;
    using const_iterator = value_type const*;

    static constexpr bool initializes_elements = !uninitialized_ok<value_type>;

    HostBuffer() noexcept = default;

    /// \brief Allocate storage for `size` elements.
    /// \details Values are unspecified when `value_type` satisfies
    ///          `uninitialized_ok`; otherwise elements are value-constructed.
    explicit HostBuffer(size_type size) : HostBuffer(size, StorageInitialization::Uninitialized) {}

    /// \brief Allocate elements with an explicit numerical initialization policy.
    /// \throws std::invalid_argument If Zero is requested for a type without a zero/default value.
    HostBuffer(size_type size, StorageInitialization initialization)
        : data_(allocate(size, initialization)), size_(size)
    {
      try
      {
        this->initialize_elements(data_, size_, initialization);
      }
      catch (...)
      {
        release(data_, size_);
        throw;
      }
    }

#if UNI20_HAS_MPREAL
    /// \brief Allocate elements that all have the declared precision.
    /// \details Every element keeps that precision on assignment, also while it is unset.
    HostBuffer(size_type size, StorageInitialization initialization, Precision precision)
      requires has_runtime_precision_v<value_type>
        : HostBuffer(size, StorageInitialization::Uninitialized)
    {
      precision_.value = precision;
      this->declare_elements(data_, size_);
      this->initialize_elements(data_, size_, initialization);
    }

    /// \brief Precision of every element.
    /// \throws std::logic_error If the buffer was built without a precision; each element then
    ///         takes the precision of the first finite value assigned to it.
    Precision default_precision() const
      requires has_runtime_precision_v<value_type>
    {
      return precision_.get();
    }
    std::optional<Precision> default_precision_if_set() const noexcept
      requires has_runtime_precision_v<value_type>
    {
      return precision_.value;
    }
    /// \brief Declare the precision of every element and convert the values already held.
    /// \details This is an explicit conversion by the owner. Unset elements stay unset. A value
    ///          that overflows on rounding becomes an infinity, as for a scalar conversion.
    /// \throws std::invalid_argument If an approximate element would be declared exact; nothing changes.
    void convert_precision(Precision precision)
      requires has_runtime_precision_v<value_type>
    {
      (void)this->convert_elements(precision, false);
    }
    /// \brief Convert as `convert_precision` does, unless a finite value would not stay finite.
    /// \details For the workspace of an in-place operation, which must be left as it was when its
    ///          values cannot be represented at the operation precision.
    /// \return Whether the buffer now has the precision. If not, nothing has changed.
    /// \throws std::invalid_argument If an approximate element would be declared exact; nothing changes.
    [[nodiscard]] bool try_convert_precision(Precision precision)
      requires has_runtime_precision_v<value_type>
    {
      return this->convert_elements(precision, true);
    }
    /// \brief Declare the precision of every element, discarding values held at another precision.
    /// \details For an output that an operation overwrites completely. A buffer that already has
    ///          this precision is left as it is. Otherwise every element becomes unset.
    void reset_precision(Precision precision)
      requires has_runtime_precision_v<value_type>
    {
      if (precision_.value && *precision_.value == precision) return;
      for (size_type i = 0; i < size_; ++i)
        data_[i].reset(precision);
      precision_.value = precision;
    }
#endif

    /// \brief Allocate and fill storage with one value.
    HostBuffer(size_type size, value_type const& value) : data_(allocate(size)), size_(size)
    {
      try
      {
#if UNI20_HAS_MPREAL
        if constexpr (has_runtime_precision_v<value_type>)
        {
          precision_.value = value.precision();
          this->declare_elements(data_, size_);
        }
#endif
        std::fill_n(data_, size_, value);
      }
      catch (...)
      {
        release(data_, size_);
        data_ = nullptr;
        size_ = 0;
        throw;
      }
    }

    HostBuffer(HostBuffer const& other) : data_(allocate(other.size_)), size_(other.size_), precision_(other.precision_)
    {
      try
      {
        this->declare_elements(data_, size_);
        this->copy_from(other.data_, other.size_);
      }
      catch (...)
      {
        release(data_, size_);
        data_ = nullptr;
        size_ = 0;
        throw;
      }
    }

    HostBuffer(HostBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)),
          precision_(std::move(other.precision_))
    {}

    ~HostBuffer() { release(data_, size_); }

    auto operator=(HostBuffer const& other) -> HostBuffer&
    {
      if (this == &other) return *this;
      HostBuffer replacement(other);
      this->swap(replacement);
      return *this;
    }

    auto operator=(HostBuffer&& other) noexcept -> HostBuffer&
    {
      if (this == &other) return *this;
      release(data_, size_);
      data_ = std::exchange(other.data_, nullptr);
      size_ = std::exchange(other.size_, 0);
      precision_ = std::move(other.precision_);
      return *this;
    }

    /// \brief Replace the allocation while preserving the common prefix.
    /// \details Newly added `uninitialized_ok` elements have unspecified values.
    void resize(size_type size) { this->resize(size, StorageInitialization::Uninitialized); }

    /// \brief Preserve the common prefix and initialize only newly added elements.
    void resize(size_type size, StorageInitialization initialization)
    {
      if (size == size_) return;

      value_type* replacement = allocate(size, initialization);
      size_type const copied_size = std::min(size_, size);
      try
      {
        this->declare_elements(replacement, size);
        copy_values(replacement, data_, copied_size);
        if (size > copied_size)
          this->initialize_elements(replacement + copied_size, size - copied_size, initialization);
      }
      catch (...)
      {
        release(replacement, size);
        throw;
      }

      release(data_, size_);
      data_ = replacement;
      size_ = size;
    }

    void clear() noexcept
    {
      release(data_, size_);
      data_ = nullptr;
      size_ = 0;
    }

    void swap(HostBuffer& other) noexcept
    {
      using std::swap;
      swap(data_, other.data_);
      swap(size_, other.size_);
      swap(precision_, other.precision_);
    }

    [[nodiscard]] auto data() noexcept -> value_type* { return data_; }
    [[nodiscard]] auto data() const noexcept -> value_type const* { return data_; }
    [[nodiscard]] auto size() const noexcept -> size_type { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] auto begin() noexcept -> iterator { return data_; }
    [[nodiscard]] auto begin() const noexcept -> const_iterator { return data_; }
    [[nodiscard]] auto end() noexcept -> iterator { return size_ == 0 ? data_ : data_ + size_; }
    [[nodiscard]] auto end() const noexcept -> const_iterator { return size_ == 0 ? data_ : data_ + size_; }

    [[nodiscard]] auto operator[](size_type index) noexcept -> value_type& { return data_[index]; }
    [[nodiscard]] auto operator[](size_type index) const noexcept -> value_type const& { return data_[index]; }

  private:
    void initialize_elements(value_type* data, size_type count, StorageInitialization initialization)
    {
#if UNI20_HAS_MPREAL
      if constexpr (has_runtime_precision_v<value_type>)
      {
        if (initialization == StorageInitialization::Uninitialized)
        {
          for (size_type i = 0; i < count; ++i)
            data[i] = value_type(uninitialized);
        }
        else if (count != 0)
        {
          auto p = this->default_precision();
          for (size_type i = 0; i < count; ++i)
            data[i] = value_type(p);
        }
      }
      else
#endif
        detail::initialize_host_elements(data, count, initialization);
    }

    static auto allocate(size_type size,
                         StorageInitialization initialization = StorageInitialization::Uninitialized) -> value_type*
    {
      if (size == 0) return nullptr;
      if (size > std::numeric_limits<size_type>::max() / sizeof(value_type)) throw std::bad_array_new_length{};

      constexpr size_type alignment = std::max<size_type>(64, alignof(value_type));
      auto* result = static_cast<value_type*>(detail::allocate_raw(sizeof(value_type) * size, alignment));
      if constexpr (!uninitialized_ok<value_type>)
      {
        try
        {
          if constexpr (has_runtime_precision_v<value_type>)
            std::uninitialized_fill_n(result, size, value_type(uninitialized));
          else
            std::uninitialized_value_construct_n(result, size);
        }
        catch (...)
        {
          detail::aligned_deleter<value_type>{}(result);
          throw;
        }
      }
      else if constexpr (!std::is_assignable_v<value_type&, value_type>)
      {
        if (initialization == StorageInitialization::Zero)
        {
          // Such elements cannot be assigned by initialize_host_elements.
          try
          {
            if constexpr (detail::zero_initializable_v<value_type>)
            {
              for (size_type i = 0; i < size; ++i)
                ::new (static_cast<void*>(result + i)) value_type(detail::zero_value<value_type>());
            }
            else
            {
              throw std::invalid_argument("Zero initialization requires an element type with a zero/default value");
            }
          }
          catch (...)
          {
            detail::aligned_deleter<value_type>{}(result);
            throw;
          }
        }
      }
      return result;
    }

    static void release(value_type* data, size_type size) noexcept
    {
      if (data == nullptr) return;
      if constexpr (!uninitialized_ok<value_type>)
      {
        std::destroy_n(data, size);
      }
      detail::aligned_deleter<value_type>{}(data);
    }

    static void copy_values(value_type* output, value_type const* input, size_type size)
    {
      if (size == 0) return;
      if constexpr (uninitialized_ok<value_type>)
      {
        // Copy the representation, including undefined-value shadow, even for
        // trivially copyable elements that do not have an assignment operator.
        std::memcpy(static_cast<void*>(output), input, size * sizeof(value_type));
      }
      else
      {
        std::copy_n(input, size, output);
      }
    }

    void copy_from(value_type const* input, size_type size) { copy_values(data_, input, size); }

    // Convert every held value to the precision first, then commit, so that a failure leaves
    // the buffer as it was.
    bool convert_elements([[maybe_unused]] Precision precision, [[maybe_unused]] bool keep_finite)
    {
#if UNI20_HAS_MPREAL
      if constexpr (has_runtime_precision_v<value_type>)
      {
        if (precision_.value && *precision_.value == precision) return true;
        std::vector<value_type> converted;
        converted.reserve(size_);
        for (size_type i = 0; i < size_; ++i)
        {
          if (!data_[i].initialized())
          {
            converted.emplace_back(uninitialized);
            continue;
          }
          if (precision.is_exact() && !data_[i].is_exact())
            throw std::invalid_argument("tensor: approximate elements cannot be declared exact");
          converted.emplace_back(data_[i], precision);
          if (keep_finite && isfinite(data_[i]) && !isfinite(converted.back())) return false;
        }
        precision_.value = precision;
        for (size_type i = 0; i < size_; ++i)
        {
          data_[i].reset(precision);
          data_[i] = std::move(converted[i]);
        }
      }
#endif
      return true;
    }

    // Give new elements the buffer's precision, so that they keep it on assignment.
    void declare_elements([[maybe_unused]] value_type* data, [[maybe_unused]] size_type count) const
    {
#if UNI20_HAS_MPREAL
      if constexpr (has_runtime_precision_v<value_type>)
      {
        if (!precision_.value) return;
        auto const p = *precision_.value;
        for (size_type i = 0; i < count; ++i)
        {
          if (data[i].fixed_precision() == p) continue;
          if (!data[i].initialized())
          {
            data[i].reset(p);
            continue;
          }
          value_type converted(data[i], p);
          data[i].reset(p);
          data[i] = std::move(converted);
        }
      }
#endif
    }

    value_type* data_ = nullptr;
    size_type size_ = 0;
    [[no_unique_address]] detail::precision_default<value_type> precision_{};
};

template <typename ElementType> void swap(HostBuffer<ElementType>& lhs, HostBuffer<ElementType>& rhs) noexcept
{
  lhs.swap(rhs);
}

/// \brief Default pageable-host tensor storage policy.
/// \details Uses `HostBuffer` for aligned allocation and selects the available
///          host BLAS/LAPACK and reference backends.
struct HostStorage
{
    /// \brief Guaranteed byte alignment of every `HostBuffer` allocation.
    static constexpr std::size_t allocation_alignment = 64;

    template <typename ElementType> using storage_t = HostBuffer<ElementType>;

    /// \brief Allocate host elements with the requested numerical initialization.
    template <typename ElementType>
    [[nodiscard]] static auto make_storage(std::size_t size,
                                           StorageInitialization initialization) -> storage_t<ElementType>
    {
      return storage_t<ElementType>(size, initialization);
    }

#if UNI20_HAS_MPREAL
    template <typename ElementType>
      requires has_runtime_precision_v<ElementType>
    [[nodiscard]] static auto make_storage(std::size_t size, StorageInitialization initialization,
                                           Precision p) -> storage_t<ElementType>
    {
      return storage_t<ElementType>(size, initialization, p);
    }
    template <typename ElementType>
      requires has_runtime_precision_v<ElementType>
    [[nodiscard]] static auto make_storage_like(storage_t<ElementType> const& source, std::size_t size,
                                                StorageInitialization initialization) -> storage_t<ElementType>
    {
      if (auto p = source.default_precision_if_set()) return storage_t<ElementType>(size, initialization, *p);
      return storage_t<ElementType>(size, initialization);
    }
#endif

    template <typename ElementType> static auto make_handle(storage_t<ElementType>& storage) noexcept -> ElementType*
    {
      return storage.data();
    }

    template <typename ElementType>
    static auto make_handle(storage_t<ElementType> const& storage) noexcept -> ElementType const*
    {
      return storage.data();
    }

    using backend_selector_type = linalg::backend_list<linalg::LapackBackend,
#if UNI20_BACKEND_BLAS || UNI20_HAS_MPLAPACK_MPREAL || UNI20_HAS_MPLAPACK_FLOAT80
                                                       linalg::BlasBackend,
#endif
                                                       linalg::CpuTilingBackend, linalg::CpuReferenceBackend>;

    /// \brief Return the default ordered linalg backends for pageable host storage.
    [[nodiscard]] static constexpr auto backend_selector() noexcept -> backend_selector_type
    {
      return backend_selector_type{linalg::LapackBackend{},
#if UNI20_BACKEND_BLAS || UNI20_HAS_MPLAPACK_MPREAL || UNI20_HAS_MPLAPACK_FLOAT80
                                   linalg::BlasBackend{},
#endif
                                   linalg::CpuTilingBackend{.use_copy_crossover = true}, linalg::CpuReferenceBackend{}};
    }
};

} // namespace uni20
