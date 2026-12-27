/**
 * \file qnum.hpp
 * \brief Defines packed quantum numbers and same-symmetry quantum-number containers.
 *
 * \details See `docs/symmetry/qnum.md` for sector labels, fusion channels and associator matrices.
 */

#pragma once

#include <uni20/symmetry/indexed_value_iterator.hpp>
#include <uni20/symmetry/symmetry.hpp>

#include <uni20/common/ordered_code_hash.hpp>
#include <uni20/common/trace.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace uni20::symmetry
{

/// \brief Value of one named component in `make_qnum`: a charge with its concrete factor type.
/// \details An integer converts to a `U1` charge, so `{"N", 1}` names a U(1) value.
#if UNI20_HAS_MPREAL
using QNumComponentValue = std::variant<U1, ZN, Parity, FermionParity, SU2>;
#else
using QNumComponentValue = std::variant<U1, ZN, Parity, FermionParity>;
#endif

/// \brief One irrep label together with the symmetry context needed to interpret it.
/// \details `QNum` is the packed runtime label used by the tensor code. See `docs/symmetry/qnum.md`.
class QNum {
  public:
    /// \brief Construct an invalid quantum number.
    QNum() = default;

    /// \brief Construct from a symmetry handle and a 63-bit inline packed code.
    /// \throws std::invalid_argument If the code lies outside a finite charge set.
    /// \throws std::overflow_error If the code uses the reserved high bit.
    /// \param sym Symmetry context.
    /// \param code Inline packed irrep code. Bit 63 is reserved for an out-of-line representation.
    explicit QNum(Symmetry sym, std::uint64_t code) : sym_(sym.impl()), code_(code)
    {
      if (code_ > detail::qnum_inline_code_max)
      {
        throw std::overflow_error("QNum code uses the reserved out-of-line tag bit");
      }

      if (!sym_->packing().contains(code_)) throw std::invalid_argument("charge code outside this symmetry");
    }

    /// \brief Return whether the quantum number carries a valid symmetry context.
    /// \return `true` if this quantum number is initialized.
    auto valid() const -> bool { return sym_ != nullptr; }

    /// \brief Return the symmetry context of this quantum number.
    /// \return Symmetry handle corresponding to this quantum number.
    auto symmetry() const -> Symmetry
    {
      this->ensure_valid();
      return Symmetry{sym_};
    }

    /// \brief Return the inline packed irrep code.
    /// \return Canonical code in the low 63 bits.
    auto raw_code() const -> std::uint64_t
    {
      this->ensure_valid();
      return code_;
    }

    /// \brief Compare two quantum numbers for exact identity.
    /// \param other Other quantum number.
    /// \return `true` if both symmetry context and packed code match.
    auto operator==(QNum const& other) const -> bool = default;

    /// \brief Compare charges in canonical order for display, sorting, canonical forms and ordered maps.
    /// \details The identity comes first. This order has no symmetry-specific meaning.
    ///          For U(1), the QNum for +1 precedes the QNum for -1, whereas U1 compares by value.
    /// \pre Both charges are initialized and belong to the same symmetry.
    auto operator<=>(QNum const& other) const -> std::strong_ordering
    {
      DEBUG_PRECONDITION(this->valid() && sym_ == other.sym_,
                         "QNum::operator<=> requires initialized charges of the same symmetry");
      return code_ <=> other.code_;
    }

    /// \brief Return the identity irrep of a given symmetry.
    /// \param sym Symmetry context.
    /// \return Identity quantum number.
    static auto identity(Symmetry sym) -> QNum { return QNum(sym, 0); }

  private:
    friend class QNumList;
    friend class FusionChannelList;
    friend auto dual(QNum const&) -> QNum;
    friend auto is_identity(QNum const&) -> bool;
    friend auto degree(QNum const&) -> int;
    friend auto to_string(QNum const&) -> std::string;
    friend auto make_qnum(Symmetry, std::initializer_list<std::pair<std::string_view, QNumComponentValue>>) -> QNum;
    friend auto coerce(QNum const&, Symmetry) -> QNum;
    friend auto operator+(QNum const&, QNum const&) -> QNum;

    // Lists supply codes for their shared symmetry. Arithmetic supplies the checked rank from pack().
    static auto from_trusted_code(Symmetry sym, std::uint64_t code) -> QNum
    {
      QNum q;
      q.sym_ = sym.impl();
      q.code_ = code;
      return q;
    }

    /// \brief Throw if this quantum number is invalid.
    void ensure_valid() const
    {
      if (!this->valid())
      {
        throw std::logic_error("QNum is not initialized");
      }
    }

    detail::SymmetryImpl const* sym_ = nullptr;
    /// \brief Tagged payload; bit 63 is reserved for a future interned-pointer representation.
    std::uint64_t code_ = 0;
};

/// \brief Explicit sparse tensor space represented as quantum numbers with one shared symmetry.
/// \details `QNumList` keeps ordering and repeated labels explicit. See `docs/symmetry/qnum.md`.
class QNumList {
  public:
    /// \brief Construct an empty list tied to one symmetry.
    /// \param sym Symmetry carried by every element of the list.
    explicit QNumList(Symmetry sym) : sym_(sym) {}

    /// \brief Construct an ordered list of charges with the given symmetry.
    /// \pre Each charge is valid and belongs to sym.
    QNumList(Symmetry sym, std::initializer_list<QNum> values) : sym_(sym)
    {
      codes_.reserve(values.size());
      for (auto q : values)
        this->push_back(q);
    }

    /// \brief Copy trusted packed codes for internal use such as I/O and MPI.
    /// \pre The codes belong to sym. No code is validated or decoded.
    template <std::ranges::input_range Codes>
      requires std::integral<std::ranges::range_value_t<Codes>> &&
               (sizeof(std::ranges::range_value_t<Codes>) <= sizeof(std::uint64_t))
    QNumList(Symmetry sym, Codes&& codes) : sym_(sym)
    {
      if constexpr (std::ranges::contiguous_range<Codes> && std::ranges::sized_range<Codes>)
      {
        auto const block = std::span(codes);
        codes_.assign(block.begin(), block.end());
      }
      else
      {
        if constexpr (std::ranges::sized_range<Codes>) codes_.reserve(std::ranges::size(codes));
        std::ranges::copy(codes, std::back_inserter(codes_));
      }
    }

    /// \brief Return the symmetry shared by all entries.
    auto symmetry() const -> Symmetry { return sym_; }

    /// \brief Borrow the ordered codes. Mutating the list can invalidate this span.
    auto codes() const -> std::span<std::uint64_t const> { return codes_; }

    /// \brief Return the number of stored quantum numbers.
    auto size() const -> std::size_t { return codes_.size(); }

    /// \brief Return whether the list is empty.
    auto empty() const -> bool { return codes_.empty(); }

    /// \brief Reserve space for packed codes without adding entries.
    void reserve(std::size_t count) { codes_.reserve(count); }

    /// \brief Append a quantum number with the matching symmetry.
    /// \pre q is valid and belongs to the list symmetry.
    void push_back(QNum q)
    {
      this->verify_symmetry(q, "QNumList::push_back");
      codes_.push_back(q.raw_code());
    }

    /// \brief Remove all quantum numbers while keeping the list symmetry.
    void clear() { codes_.clear(); }

    /// \brief Test whether the list contains q.
    /// \pre q is valid and belongs to the list symmetry.
    auto contains(QNum q) const -> bool
    {
      this->verify_symmetry(q, "QNumList::contains");
      return std::ranges::find(codes_, q.raw_code()) != codes_.end();
    }

    /// \brief Sort entries by canonical packed order.
    void sort() { std::ranges::sort(codes_); }

    /// \brief Sort entries and remove duplicates.
    void normalize()
    {
      this->sort();
      codes_.erase(std::unique(codes_.begin(), codes_.end()), codes_.end());
    }

    /// \brief Reconstruct a charge by value from the shared symmetry and its code.
    auto operator[](std::size_t index) const -> QNum { return QNum::from_trusted_code(sym_, codes_[index]); }

    using const_iterator = detail::IndexedValueIterator<QNumList, QNum>;

    /// \brief Return an iterator to the first element.
    auto begin() const -> const_iterator { return {this, 0}; }

    /// \brief Return an iterator past the last element.
    auto end() const -> const_iterator { return {this, std::ssize(codes_)}; }

    /// \brief Compare two sparse irrep lists for exact equality.
    /// \param other Other sparse irrep list.
    /// \return `true` if symmetry and ordered values match.
    auto operator==(QNumList const& other) const -> bool = default;

  private:
    void verify_symmetry(QNum const& q, char const* operation) const
    {
      DEBUG_PRECONDITION(q.valid() && q.symmetry() == sym_, "charge must match the list symmetry", operation);
    }

    Symmetry sym_;
    std::vector<std::uint64_t> codes_;
};

static_assert(std::ranges::random_access_range<QNumList const>);

/// \brief An output sector and the zero-based index of one fusion vertex.
using FusionChannel = BasicFusionChannel<QNum>;

/// \brief Ordered vertices of Symmetry::fuse with one shared symmetry.
/// \details Copies borrow the same immutable list from the symmetry. A unique result
///          is stored inline. Indexed access and iteration return independent channel values.
class FusionChannelList {
  public:
    using value_type = FusionChannel;
    using const_iterator = detail::IndexedValueIterator<FusionChannelList, FusionChannel>;

    auto symmetry() const -> Symmetry { return sym_; }
    auto size() const -> std::size_t { return channels_ ? channels_->size() : 1; }
    auto empty() const -> bool { return this->size() == 0; }

    auto operator[](std::size_t index) const -> FusionChannel
    {
      if (!channels_) return {QNum::from_trusted_code(sym_, sum_), 0};
      auto const& [code, vertex] = (*channels_)[index];
      return {QNum::from_trusted_code(sym_, code), vertex};
    }

    auto front() const -> FusionChannel { return (*this)[0]; }
    auto back() const -> FusionChannel { return (*this)[this->size() - 1]; }
    auto begin() const -> const_iterator { return {this, 0}; }
    auto end() const -> const_iterator { return {this, std::ssize(*this)}; }
    auto operator==(FusionChannelList const& other) const -> bool
    {
      return sym_ == other.sym_ && std::ranges::equal(*this, other);
    }

  private:
    friend class Symmetry;
    using PackedChannel = BasicFusionChannel<std::uint64_t>;

    FusionChannelList(Symmetry sym, std::uint64_t sum) : sym_(sym), sum_(sum) {}
    FusionChannelList(Symmetry sym, std::vector<PackedChannel> const* channels) : sym_(sym), channels_(channels) {}

    Symmetry sym_;
    std::vector<PackedChannel> const* channels_ = nullptr;
    std::uint64_t sum_ = 0;
};

static_assert(std::ranges::random_access_range<FusionChannelList const>);

/// \brief Count the fusion vertices from a and b to c, returning zero for a forbidden sector.
/// \throws std::invalid_argument If the sectors belong to different symmetries.
/// \throws std::overflow_error If the product multiplicity exceeds std::size_t.
auto multiplicity(QNum const& a, QNum const& b, QNum const& c) -> std::size_t;

} // namespace uni20::symmetry

namespace uni20::detail
{

/// \brief Throw for a value whose type does not belong to the component it is given to.
/// \param component Named factor of the symmetry.
/// \param value_type Factor type of the value, such as `U(1)` or `Z(3)`.
[[noreturn]] inline void throw_component_value_mismatch(SymmetryFactorSpec const& component,
                                                        std::string const& value_type)
{
  throw std::invalid_argument("symmetry component " + component.name + " is " +
                              std::string{component.factor->type_name()} + " and does not take a " + value_type +
                              " value");
}

/// \brief Encode a value belonging to a fixed symmetry factor such as U(1) or parity.
template <class Q>
inline auto encode_component_value(SymmetryFactorSpec const& component, Q const& value) -> std::uint64_t
{
  auto const* factor = dynamic_cast<SymmetryFactor<Q> const*>(component.factor);
  if (factor == nullptr) throw_component_value_mismatch(component, std::string{SymmetryFactorTraits<Q>::type_name()});
  return factor->encode(value);
}

/// \brief Encode a `ZN` value for a named component.
/// \throws std::invalid_argument If the component is not the cyclic factor of the value's order.
/// \param component Named factor of the symmetry.
/// \param value Cyclic charge.
/// \return Packed factor-local code.
inline auto encode_component_value(SymmetryFactorSpec const& component, symmetry::ZN const& value) -> std::uint64_t
{
  auto const* factor = dynamic_cast<ZnFactor const*>(component.factor);
  if (factor == nullptr || factor->order() != value.order())
  {
    throw_component_value_mismatch(component, "Z(" + std::to_string(value.order()) + ")");
  }
  return factor->encode(value);
}

} // namespace uni20::detail

namespace uni20::symmetry
{

/// \brief Construct a packed `QNum` from named component values.
/// \details A U(1) component takes a `U1` or an integer. Give each other component its own
///          factor value, including the order for cyclic charges and the parity type for signs.
/// \throws std::invalid_argument If a name is unknown or repeated, or a value does not belong to the
///         factor of its component.
/// \param sym Target symmetry.
/// \param values Named component assignments. Missing components default to the identity.
/// \return Packed quantum number in the requested symmetry.
inline auto make_qnum(Symmetry sym, std::initializer_list<std::pair<std::string_view, QNumComponentValue>> values)
    -> QNum
{
  auto const* impl = sym.impl();
  std::vector<std::uint64_t> codes(impl->factor_count(), 0);
  std::vector<bool> seen(impl->factor_count(), false);

  for (auto const& [name, value] : values)
  {
    auto const index = impl->find_factor(name);
    if (!index.has_value())
    {
      throw std::invalid_argument("unknown symmetry component name: " + std::string{name});
    }
    if (seen[*index])
    {
      throw std::invalid_argument("duplicate symmetry component assignment: " + std::string{name});
    }
    seen[*index] = true;

    auto const& component = impl->factors()[*index];
    codes[*index] =
        std::visit([&](auto const& typed) { return detail::encode_component_value(component, typed); }, value);
  }

  return QNum(sym, impl->pack(codes));
}

/// \brief Return the dual irrep of a quantum number.
/// \param q Quantum number to dualize.
/// \return Dual quantum number in the same symmetry.
inline auto dual(QNum const& q) -> QNum
{
  auto const sym = q.symmetry();
  auto const* impl = q.sym_;
  auto codes = impl->packing().unpack_validated(q.code_);
  for (std::size_t i = 0; i < codes.size(); ++i)
  {
    codes[i] = impl->factors()[i].factor->dual_code(codes[i]);
  }
  return QNum::from_trusted_code(sym, impl->pack(codes));
}

/// \brief Return whether a quantum number is the identity irrep.
/// \param q Quantum number to test.
/// \return `true` if every factor is the identity.
inline auto is_identity(QNum const& q) -> bool { return q.raw_code() == 0; }

/// \brief Return the integral degree of a quantum number.
/// \throws std::overflow_error If the product of factor degrees exceeds int.
/// \param q Quantum number to inspect.
/// \return Product of factor degrees.
inline auto degree(QNum const& q) -> int
{
  auto const* impl = q.sym_;
  auto const codes = impl->unpack(q.code_);
  int result = 1;
  for (std::size_t i = 0; i < codes.size(); ++i)
  {
    int const factor_degree = impl->factors()[i].factor->degree_code(codes[i]);
    if (factor_degree > std::numeric_limits<int>::max() / result)
      throw std::overflow_error("product degree exceeds int");
    result *= factor_degree;
  }
  return result;
}

} // namespace uni20::symmetry

namespace uni20::detail
{
/// \brief Read a factor-local code through the adapter matching the named component.
template <class Factor> auto decode_component(symmetry::QNum const& q, std::string_view name, std::string_view type)
{
  auto const* impl = q.symmetry().impl();
  auto const index = impl->find_factor(name);
  if (!index) throw std::invalid_argument("unknown symmetry component name: " + std::string{name});
  auto const* factor = dynamic_cast<Factor const*>(impl->factors()[*index].factor);
  if (factor == nullptr)
    throw std::invalid_argument("requested " + std::string{type} + " component from a non-" + std::string{type} +
                                " factor");
  return factor->decode(impl->unpack(q.raw_code())[*index]);
}
} // namespace uni20::detail

namespace uni20::symmetry
{

/// \brief Read one named U(1) component from a quantum number.
/// \throws std::invalid_argument If the name is unknown or the component is not a U(1) factor.
/// \param q Quantum number to decode.
/// \param name Name of the requested symmetry component.
/// \return U(1) charge for that component.
inline auto u1_component(QNum const& q, std::string_view name) -> U1
{
  return detail::decode_component<detail::SymmetryFactor<U1>>(q, name, "U(1)");
}

/// \brief Read one named `Z(N)` component from a quantum number.
/// \throws std::invalid_argument If the name is unknown or the component is not a `Z(N)` factor.
/// \param q Quantum number to decode.
/// \param name Name of the requested symmetry component.
/// \return Cyclic charge for that component, carrying the order of its factor.
inline auto zn_component(QNum const& q, std::string_view name) -> ZN
{
  return detail::decode_component<detail::ZnFactor>(q, name, "Z(N)");
}

/// \brief Read one named parity charge.
/// \throws std::invalid_argument If the name is unknown or the component is not a parity factor.
inline auto parity_component(QNum const& q, std::string_view name) -> Parity
{
  return detail::decode_component<detail::SymmetryFactor<Parity>>(q, name, "Parity");
}

/// \brief Read the fermion parity of a named factor.
inline auto fermion_parity_component(QNum const& q, std::string_view name) -> FermionParity
{
  return detail::decode_component<detail::SymmetryFactor<FermionParity>>(q, name, "FermionParity");
}

#if UNI20_HAS_MPREAL
/// \brief Read the spin of a named SU(2) factor.
inline auto su2_component(QNum const& q, std::string_view name) -> SU2
{
  return detail::decode_component<detail::SymmetryFactor<SU2>>(q, name, "SU(2)");
}
#endif

/// \brief Coerce a quantum number into a related symmetry by named components.
/// \param q Source quantum number.
/// \param target Target symmetry.
/// \return Coerced quantum number in the target symmetry.
inline auto coerce(QNum const& q, Symmetry target) -> QNum
{
  auto const source = q.symmetry();
  if (source == target)
  {
    return q;
  }

  auto const* source_impl = source.impl();
  auto const* target_impl = target.impl();
  auto const source_codes = source_impl->unpack(q.code_);

  std::vector<std::uint64_t> target_codes(target_impl->factor_count(), 0);
  for (std::size_t i = 0; i < target_impl->factor_count(); ++i)
  {
    auto const& target_factor = target_impl->factors()[i];
    auto const source_index = source_impl->find_factor(target_factor.name);
    if (!source_index.has_value())
    {
      target_codes[i] = 0;
      continue;
    }

    auto const& source_factor = source_impl->factors()[*source_index];
    if (source_factor.factor != target_factor.factor)
    {
      throw std::invalid_argument("cannot coerce between differently typed symmetry components");
    }
    target_codes[i] = source_codes[*source_index];
  }

  for (std::size_t i = 0; i < source_impl->factor_count(); ++i)
  {
    auto const& source_factor = source_impl->factors()[i];
    auto const target_index = target_impl->find_factor(source_factor.name);
    if (!target_index.has_value() && source_codes[i] != 0)
    {
      throw std::invalid_argument("cannot drop a non-identity symmetry component during coercion");
    }
  }

  return QNum(target, target_impl->pack(target_codes));
}

/// \brief Add two quantum numbers when the fusion result is uniquely defined.
/// \param lhs Left operand.
/// \param rhs Right operand.
/// \return Sum in the shared symmetry context.
inline auto operator+(QNum const& lhs, QNum const& rhs) -> QNum
{
  auto const sym = lhs.symmetry();
  if (sym != rhs.symmetry())
  {
    throw std::invalid_argument("QNum operator+ requires identical symmetry contexts");
  }

  if (sym.fusion_style() != FusionStyle::unique)
    throw std::invalid_argument("QNum operator+ requires unique fusion, use Symmetry::fuse");

  auto const* impl = lhs.sym_;
  auto codes = impl->packing().unpack_validated(lhs.code_);
  auto const rhs_codes = impl->packing().unpack_validated(rhs.code_);
  for (std::size_t i = 0; i < codes.size(); ++i)
  {
    codes[i] = impl->factors()[i].factor->add_codes(codes[i], rhs_codes[i]);
  }
  return QNum::from_trusted_code(sym, impl->pack(codes));
}

} // namespace uni20::symmetry

namespace uni20::detail
{
template <class Visitor> void for_each_factor_code(symmetry::QNum const& q, Visitor&& visit)
{
  auto const* impl = q.symmetry().impl();
  auto const codes = impl->unpack(q.raw_code());
  for (std::size_t i = 0; i < codes.size(); ++i) visit(impl->factors()[i], codes[i]);
}

/// \brief Join complete factor labels into a sector and apply the requested headings.
inline auto format_sector(symmetry::QNum const& q, symmetry::factor_heading heading,
                          label_notation notation) -> std::string
{
  std::string result;
  bool first = true;
  for_each_factor_code(q, [&](auto const& spec, std::uint64_t code) {
    if (!first) result += ',';
    first = false;
    if (heading != symmetry::factor_heading::values)
    {
      result += spec.name;
      if (heading == symmetry::factor_heading::types)
      {
        result += ':';
        result += spec.factor->type_name();
      }
      result += '=';
    }
    result += spec.factor->format_code(code, notation);
  });
  if (first) return "()";
  return result;
}

/// \brief Parse sector headings, then shared factor notation, then string field layout.
template <class StringFormatter> struct sector_formatter : StringFormatter
{
    template <class ParseContext> constexpr auto parse(ParseContext& ctx)
    {
      if (take_label_option(ctx, "values"))
        heading_ = symmetry::factor_heading::values;
      else
        heading_ = parse_factor_heading(ctx, symmetry::factor_heading::labels);
      notation_ = parse_label_notation(ctx);
      return StringFormatter::parse(ctx);
    }

    template <class FormatContext> auto format(symmetry::QNum const& q, FormatContext& ctx) const
    {
      return StringFormatter::format(format_sector(q, heading_, notation_), ctx);
    }

  private:
    symmetry::factor_heading heading_ = symmetry::factor_heading::labels;
    label_notation notation_ = label_notation::decimal;
};
} // namespace uni20::detail

namespace uni20::symmetry
{

/// \brief Visit each named symmetry factor and its complete irrep label in specification order.
/// \details A factor with a compound label still produces one visit. The trivial symmetry produces
///          zero visits. Both strings are valid for the duration of the call to the visitor.
template <class Visitor> void for_each_formatted_factor(QNum const& q, Visitor&& visit)
{
  detail::for_each_factor_code(q, [&](auto const& spec, std::uint64_t code) {
    visit(spec.name, spec.factor->format_code(code));
  });
}

/// \brief Format a quantum number as comma-separated named factors.
inline auto to_string(QNum const& q) -> std::string
{
  return detail::format_sector(q, factor_heading::labels, label_notation::decimal);
}

/// \brief Borrowed row-major associator, labelled by the intermediate sectors of each tree.
template <detail::SymbolReal T> struct FMatrix
{
    std::span<QNum const> left, right;
    std::span<T const> values;

    auto operator[](std::size_t row, std::size_t column) const -> T const&
    {
      return values[row * right.size() + column];
    }
};

} // namespace uni20::symmetry

/// \brief Format a sector with shared heading and notation options.
template <>
struct fmt::formatter<uni20::symmetry::QNum> : uni20::detail::sector_formatter<fmt::formatter<std::string_view>>
{};

namespace std
{
template <> struct formatter<uni20::symmetry::QNum, char> : uni20::detail::sector_formatter<formatter<std::string_view>>
{};

template <> struct hash<uni20::symmetry::QNum>
{
    /// \brief Hash the packed code. Equality also compares symmetry contexts.
    auto operator()(uni20::symmetry::QNum const& q) const noexcept -> std::size_t
    {
      return uni20::OrderedCodeHash{}(std::array{q.valid() ? q.raw_code() : 0});
    }
};
} // namespace std
