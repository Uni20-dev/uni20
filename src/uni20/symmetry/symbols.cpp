#include <uni20/common/insert_only_table.hpp>
#include <uni20/common/ordered_code_hash.hpp>
#include <uni20/symmetry/qnum.hpp>
#if UNI20_HAS_MPREAL
#include <uni20/core/mpreal.hpp>
#endif

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <mutex>
#include <ranges>
#include <tuple>
#include <typeindex>
#include <utility>

namespace uni20::detail
{
auto SymmetryFactorBase::fuse_codes(Code a, Code b) const -> std::vector<Channel>
{
  return {{this->add_codes(a, b), 0}};
}

auto SymmetryFactorBase::multiplicity_code(Code a, Code b, Code c) const -> std::size_t
{
  if (this->fusion_style() == symmetry::FusionStyle::unique) return this->add_codes(a, b) == c;
  return std::ranges::count(this->fuse_codes(a, b), c, &Channel::sector);
}

auto SymmetryFactorBase::exact_F_code(Code a, Code b, Code c, Code d, Code e, Code f) const -> Symbol
{
  if (!this->has_trivial_associator()) throw std::logic_error("factor has no exact associator implementation");
  if (this->add_codes(a, b) != e || this->add_codes(b, c) != f || this->add_codes(e, c) != d ||
      this->add_codes(a, f) != d)
    throw std::invalid_argument("inadmissible associator channels");
  return Symbol(1);
}

auto SymmetryFactorBase::exact_R_code(Code a, Code b, Code c) const -> Symbol
{
  if (this->braiding_style() != symmetry::BraidingStyle::bosonic)
    throw std::logic_error("factor has no exact exchange implementation");
  if (this->add_codes(a, b) != c) throw std::invalid_argument("inadmissible exchange channel");
  return Symbol(1);
}

auto SymmetryFactorBase::exact_kappa_code(Code) const -> Symbol
{
  if (!this->has_trivial_associator()) throw std::logic_error("factor has no exact indicator implementation");
  return Symbol(1);
}

auto SymmetryFactorBase::exact_twist_code(Code) const -> Symbol
{
  if (this->braiding_style() != symmetry::BraidingStyle::bosonic)
    throw std::logic_error("factor has no exact twist implementation");
  return Symbol(1);
}

auto SymmetryFactorBase::exact_dimension_code(Code a) const -> Symbol
{
  if (this->fusion_style() != symmetry::FusionStyle::unique)
    throw std::logic_error("factor has no exact dimension implementation");
  return Symbol(this->degree_code(a));
}

using Code = SymmetryFactorBase::Code;

// Each symbol uses the same number of labels for packed and factor-local
// keys. The symmetry lock protects both maps across all precisions.
template <std::size_t N, auto Method> class ExactTable {
    using Key = std::array<Code, N>;

  public:
    auto get(SymmetryImpl const& sym, Key const& packed) -> ExactSymbol const&
    {
      auto it = products_.find(packed);
      if (it == products_.end()) it = products_.emplace(packed, this->product(sym, packed)).first;
      return it->second;
    }

  private:
    static auto coefficient(SymmetryFactorBase const& factor, Key const& codes) -> ExactSymbol
    {
      return std::apply([&](auto... args) { return (factor.*Method)(args...); }, codes);
    }

    auto product(SymmetryImpl const& sym, Key const& packed) -> ExactSymbol
    {
      auto const factors = sym.factors();
      if (factors.size() == 1) return coefficient(*factors.front().factor, packed);
      std::vector<Key> local(factors.size());
      for (std::size_t k = 0; k < N; ++k)
      {
        auto const components = sym.unpack(packed[k]);
        for (std::size_t j = 0; j < factors.size(); ++j)
          local[j][k] = components[j];
      }
      ExactSymbol result(1);
      for (std::size_t j = 0; j < factors.size(); ++j)
      {
        // Identical local labels can occur with many different spectator factors.
        auto const* factor = factors[j].factor;
        auto& values = local_[factor];
        auto it = values.find(local[j]);
        if (it == values.end()) it = values.emplace(local[j], coefficient(*factor, local[j])).first;
        result = result * it->second;
      }
      return result;
    }

    std::map<Key, ExactSymbol> products_;
    std::map<SymmetryFactorBase const*, std::map<Key, ExactSymbol>> local_;
};

struct SymbolStoreBase
{
    virtual ~SymbolStoreBase() = default;
};

// Channel vectors stay with the symmetry. Table growth preserves their storage,
// so previously returned views and product traversals can keep reading them.
struct FusionTables
{
    using Channels = std::vector<SymmetryFactorBase::Channel>;
    InsertOnlyTable<std::array<Code, 2>, Channels, OrderedCodeHash> channels;
    InsertOnlyTable<std::array<Code, 3>, Channels, OrderedCodeHash> local_channels;
    InsertOnlyTable<std::array<Code, 3>, std::size_t, OrderedCodeHash> multiplicities;
};

// A symmetry owns the factor-local and product exact values, shared by all
// precisions. The fusion tables are independent of the exact-symbol lock.
class SymbolCache {
  public:
    template <SymbolReal T> auto store(symmetry::Symmetry sym, Precision p) -> SymbolStore<T>&
    {
      require_precision<T>(p);
      if (p.is_exact()) throw std::invalid_argument("a symbol table needs finite precision");
      std::lock_guard lock(mutex_);
      auto const key = std::pair{std::type_index(typeid(T)), p.bit_count()};
      auto it = stores_.find(key);
      if (it == stores_.end()) it = stores_.emplace(key, std::make_unique<SymbolStore<T>>(sym, p)).first;
      return static_cast<SymbolStore<T>&>(*it->second);
    }

    auto fusion() -> FusionTables& { return fusion_; }

  private:
    template <SymbolReal T> friend class SymbolStore;

    template <std::size_t N, auto Method>
    auto exact(SymmetryImpl const& sym, ExactTable<N, Method>& table,
               std::array<Code, N> const& key) -> ExactSymbol const&
    {
      std::lock_guard lock(mutex_);
      return table.get(sym, key);
    }

    FusionTables fusion_;
    std::mutex mutex_;
    ExactTable<6, &SymmetryFactorBase::exact_F_code> F_;
    ExactTable<3, &SymmetryFactorBase::exact_R_code> R_;
    ExactTable<1, &SymmetryFactorBase::exact_kappa_code> kappa_;
    ExactTable<1, &SymmetryFactorBase::exact_twist_code> twist_;
    ExactTable<1, &SymmetryFactorBase::exact_dimension_code> dimension_;
    std::map<std::pair<std::type_index, Precision::bit_count_type>, std::unique_ptr<SymbolStoreBase>> stores_;
};

// A bound table reads converted entries directly. Only a miss needs the
// symmetry-wide lock for the exact value shared by all precisions.
template <SymbolReal T> class SymbolStore final : public SymbolStoreBase {
    using Q = symmetry::QNum;
    using Matrix = symmetry::FMatrix<T>;
    struct OwnedMatrix
    {
        std::vector<Q> left, right;
        std::vector<T> values;
        auto view() const -> Matrix { return {left, right, values}; }
    };
    template <std::size_t N> using Values = InsertOnlyTable<std::array<Code, N>, T, OrderedCodeHash>;

  public:
    SymbolStore(symmetry::Symmetry sym, Precision p) : sym_(sym), p_(p), cache_(sym.impl()->symbols()) {}

    auto F(Q const& a, Q const& b, Q const& c, Q const& d, Q const& e, Q const& f) -> T const&
    {
      return this->lookup(F_, cache_.F_, this->checked_codes(a, b, c, d, e, f));
    }
    auto R(Q const& a, Q const& b, Q const& c) -> T const&
    {
      return this->lookup(R_, cache_.R_, this->checked_codes(a, b, c));
    }
    auto kappa(Q const& a) -> T const& { return this->lookup(kappa_, cache_.kappa_, this->checked_codes(a)); }
    auto twist(Q const& a) -> T const& { return this->lookup(twist_, cache_.twist_, this->checked_codes(a)); }
    auto dimension(Q const& a) -> T const&
    {
      return this->lookup(dimension_, cache_.dimension_, this->checked_codes(a));
    }

    auto matrix(Q const& a, Q const& b, Q const& c, Q const& d) -> Matrix
    {
      auto const outer = this->checked_codes(a, b, c, d);
      auto build = [&] {
        // Fusion, independent of coefficient values, determines both axes.
        auto admits = [&](Q const& x, Q const& y, std::size_t first_index) {
          auto const count = multiplicity(x, y, d);
          if (count == 0) return false;
          if (first_index != 0 || count > 1) throw std::logic_error("FMatrix requires multiplicity-free vertices");
          return true;
        };
        OwnedMatrix result;
        for (auto const& [e, index] : sym_.fuse(a, b))
          if (admits(e, c, index)) result.left.push_back(e);
        for (auto const& [f, index] : sym_.fuse(b, c))
          if (admits(a, f, index)) result.right.push_back(f);
        for (auto const& e : result.left)
          for (auto const& f : result.right)
            result.values.push_back(
                this->lookup(F_, cache_.F_, {outer[0], outer[1], outer[2], outer[3], e.raw_code(), f.raw_code()}));
        return result;
      };
      return matrices_.get_or_compute(outer, build).view();
    }

  private:
    auto checked_codes(auto const&... sectors) const
    {
      if (((sectors.symmetry() != sym_) || ...)) throw std::invalid_argument("symbol needs identical symmetries");
      return std::array{sectors.raw_code()...};
    }

    template <std::size_t N, auto Method>
    auto lookup(Values<N>& values, ExactTable<N, Method>& table, std::array<Code, N> const& key) -> T const&
    {
      return values.get_or_compute(key, [&] {
        ExactSymbol const& exact = cache_.exact(*sym_.impl(), table, key);
        return exact.at<T>(p_);
      });
    }

    symmetry::Symmetry sym_;
    Precision p_;
    SymbolCache& cache_;
    Values<6> F_;
    Values<3> R_;
    Values<1> kappa_, twist_, dimension_;
    InsertOnlyTable<std::array<Code, 4>, OwnedMatrix, OrderedCodeHash> matrices_;
};

SymmetryImpl::SymmetryImpl(std::vector<SymmetryFactorSpec> factors)
    : factors_(std::move(factors)), packing_(packing_axes(factors_)), symbols_(std::make_unique<SymbolCache>())
{
  for (std::size_t i = 0; i < factors_.size(); ++i)
  {
    auto const& factor = *factors_[i].factor;
    fusion_style_ = symmetry::product_style(fusion_style_, factor.fusion_style());
    braiding_style_ = symmetry::product_style(braiding_style_, factor.braiding_style());
    trivial_associator_ = trivial_associator_ && factor.has_trivial_associator();
    auto const [it, inserted] = index_by_name_.emplace(factors_[i].name, i);
    if (!inserted)
    {
      throw std::invalid_argument("duplicate symmetry component name: " + it->first);
    }
  }
  // A single factor can use the packed code directly. Only cache unique-fusion products.
  if (factors_.size() > 1 && fusion_style_ == symmetry::FusionStyle::unique)
  {
    charges_ = std::make_unique<ChargeCache>();
  }
  canonical_string_ = build_canonical_string(factors_);
}

SymmetryImpl::~SymmetryImpl() = default;
} // namespace uni20::detail

namespace uni20::symmetry
{
namespace
{
using Code = std::uint64_t;
using Channels = detail::FusionTables::Channels;

auto fusion_channels(Symmetry sym, Code a, Code b) -> Channels
{
  auto const* impl = sym.impl();
  if (impl->factor_count() == 1)
  {
    // A single factor already returns packed sectors in vertex order.
    auto channels = impl->factors().front().factor->fuse_codes(a, b);
    for (auto const& channel : channels)
      (void)QNum(sym, channel.sector);
    return channels;
  }
  auto const lhs = impl->unpack(a);
  auto const rhs = impl->unpack(b);
  Channels outputs;
  std::vector<Channels const*> choices(lhs.size());
  std::vector<Code> codes(lhs.size());
  std::size_t vertex_count = 1;
  for (std::size_t i = 0; i < lhs.size(); ++i)
  {
    auto const& factor = *impl->factors()[i].factor;
    if (factor.fusion_style() == FusionStyle::unique)
    {
      codes[i] = factor.add_codes(lhs[i], rhs[i]);
      continue;
    }
    // Changing a spectator leaves this factor position and its ordered operands unchanged.
    auto const& local = impl->symbols().fusion().local_channels.get_or_compute(
        {i, lhs[i], rhs[i]}, [&] { return factor.fuse_codes(lhs[i], rhs[i]); });
    choices[i] = &local;
    if (local.empty()) return {};
    if (local.size() > outputs.max_size() / vertex_count) throw std::length_error("too many fusion vertices");
    vertex_count *= local.size();
  }

  outputs.reserve(vertex_count);
  auto const same_sector = [](auto const& x, auto const& y) { return x.sector == y.sector; };
  auto append = [&](auto const& self, std::size_t i, std::size_t index) -> void {
    if (i == choices.size())
    {
      QNum const sector(sym, impl->pack(codes));
      outputs.push_back({sector.raw_code(), index});
      return;
    }
    // A unique factor supplied its only output above and has no vertex digit to add.
    if (!choices[i]) return self(self, i + 1, index);
    for (auto vertices : *choices[i] | std::views::chunk_by(same_sector))
    {
      codes[i] = vertices.front().sector;
      // Append one mixed-radix digit. The last factor varies fastest.
      for (auto const& vertex : vertices)
        self(self, i + 1, index * vertices.size() + vertex.index);
    }
  };
  append(append, 0, 0);
  std::ranges::sort(outputs, {}, [](auto const& ch) { return std::pair{ch.sector, ch.index}; });
  return outputs;
}

auto direct_multiplicity(detail::SymmetryImpl const& sym, Code a, Code b, Code c) -> std::size_t
{
  auto const n = sym.factor_count();
  if (n == 0) return 1;
  if (n == 1) return sym.factors().front().factor->multiplicity_code(a, b, c);

  // A single vertex query need not enumerate (or even be able to pack) every output.
  std::array<Code, 3 * 8> local;
  std::vector<Code> extra;
  if (3 * n > local.size()) extra.resize(3 * n);
  auto const storage = extra.empty() ? std::span{local}.first(3 * n) : std::span{extra};
  auto const lhs = storage.first(n);
  auto const rhs = storage.subspan(n, n);
  auto const out = storage.last(n);
  sym.packing().unpack_validated(a, lhs);
  sym.packing().unpack_validated(b, rhs);
  sym.packing().unpack_validated(c, out);
  std::size_t result = 1;
  for (std::size_t i = 0; i < out.size(); ++i)
  {
    auto const count = sym.factors()[i].factor->multiplicity_code(lhs[i], rhs[i], out[i]);
    if (count == 0) return 0;
    if (count > std::numeric_limits<std::size_t>::max() / result)
      throw std::overflow_error("fusion multiplicity exceeds size_t");
    result *= count;
  }
  return result;
}
} // namespace

auto Symmetry::fuse(QNum const& a, QNum const& b) const -> FusionChannelList
{
  if (a.symmetry() != *this || b.symmetry() != *this) throw std::invalid_argument("fusion needs identical symmetries");
  if (this->fusion_style() == FusionStyle::unique) return FusionChannelList{*this, (a + b).raw_code()};

  auto& table = this->impl()->symbols().fusion().channels;
  auto const& channels = table.get_or_compute({a.raw_code(), b.raw_code()},
                                              [&] { return fusion_channels(*this, a.raw_code(), b.raw_code()); });
  return FusionChannelList{*this, &channels};
}

auto multiplicity(QNum const& a, QNum const& b, QNum const& c) -> std::size_t
{
  auto const sym = a.symmetry();
  if (b.symmetry() != sym || c.symmetry() != sym) throw std::invalid_argument("fusion needs identical symmetries");
  auto const* impl = sym.impl();
  auto& table = impl->symbols().fusion().multiplicities;
  return table.get_or_compute({a.raw_code(), b.raw_code(), c.raw_code()},
                              [&] { return direct_multiplicity(*impl, a.raw_code(), b.raw_code(), c.raw_code()); });
}

template <detail::SymbolReal T> auto Symmetry::symbols(Precision p) const -> SymbolTable<T>
{
  return SymbolTable<T>{this->impl()->symbols().store<T>(*this, p)};
}

template <detail::SymbolReal T>
auto SymbolTable<T>::F(QNum const& a, QNum const& b, QNum const& c, QNum const& d, QNum const& e,
                       QNum const& f) const -> Result
{
  return store_->F(a, b, c, d, e, f);
}

template <detail::SymbolReal T>
auto SymbolTable<T>::F_matrix(QNum const& a, QNum const& b, QNum const& c, QNum const& d) const -> FMatrix<T>
{
  return store_->matrix(a, b, c, d);
}

template <detail::SymbolReal T> auto SymbolTable<T>::R(QNum const& a, QNum const& b, QNum const& c) const -> Result
{
  return store_->R(a, b, c);
}

template <detail::SymbolReal T> auto SymbolTable<T>::kappa(QNum const& a) const -> Result { return store_->kappa(a); }

template <detail::SymbolReal T> auto SymbolTable<T>::twist(QNum const& a) const -> Result { return store_->twist(a); }

template <detail::SymbolReal T> auto SymbolTable<T>::dimension(QNum const& a) const -> Result
{
  return store_->dimension(a);
}

template class SymbolTable<float>;
template auto Symmetry::symbols<float>(Precision) const -> SymbolTable<float>;
template class SymbolTable<double>;
template auto Symmetry::symbols<double>(Precision) const -> SymbolTable<double>;
template class SymbolTable<long double>;
template auto Symmetry::symbols<long double>(Precision) const -> SymbolTable<long double>;
#if UNI20_HAS_FLOAT128
template class SymbolTable<float128>;
template auto Symmetry::symbols<float128>(Precision) const -> SymbolTable<float128>;
#endif
#if UNI20_HAS_MPREAL
template class SymbolTable<mpreal>;
template auto Symmetry::symbols<mpreal>(Precision) const -> SymbolTable<mpreal>;
#endif

} // namespace uni20::symmetry
