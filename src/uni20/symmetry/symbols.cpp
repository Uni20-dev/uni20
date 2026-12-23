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
#include <shared_mutex>
#include <tuple>
#include <typeindex>
#include <unordered_map>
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

// Mix the packed codes in argument order, as in the QNum hash. A warm
// request never unpacks a label or searches the factor tables.
struct SymbolHash
{
    template <std::size_t N> auto operator()(std::array<Code, N> const& codes) const noexcept -> std::size_t
    {
      std::size_t seed = 0;
      for (auto code : codes)
        seed ^= code + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
      return seed;
    }
};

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

// A symmetry owns the factor-local and product exact values, shared by all
// precisions. Only table creation and misses need the symmetry-wide lock.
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

  private:
    template <SymbolReal T> friend class SymbolStore;

    template <std::size_t N, auto Method>
    auto exact(SymmetryImpl const& sym, ExactTable<N, Method>& table,
               std::array<Code, N> const& key) -> ExactSymbol const&
    {
      std::lock_guard lock(mutex_);
      return table.get(sym, key);
    }

    std::mutex mutex_;
    ExactTable<6, &SymmetryFactorBase::exact_F_code> F_;
    ExactTable<3, &SymmetryFactorBase::exact_R_code> R_;
    ExactTable<1, &SymmetryFactorBase::exact_kappa_code> kappa_;
    ExactTable<1, &SymmetryFactorBase::exact_twist_code> twist_;
    ExactTable<1, &SymmetryFactorBase::exact_dimension_code> dimension_;
    std::map<std::pair<std::type_index, Precision::bit_count_type>, std::unique_ptr<SymbolStoreBase>> stores_;
};

// Each store has its own readers-writer lock. Only misses acquire the
// symmetry lock while holding this lock. References survive rehashing
// and published values never change.
template <SymbolReal T> class SymbolStore final : public SymbolStoreBase {
    using Q = symmetry::QNum;
    using Matrix = symmetry::FMatrix<T>;
    struct OwnedMatrix
    {
        std::vector<Q> left, right;
        std::vector<T> values;
        auto view() const -> Matrix { return {left, right, values}; }
    };
    template <std::size_t N> using Values = std::unordered_map<std::array<Code, N>, T, SymbolHash>;

  public:
    SymbolStore(symmetry::Symmetry sym, Precision p) : sym_(sym), p_(p), cache_(sym.impl()->symbols()) {}

    auto F(Q const& a, Q const& b, Q const& c, Q const& d, Q const& e, Q const& f) -> T const&
    {
      return this->lookup(F_, cache_.F_, a, b, c, d, e, f);
    }
    auto R(Q const& a, Q const& b, Q const& c) -> T const& { return this->lookup(R_, cache_.R_, a, b, c); }
    auto kappa(Q const& a) -> T const& { return this->lookup(kappa_, cache_.kappa_, a); }
    auto twist(Q const& a) -> T const& { return this->lookup(twist_, cache_.twist_, a); }
    auto dimension(Q const& a) -> T const& { return this->lookup(dimension_, cache_.dimension_, a); }

    auto matrix(Q const& a, Q const& b, Q const& c, Q const& d) -> Matrix
    {
      auto const outer = this->checked_codes(a, b, c, d);
      {
        std::shared_lock lock(mutex_);
        if (auto it = matrices_.find(outer); it != matrices_.end()) return it->second.view();
      }
      std::unique_lock lock(mutex_);
      if (auto it = matrices_.find(outer); it != matrices_.end()) return it->second.view();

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
              this->converted(F_, cache_.F_, {outer[0], outer[1], outer[2], outer[3], e.raw_code(), f.raw_code()}));
      return matrices_.emplace(outer, std::move(result)).first->second.view();
    }

  private:
    auto checked_codes(auto const&... sectors) const
    {
      if (((sectors.symmetry() != sym_) || ...)) throw std::invalid_argument("symbol needs identical symmetries");
      return std::array{sectors.raw_code()...};
    }

    template <std::size_t N, auto Method>
    auto lookup(Values<N>& values, ExactTable<N, Method>& table, auto const&... sectors) -> T const&
    {
      auto const key = this->checked_codes(sectors...);
      {
        std::shared_lock lock(mutex_);
        if (auto it = values.find(key); it != values.end()) return it->second;
      }
      std::unique_lock lock(mutex_);
      return this->converted(values, table, key);
    }

    // Called with the exclusive store lock held. A matrix miss fills the
    // same scalar store as an individual lookup, without locking twice.
    template <std::size_t N, auto Method>
    auto converted(Values<N>& values, ExactTable<N, Method>& table, std::array<Code, N> const& key) -> T const&
    {
      auto it = values.find(key);
      if (it == values.end())
      {
        ExactSymbol const& exact = cache_.exact(*sym_.impl(), table, key);
        it = values.emplace(key, exact.at<T>(p_)).first;
      }
      return it->second;
    }

    symmetry::Symmetry sym_;
    Precision p_;
    SymbolCache& cache_;
    std::shared_mutex mutex_;
    Values<6> F_;
    Values<3> R_;
    Values<1> kappa_, twist_, dimension_;
    std::unordered_map<std::array<Code, 4>, OwnedMatrix, SymbolHash> matrices_;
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
  canonical_string_ = build_canonical_string(factors_);
}

SymmetryImpl::~SymmetryImpl() = default;
} // namespace uni20::detail

namespace uni20::symmetry
{
auto Symmetry::fuse(QNum const& a, QNum const& b) const -> FusionChannelList
{
  if (a.symmetry() != *this || b.symmetry() != *this) throw std::invalid_argument("fusion needs identical symmetries");
  auto const* impl = this->impl();
  auto const lhs = impl->unpack(a.raw_code());
  auto const rhs = impl->unpack(b.raw_code());
  using PackedChannel = FusionChannelList::PackedChannel;
  std::vector<PackedChannel> outputs;
  std::vector<std::vector<detail::SymmetryFactorBase::Channel>> choices;
  choices.reserve(lhs.size());
  std::size_t vertex_count = 1;
  for (std::size_t i = 0; i < lhs.size(); ++i)
  {
    auto const& local = choices.emplace_back(impl->factors()[i].factor->fuse_codes(lhs[i], rhs[i]));
    if (local.empty()) return FusionChannelList{*this, {}};
    if (local.size() > outputs.max_size() / vertex_count) throw std::length_error("too many fusion vertices");
    vertex_count *= local.size();
  }

  outputs.reserve(vertex_count);
  std::vector<std::uint64_t> codes(choices.size());
  auto const same_sector = [](auto const& x, auto const& y) { return x.sector == y.sector; };
  auto append = [&](auto const& self, std::size_t i, std::size_t index) -> void {
    if (i == choices.size())
    {
      QNum const sector(*this, impl->pack(codes));
      outputs.push_back({sector.raw_code(), index});
      return;
    }
    for (auto vertices : choices[i] | std::views::chunk_by(same_sector))
    {
      codes[i] = vertices.front().sector;
      // Append one mixed-radix digit. The last factor varies fastest.
      for (auto const& vertex : vertices)
        self(self, i + 1, index * vertices.size() + vertex.index);
    }
  };
  append(append, 0, 0);
  std::ranges::sort(outputs, {}, [](auto const& ch) { return std::pair{ch.sector, ch.index}; });
  return FusionChannelList{*this, std::move(outputs)};
}

auto multiplicity(QNum const& a, QNum const& b, QNum const& c) -> std::size_t
{
  auto const sym = a.symmetry();
  if (b.symmetry() != sym || c.symmetry() != sym) throw std::invalid_argument("fusion needs identical symmetries");
  auto const* impl = sym.impl();
  auto const lhs = impl->unpack(a.raw_code());
  auto const rhs = impl->unpack(b.raw_code());
  auto const out = impl->unpack(c.raw_code());
  std::size_t result = 1;
  for (std::size_t i = 0; i < out.size(); ++i)
  {
    auto const count = impl->factors()[i].factor->multiplicity_code(lhs[i], rhs[i], out[i]);
    if (count == 0) return 0;
    if (count > std::numeric_limits<std::size_t>::max() / result)
      throw std::overflow_error("fusion multiplicity exceeds size_t");
    result *= count;
  }
  return result;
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
