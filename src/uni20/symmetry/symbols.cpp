#include <uni20/symmetry/qnum.hpp>
#if UNI20_HAS_MPREAL
#include <uni20/core/mpreal.hpp>
#endif

#include <array>
#include <initializer_list>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <typeindex>
#include <unordered_map>

namespace uni20::detail
{
auto SymmetryFactorBase::fuse_codes(Code a, Code b) const -> std::vector<Channel>
{
  return {{this->add_codes(a, b), 1}};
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

auto SymmetryFactorBase::exact_qdim_code(Code a) const -> Symbol
{
  if (this->fusion_style() != symmetry::FusionStyle::unique)
    throw std::logic_error("factor has no exact dimension implementation");
  return Symbol(this->degree_code(a));
}

enum class SymbolKind
{
  F,
  R,
  kappa,
  twist,
  dimension
};

namespace
{
using Codes = std::array<std::uint64_t, 6>;

auto evaluate(SymmetryFactorBase const& factor, SymbolKind kind, Codes const& codes) -> ExactSymbol
{
  auto const [a, b, c, d, e, f] = codes;
  switch (kind)
  {
    case SymbolKind::F:
      return factor.exact_F_code(a, b, c, d, e, f);
    case SymbolKind::R:
      return factor.exact_R_code(a, b, c);
    case SymbolKind::kappa:
      return factor.exact_kappa_code(a);
    case SymbolKind::twist:
      return factor.exact_twist_code(a);
    case SymbolKind::dimension:
      return factor.exact_qdim_code(a);
  }
  throw std::logic_error("unknown symbol");
}
} // namespace

using SymbolKey = std::pair<SymbolKind, Codes>;

// Mix the packed codes in argument order, as in the QNum hash. A warm
// request never unpacks a label or searches the factor tables.
struct SymbolHash
{
    template <std::size_t N>
    auto operator()(std::array<std::uint64_t, N> const& codes, std::size_t seed = 0) const noexcept -> std::size_t
    {
      for (auto code : codes)
        seed ^= code + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
      return seed;
    }
    auto operator()(SymbolKey const& key) const noexcept -> std::size_t
    {
      return (*this)(key.second, static_cast<std::size_t>(key.first));
    }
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

    auto exact(SymmetryImpl const& sym, SymbolKey const& key, std::size_t count) -> ExactSymbol const&
    {
      std::lock_guard lock(mutex_);
      auto it = products_.find(key);
      if (it == products_.end()) it = products_.emplace(key, this->product(sym, key.first, key.second, count)).first;
      return it->second;
    }

    auto product(SymmetryImpl const& sym, SymbolKind kind, Codes const& packed, std::size_t count) -> ExactSymbol
    {
      auto const factors = sym.factors();
      if (factors.size() == 1) return evaluate(*factors.front().factor, kind, packed);
      std::vector<Codes> local(factors.size());
      for (std::size_t k = 0; k < count; ++k)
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
        SymbolKey const key{kind, local[j]};
        auto it = values.find(key);
        if (it == values.end()) it = values.emplace(key, evaluate(*factor, kind, local[j])).first;
        result = result * it->second;
      }
      return result;
    }

    std::mutex mutex_;
    std::map<SymbolKey, ExactSymbol> products_;
    std::map<SymmetryFactorBase const*, std::map<SymbolKey, ExactSymbol>> local_;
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
    using Sectors = std::initializer_list<Q const*>;

  public:
    SymbolStore(symmetry::Symmetry sym, Precision p) : sym_(sym), p_(p) {}

    auto lookup(SymbolKind kind, Sectors sectors) -> T const&
    {
      SymbolKey const key{kind, this->checked_codes(sectors)};
      {
        std::shared_lock lock(mutex_);
        if (auto it = values_.find(key); it != values_.end()) return it->second;
      }
      std::unique_lock lock(mutex_);
      return this->converted(key, sectors.size());
    }

    auto matrix(Q const& a, Q const& b, Q const& c, Q const& d) -> Matrix
    {
      auto codes = this->checked_codes({&a, &b, &c, &d});
      std::array const outer{codes[0], codes[1], codes[2], codes[3]};
      {
        std::shared_lock lock(mutex_);
        if (auto it = matrices_.find(outer); it != matrices_.end()) return it->second.view();
      }
      std::unique_lock lock(mutex_);
      if (auto it = matrices_.find(outer); it != matrices_.end()) return it->second.view();

      // Fusion, independent of coefficient values, determines both axes.
      auto admits = [&](Q const& x, Q const& y) {
        return std::ranges::any_of(sym_.fuse(x, y), [&](auto const& channel) { return channel.sector == d; });
      };
      OwnedMatrix result;
      for (auto const& [e, m] : sym_.fuse(a, b))
        if (admits(e, c)) result.left.push_back(e);
      for (auto const& [f, m] : sym_.fuse(b, c))
        if (admits(a, f)) result.right.push_back(f);
      for (auto const& e : result.left)
        for (auto const& f : result.right)
        {
          codes[4] = e.raw_code();
          codes[5] = f.raw_code();
          result.values.push_back(this->converted({SymbolKind::F, codes}, 6));
        }
      return matrices_.emplace(outer, std::move(result)).first->second.view();
    }

  private:
    auto checked_codes(Sectors sectors) const -> Codes
    {
      Codes codes{};
      std::size_t k = 0;
      for (auto sector : sectors)
      {
        if (sector->symmetry() != sym_) throw std::invalid_argument("symbol needs identical symmetries");
        codes[k++] = sector->raw_code();
      }
      return codes;
    }

    // Called with the exclusive store lock held. A matrix miss fills the
    // same scalar store as an individual lookup, without locking twice.
    auto converted(SymbolKey const& key, std::size_t count) -> T const&
    {
      auto it = values_.find(key);
      if (it == values_.end())
      {
        auto const* impl = sym_.impl();
        auto const& exact = impl->symbols().exact(*impl, key, count);
        it = values_.emplace(key, exact.at<T>(p_)).first;
      }
      return it->second;
    }

    symmetry::Symmetry sym_;
    Precision p_;
    std::shared_mutex mutex_;
    std::unordered_map<SymbolKey, T, SymbolHash> values_;
    std::unordered_map<std::array<std::uint64_t, 4>, OwnedMatrix, SymbolHash> matrices_;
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
auto Symmetry::fuse(QNum const& a, QNum const& b) const -> std::vector<FusionChannel<QNum>>
{
  if (a.symmetry() != *this || b.symmetry() != *this) throw std::invalid_argument("fusion needs identical symmetries");
  auto const* impl = this->impl();
  auto const lhs = impl->unpack(a.raw_code());
  auto const rhs = impl->unpack(b.raw_code());
  std::vector<std::vector<detail::SymmetryFactorBase::Channel>> choices;
  for (std::size_t i = 0; i < lhs.size(); ++i)
    choices.push_back(impl->factors()[i].factor->fuse_codes(lhs[i], rhs[i]));

  std::vector<FusionChannel<QNum>> outputs;
  std::vector<std::uint64_t> codes(choices.size());
  auto append = [&](auto const& self, std::size_t i, std::size_t multiplicity) -> void {
    if (i == choices.size())
    {
      outputs.push_back({QNum(*this, impl->pack(codes)), multiplicity});
      return;
    }
    for (auto const& channel : choices[i])
    {
      codes[i] = channel.sector;
      self(self, i + 1, multiplicity * channel.multiplicity);
    }
  };
  append(append, 0, 1);
  std::ranges::sort(outputs, {}, [](auto const& ch) { return ch.sector.raw_code(); });
  return outputs;
}

template <detail::SymbolReal T> auto Symmetry::symbols(Precision p) const -> SymbolTable<T>
{
  return SymbolTable<T>{this->impl()->symbols().store<T>(*this, p)};
}

template <detail::SymbolReal T>
auto SymbolTable<T>::F(QNum const& a, QNum const& b, QNum const& c, QNum const& d, QNum const& e, QNum const& f) const
    -> Result
{
  return store_->lookup(detail::SymbolKind::F, {&a, &b, &c, &d, &e, &f});
}

template <detail::SymbolReal T>
auto SymbolTable<T>::F_matrix(QNum const& a, QNum const& b, QNum const& c, QNum const& d) const -> FMatrix<T>
{
  return store_->matrix(a, b, c, d);
}

template <detail::SymbolReal T> auto SymbolTable<T>::R(QNum const& a, QNum const& b, QNum const& c) const -> Result
{
  return store_->lookup(detail::SymbolKind::R, {&a, &b, &c});
}

template <detail::SymbolReal T> auto SymbolTable<T>::kappa(QNum const& a) const -> Result
{
  return store_->lookup(detail::SymbolKind::kappa, {&a});
}

template <detail::SymbolReal T> auto SymbolTable<T>::twist(QNum const& a) const -> Result
{
  return store_->lookup(detail::SymbolKind::twist, {&a});
}

template <detail::SymbolReal T> auto SymbolTable<T>::dimension(QNum const& a) const -> Result
{
  return store_->lookup(detail::SymbolKind::dimension, {&a});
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
