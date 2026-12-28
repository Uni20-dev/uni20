#include <uni20/symmetry/symmetryimpl.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace uni20::detail
{
namespace
{
using Code = std::uint64_t;

// One scratch buffer per operand. The left operand also holds the result.
struct FactorCodes
{
    std::array<Code, 8> local;
    std::vector<Code> extra;

    auto unpack(SymmetryImpl const& sym, Code code) -> std::span<Code>
    {
      auto const n = sym.factor_count();
      if (n > local.size()) extra.resize(n);
      auto codes = extra.empty() ? std::span{local}.first(n) : std::span{extra};
      sym.packing().unpack_validated(code, codes);
      return codes;
    }
};
} // namespace

auto SymmetryImpl::add_codes(Code lhs, Code rhs) const -> Code
{
  if (factors_.empty()) return 0;
  if (factors_.size() == 1) return this->pack(std::array{factors_.front().factor->add_codes(lhs, rhs)});

  auto compute = [&] {
    FactorCodes left, right;
    auto const a = left.unpack(*this, lhs);
    auto const b = right.unpack(*this, rhs);
    for (std::size_t i = 0; i < a.size(); ++i)
      a[i] = factors_[i].factor->add_codes(a[i], b[i]);
    return this->pack(a);
  };
  return charges_ ? charges_->sums.get_or_compute({lhs, rhs}, compute) : compute();
}

auto SymmetryImpl::dual_code(Code code) const -> Code
{
  if (factors_.empty()) return 0;
  if (factors_.size() == 1) return this->pack(std::array{factors_.front().factor->dual_code(code)});

  auto compute = [&] {
    FactorCodes operand;
    auto const a = operand.unpack(*this, code);
    for (std::size_t i = 0; i < a.size(); ++i)
      a[i] = factors_[i].factor->dual_code(a[i]);
    return this->pack(a);
  };
  // Duals also exist for products with non-unique fusion.
  return charges_ ? charges_->duals.get_or_compute({code}, compute) : compute();
}
} // namespace uni20::detail
