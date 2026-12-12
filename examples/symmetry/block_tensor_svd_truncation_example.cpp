#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/u1.hpp>
#include <uni20/tensor/transform.hpp>

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string_view>

using namespace uni20;
using namespace uni20::symmetry;

namespace
{

auto sector_coordinate(BlockSpace const& space, QNum const& charge) -> std::size_t
{
  for (std::size_t sector = 0; sector < space.size(); ++sector)
  {
    if (space[sector].q == charge) return sector;
  }
  throw std::invalid_argument("charge is not present in the block space");
}

void require_close(double actual, double expected)
{
  if (std::abs(actual - expected) > 1.0e-12)
  {
    throw std::runtime_error("block-SVD truncation example produced the wrong value");
  }
}

} // namespace

int main()
{
  Symmetry const symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  auto const q1 = make_qnum(symmetry, {{"N", 1}});
  BlockSpace const input(symmetry, {{q0, 2}, {q1, 1}}, "input");
  BlockSpace const output(symmetry, {{q0, 2}, {q1, 2}}, "output");

  using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  using Key = Matrix::key_type;
  Key const q0_key{{0, 0}};
  Key const q1_key{{1, 1}};
  Matrix matrix(symmetry, Codomain{output}, Domain{input}, {q0_key, q1_key});
  uni20::fill(matrix.block(q0_key), 0.0);
  uni20::fill(matrix.block(q1_key), 0.0);
  matrix.block(q0_key)[0, 0] = 4.0;
  matrix.block(q0_key)[1, 1] = 1.0;
  matrix.block(q1_key)[0, 0] = 3.0;

  auto decomposition = block_svd(matrix);
  auto kept =
      select_svd_states(decomposition.spectrum(), linalg::SvdTruncationPolicy<double>{.maximum_retained_extent = 2});
  auto discarded = complement_svd_selection(decomposition.spectrum(), kept);
  auto kept_factors = materialize_svd(decomposition, kept, {.bond_label = "kept"});
  auto discarded_factors = materialize_svd(decomposition, discarded, {.bond_label = "discarded"});

  if (kept.truncation().retained_rank != 2 || discarded.truncation().retained_rank != 1)
  {
    throw std::runtime_error("block-SVD selection produced the wrong ranks");
  }
  require_close(kept.truncation().discarded_weight, 1.0 / 26.0);
  auto const& discarded_bond = discarded_factors.singular_values.domain().template space<0>();
  auto const discarded_q0 = sector_coordinate(discarded_bond, q0);
  using SingularValueKey = typename decltype(discarded_factors.singular_values)::key_type;
  require_close(discarded_factors.singular_values
                    .diagonal_values(SingularValueKey{{discarded_q0, discarded_q0}})[0],
                1.0);

  auto const& kept_bond = kept_factors.singular_values.domain().template space<0>();

  std::cout << "# sector-global BlockTensor SVD\n# ";
  for (auto const& factor : symmetry.factors())
    std::cout << factor.name << '\t';
  std::cout << "local_index\tsingular_value\n";
  for (auto const& state : decomposition.spectrum())
  {
    for_each_formatted_factor(state.id.sector,
                              [](std::string_view, std::string_view label) { std::cout << label << '\t'; });
    std::cout << state.id.index << '\t' << state.singular_value << '\n';
  }
  std::cout << "# kept states: " << kept.truncation().retained_rank << '\n';
  std::cout << "# kept bond sectors: " << kept_bond.size() << '\n';
  std::cout << "# discarded states: " << discarded.truncation().retained_rank << '\n';
  std::cout << "# discarded weight: " << kept.truncation().discarded_weight << '\n';
  std::cout << "# independent bond labels: " << kept_bond.label() << ", " << discarded_bond.label() << '\n';
}
