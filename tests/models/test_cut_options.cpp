#include "../../examples/models/cut_options.hpp"
#include "../../examples/models/xy_model.hpp"
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
namespace hotrg = uni20::examples::abelian_hotrg;
namespace charge_labels = uni20::examples::charge_labels;
namespace xy_model = uni20::examples::xy_model;
namespace linalg = uni20::linalg;
using namespace uni20::examples::cut_options;

// A file holding `text`, removed at the end of the full expression that made it.
class in_file {
  public:
    explicit in_file(std::string const& text)
        : path_(
              (std::filesystem::temp_directory_path() / ("uni20_cut_options_" + std::to_string(std::random_device{}())))
                  .string())
    {
      std::ofstream(path_) << text;
    }
    in_file(in_file const&) = delete;
    in_file& operator=(in_file const&) = delete;
    ~in_file()
    {
      std::error_code ignored;
      std::filesystem::remove(path_, ignored);
    }
    operator std::string const&() const { return path_; }

  private:
    std::string path_;
};

std::string message(std::string const& text, count_labels labels)
{
  try
  {
    (void)read_counts(in_file(text), labels);
  }
  catch (std::invalid_argument const& error)
  {
    return error.what();
  }
  return "no error";
}

constexpr auto integers = count_labels::integers();
constexpr auto thirds = count_labels::residues(3);

TEST(CutOptions, ReadsMoves)
{
  EXPECT_EQ(read_counts(in_file("-1:1 0:2 +1:1\n\n0:1\n"), integers),
            (std::vector<sector_counts>{{{-1, 1}, {0, 2}, {1, 1}}, {{0, 1}}}));
  EXPECT_EQ(read_counts(in_file("0:2 +1:1\n"), thirds), (std::vector<sector_counts>{{{0, 2}, {1, 1}}}));
  EXPECT_TRUE(read_counts("", integers).empty());
}

TEST(CutOptions, ARepeatedIntegerChargeKeepsTheLastCount)
{
  EXPECT_EQ(read_counts(in_file("0:1 0:2\n"), integers), (std::vector<sector_counts>{{{0, 2}}}));
}

TEST(CutOptions, RefusesLabelsThatAreNoResidue)
{
  EXPECT_EQ(message("0:1\n3:1\n", thirds), "counts file line 2: charge 3 is outside 0 .. 2");
  EXPECT_EQ(message("-1:2\n", thirds), "counts file line 1: charge -1 is outside 0 .. 2");
  EXPECT_EQ(message("0:1\n0:1 1:1 1:2\n", thirds), "counts file line 2: charge 1 appears twice");
}

TEST(CutOptions, ErrorsCountBlankLines)
{
  EXPECT_EQ(message("0:1\n\n3:1\n", thirds), "counts file line 3: charge 3 is outside 0 .. 2");
}

TEST(CutOptions, RefusesWhatIsNoCount)
{
  EXPECT_EQ(message("# abelian_trg\n0:1\n", integers), "counts file: expected q:count, got #");
  EXPECT_EQ(message("# abelian_trg\n0:1\n", thirds), "counts file line 1: expected k:count, got #");
  EXPECT_EQ(message("0:-1\n", integers), "bad value for a count: -1");
  EXPECT_EQ(message("x:y\n", integers), "bad value for a count: y");
  EXPECT_EQ(message("x:y\n", thirds), "bad value for a charge: x");
}

TEST(CutOptions, WritesASignForIntegerChargesOnly)
{
  EXPECT_EQ(counts_text({{-1, 1}, {0, 2}, {1, 1}}, integers), "-1:1 0:2 +1:1");
  EXPECT_EQ(counts_text({{0, 2}, {1, 1}}, thirds), "0:2 1:1");
}

TEST(CutOptions, ScheduleOfTheOptions)
{
  auto const group = charge_labels::charge_group::of(xy_model::block_vertex(1.0, 2).tensor.symmetry());
  auto const global =
      make_schedule({.rule = "global", .clusters = "drop", .bond = 9, .gap_window = 0.5, .max_distance = 1}, group,
                    {{{-1, 1}, {0, 2}}});
  EXPECT_EQ(global.rule.kind, hotrg::cut_kind::global);
  EXPECT_EQ(global.rule.clusters, linalg::ClusterMode::Drop);
  EXPECT_EQ(global.rule.total, 9u);
  EXPECT_EQ(global.rule.gap_window, 0.5);
  EXPECT_TRUE(global.rule.allowed(group.qnum(-1)));
  EXPECT_FALSE(global.rule.allowed(group.qnum(2)));
  ASSERT_EQ(global.moves.size(), 1u);
  EXPECT_EQ(global.moves[0].at(group.qnum(-1)), 1u);
  EXPECT_EQ(global.rule.method, hotrg::gram_cut::svd);
  auto const pairs = make_schedule({.bond = 4}, group, {});
  EXPECT_EQ(pairs.rule.kind, hotrg::cut_kind::conjugate_pairs);
  EXPECT_FALSE(pairs.rule.allowed);
  EXPECT_EQ(make_schedule({.bond = 4, .gram_cut = "eigh"}, group, {}).rule.method, hotrg::gram_cut::eigh);
  EXPECT_EQ(make_schedule({.bond = 4, .gram_cut = "selected-eigh"}, group, {}).rule.method,
            hotrg::gram_cut::selected_eigh);
  EXPECT_EQ(cluster_mode("split"), linalg::ClusterMode::Split);
}
} // namespace
