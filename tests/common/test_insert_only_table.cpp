#include <uni20/common/insert_only_table.hpp>
#include <uni20/common/ordered_code_hash.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace
{
using Word = std::uint64_t;
using Pair = std::array<Word, 2>;

TEST(OrderedCodeHash, PreservesOrderAndLeadingIdentities)
{
  constexpr uni20::OrderedCodeHash hash;
  EXPECT_NE(hash(Pair{7, 13}), hash(Pair{13, 7}));
  EXPECT_NE(hash(std::array<Word, 1>{7}), hash(Pair{0, 7}));
  std::vector<Word> identities;
  for (int i = 0; i < 64; ++i)
  {
    auto const shorter = hash(identities);
    identities.push_back(0);
    EXPECT_NE(hash(identities), shorter);
  }
}

TEST(InsertOnlyTable, FactoryRunsOnlyOnMissAndCanRetryAfterFailure)
{
  uni20::InsertOnlyTable<Pair, Word, uni20::OrderedCodeHash> table;
  Pair const key{~Word{0}, 0};
  EXPECT_EQ(table.find(key), nullptr);
  auto fail = []() -> Word { throw std::overflow_error("no representable result"); };
  EXPECT_THROW(table.get_or_compute(key, fail), std::overflow_error);
  EXPECT_EQ(table.find(key), nullptr);
  EXPECT_THROW(table.get_or_compute(key, fail), std::overflow_error);
  EXPECT_EQ(table.get_or_compute(key, [] { return Word{0}; }), 0u);
  EXPECT_EQ(table.get_or_compute(key, fail), 0u);
  ASSERT_NE(table.find(key), nullptr);
  EXPECT_EQ(*table.find(key), 0u);
  EXPECT_EQ(table.find(Pair{0, ~Word{0}}), nullptr);
}

struct CollidingHash
{
    auto operator()(Word) const -> Word { return ~Word{0}; }
};

TEST(InsertOnlyTable, CollisionsWrapAndBorrowedWordsSurviveGrowth)
{
  uni20::InsertOnlyTable<Word, Word, CollidingHash> table;
  auto const& first = table.get_or_compute(0, [] { return Word{37}; });
  for (Word i = 1; i < 256; ++i)
    EXPECT_EQ(table.get_or_compute(i, [i] { return i + 37; }), i + 37);
  EXPECT_EQ(first, 37u);
  for (Word i = 0; i < 256; ++i)
  {
    ASSERT_NE(table.find(i), nullptr);
    EXPECT_EQ(*table.find(i), i + 37);
  }
  EXPECT_EQ(table.find(256), nullptr);
}

struct Key
{
    int id;
    bool const& fail_copy;

    Key(int id, bool const& fail_copy) : id(id), fail_copy(fail_copy) {}
    Key(Key const& other) : id(other.id), fail_copy(other.fail_copy)
    {
      if (fail_copy && id == 3) throw std::runtime_error("copy failed");
    }
    auto operator==(Key const& other) const -> bool { return id == other.id; }
};

TEST(InsertOnlyTable, FailedGrowthLeavesThePublishedTableIntact)
{
  // Zero and the high bit alone give the same nonzero tag.
  auto hash = [](Key const& key) { return Word(key.id % 2) << 63; };
  bool fail_copy = false;
  uni20::InsertOnlyTable<Key, int, decltype(hash)> table;
  auto put = [&](int i) { return table.get_or_compute(Key{i, fail_copy}, [i] { return i; }); };
  for (int i = 0; i < 8; ++i)
    EXPECT_EQ(put(i), i);

  fail_copy = true;
  EXPECT_THROW(put(8), std::runtime_error);
  EXPECT_EQ(table.find(Key{8, fail_copy}), nullptr);
  for (int i = 0; i < 8; ++i)
  {
    auto const* hit = table.find(Key{i, fail_copy});
    ASSERT_NE(hit, nullptr);
    EXPECT_EQ(*hit, i);
  }
  fail_copy = false;
  EXPECT_EQ(put(8), 8);
}

TEST(InsertOnlyTable, LargeAndMoveOnlyValuesStayAtTheirOriginalAddresses)
{
  uni20::InsertOnlyTable<Pair, std::vector<Word>, uni20::OrderedCodeHash> vectors;
  uni20::InsertOnlyTable<Pair, std::unique_ptr<Word>, uni20::OrderedCodeHash> pointers;
  auto const& values = vectors.get_or_compute({}, [] { return std::vector<Word>{1, 2, 3}; });
  auto const& pointer = pointers.get_or_compute({}, [] { return std::make_unique<Word>(7); });
  for (Word i = 1; i < 512; ++i)
  {
    vectors.get_or_compute({i, i}, [i] { return std::vector<Word>{i}; });
    pointers.get_or_compute({i, i}, [i] { return std::make_unique<Word>(i); });
  }
  EXPECT_EQ(&values, vectors.find({}));
  EXPECT_EQ(&pointer, pointers.find({}));
  EXPECT_EQ(values, (std::vector<Word>{1, 2, 3}));
  EXPECT_EQ(*pointer, 7u);
}
} // namespace
