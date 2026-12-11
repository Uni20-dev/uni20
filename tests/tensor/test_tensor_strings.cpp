// A dense tensor is a container: its elements need not be numbers. These tests pin down that a
// tensor of std::string can be built and that the operations that do not need arithmetic work.

#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/copy_into.hpp>
#include <uni20/tensor/permute.hpp>
#include <uni20/tensor/reshape.hpp>
#include <uni20/tensor/tensor.hpp>
#include <uni20/tensor/transform.hpp>

#include <gtest/gtest.h>

#include <string>
#include <utility>

namespace
{
using Strings = uni20::Tensor<std::string, 2>;

Strings make_words()
{
  Strings words(2, 3);
  words[0, 0] = "a";
  words[0, 1] = "b";
  words[0, 2] = "c";
  words[1, 0] = "d";
  words[1, 1] = "e";
  words[1, 2] = "f";
  return words;
}

TEST(TensorStrings, ConstructionAndElementAccess)
{
  Strings empty(2, 3);
  for (auto const& word : empty.storage())
    EXPECT_TRUE(word.empty());

  Strings uninitialized(uni20::uninitialized, 2, 3);
  uninitialized[1, 2] = "set";
  EXPECT_EQ((uninitialized[1, 2]), "set");

  auto words = make_words();
  EXPECT_EQ(words.extent(0), 2);
  EXPECT_EQ(words.extent(1), 3);
  EXPECT_EQ((words[1, 2]), "f");
  words[1, 2] += "g";
  EXPECT_EQ((words[1, 2]), "fg");
  for (auto& word : words.storage())
    word += "!";
  EXPECT_EQ((words[0, 0]), "a!");
}

TEST(TensorStrings, CopyMoveAndReshape)
{
  // Strings longer than the small-string buffer own heap storage, so copies and moves of the
  // elements are exercised for real.
  std::string const long_word(100, 'x');
  auto words = make_words();
  words[1, 1] = long_word;
  Strings copy = words;
  copy[0, 0] = "changed";
  EXPECT_EQ((words[0, 0]), "a");
  EXPECT_EQ((copy[1, 1]), long_word);

  Strings moved = std::move(copy);
  EXPECT_EQ((moved[0, 0]), "changed");
  EXPECT_EQ((moved[1, 1]), long_word);
  Strings assigned;
  assigned = words;
  EXPECT_EQ((assigned[1, 1]), long_word);

  assigned.reset_shape(Strings::extents_type(3, 1));
  EXPECT_EQ(assigned.extent(0), 3);
  EXPECT_EQ(assigned.extent(1), 1);
  EXPECT_EQ((words[1, 1]), long_word);
  EXPECT_EQ((uni20::make_tensor<uni20::RowMajor>(uni20::permute<1, 0>(words))[1, 1]), long_word);
}

TEST(TensorStrings, ViewsAndMaterialization)
{
  auto words = make_words();
  auto flat = uni20::reshape_view(words, 6);
  EXPECT_EQ(flat[1], "d"); // column-major: (1, 0)
  flat[5] = "F";
  EXPECT_EQ((words[1, 2]), "F");

  auto transposed = uni20::permute<1, 0>(words);
  EXPECT_EQ((transposed[2, 1]), "F");
  auto materialized = uni20::Tensor(transposed);
  EXPECT_EQ((materialized[2, 0]), "c");
  auto row_major = uni20::make_tensor<uni20::RowMajor>(words);
  EXPECT_EQ((row_major[0, 1]), "b");
}

TEST(TensorStrings, CopyFillAndTransform)
{
  auto words = make_words();
  Strings target(2, 3);
  uni20::copy(target, words);
  EXPECT_EQ((target[1, 0]), "d");

  Strings transposed(3, 2);
  uni20::copy(transposed, uni20::permute<1, 0>(words));
  EXPECT_EQ((transposed[2, 1]), "f");

  uni20::fill(target, std::string("x"));
  for (auto const& word : target.storage())
    EXPECT_EQ(word, "x");

  uni20::assign_transform(target, [](std::string const& word) { return word + word; }, words);
  EXPECT_EQ((target[0, 1]), "bb");
  uni20::transform_inplace(
      target, [](std::string const& old, std::string const& suffix) { return old + suffix; }, words);
  EXPECT_EQ((target[0, 1]), "bbb");
}

} // namespace
