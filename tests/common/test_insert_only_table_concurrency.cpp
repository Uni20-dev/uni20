#include <uni20/common/insert_only_table.hpp>

#include <array>
#include <barrier>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace
{
using Word = std::uint64_t;

struct Hash
{
    auto operator()(Word key) const noexcept -> Word { return key * 0x9e3779b97f4a7c15ULL; }
};

auto same_key() -> bool
{
  uni20::InsertOnlyTable<Word, Word, Hash> table;
  std::barrier both_computing(2);
  std::array<Word, 2> results{};
  auto insert = [&](int id) {
    results[id] = table.get_or_compute(5, [&] {
      // Neither caller can publish before the other has missed.
      both_computing.arrive_and_wait();
      return Word{41} + id;
    });
  };
  {
    std::jthread first(insert, 0);
    std::jthread second(insert, 1);
  }
  auto const* stored = table.find(5);
  return stored && (*stored == 41 || *stored == 42) && results[0] == *stored && results[1] == *stored;
}

// Keep the record larger than the inline limit to test stable node addresses during growth.
struct alignas(64) Record
{
    Word key, square, complement;
    bool operator==(Record const&) const = default;
};

auto record(Word i) -> Record { return {i, i * i, ~i}; }

auto concurrent_growth() -> bool
{
  uni20::InsertOnlyTable<Word, Record, Hash> table;
  auto const& first = table.get_or_compute(0, [] { return record(0); });

  constexpr int writers = 4, readers = 4;
  constexpr Word limit = 16384;
  std::barrier phase(writers + readers);
  std::array<bool, writers + readers> failed{};
  {
    std::vector<std::jthread> workers;
    for (int id = 0; id < writers + readers; ++id)
      workers.emplace_back([&, id] {
        // Each round doubles the population. Readers must find every earlier
        // key, and any newly visible entry must already be complete.
        for (Word begin = 1; begin < limit; begin *= 2)
        {
          phase.arrive_and_wait();
          if (id < writers)
          {
            for (Word i = begin + id; i < 2 * begin; i += writers)
              if (table.get_or_compute(i, [i] { return record(i); }) != record(i)) failed[id] = true;
          }
          else
          {
            for (Word i = 0; i < 2 * begin; ++i)
            {
              Word const key = (i * 7919 + id) % (2 * begin);
              auto const* hit = table.find(key);
              if (hit ? *hit != record(key) : key < begin) failed[id] = true;
            }
          }
        }
      });
  }
  for (bool failure : failed)
    if (failure) return false;
  if (&first != table.find(0) || first != record(0)) return false;
  for (Word i = 0; i < limit; ++i)
  {
    auto const* hit = table.find(i);
    if (!hit || *hit != record(i)) return false;
  }
  return true;
}
} // namespace

int main()
{
  if (!same_key())
  {
    std::fputs("Concurrent inserts disagreed on the winning value\n", stderr);
    return 1;
  }
  if (!concurrent_growth())
  {
    std::fputs("A lookup during growth missed an earlier key or returned a wrong value\n", stderr);
    return 1;
  }
}
