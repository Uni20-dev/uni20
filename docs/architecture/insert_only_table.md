# Insert-only lookup tables

Use `uni20::InsertOnlyTable<Key, Value, Hash>` for immutable results that
many threads read and the owner can retain for its entire lifetime.
Include `<uni20/common/insert_only_table.hpp>`. The table starts empty and
allocates its first slots on insertion.

```cpp
#include <uni20/common/insert_only_table.hpp>
#include <uni20/common/ordered_code_hash.hpp>

#include <array>
#include <cstdint>

using Key = std::array<std::uint64_t, 2>;
uni20::InsertOnlyTable<Key, double, uni20::OrderedCodeHash> weights;

double compute_weight(Key const& key)
{
  return 1.0 / (1.0 + static_cast<double>(key[0]) + 2.0 * static_cast<double>(key[1]));
}

double weight(Key const& key)
{
  return weights.get_or_compute(key, [&] { return compute_weight(key); });
}
```

## Lookups and lifetime

- `find(key)` returns a `Value const*`, or `nullptr` on a miss.
- `get_or_compute(key, make)` returns a `Value const&`. On a miss it calls
  `make()` outside the writer lock. Concurrent misses can compute multiple
  candidates. The first insertion wins, and all successful callers receive
  the winning value. Use a factory that tolerates repeated calls. An exception
  from the factory propagates without inserting its candidate or caching the
  failure. A later call may retry.
- References and pointers remain valid until the table is destroyed. Finish
  all accesses before destruction. Use key equality to identify entries.
  A later lookup of an inline value may return a different address after growth.
- Keys must be copy-constructible. Keep the key unchanged throughout a call.
  The table directly constructs a candidate from the factory result, including
  a borrowed value or an argument to an explicit constructor. The candidate
  must be movable into storage.
  The hash and equality operations must be safe for concurrent readers and
  agree for equal keys. Keep stored keys and values immutable, including any
  underlying data on which hashing or equality depends.

## Choosing the hash

Supply the hash explicitly. The power-of-two table uses low bits for linear
probing, so mix the low bits even for sequential or strided integer keys.
`uni20::OrderedCodeHash` accepts a span of 64-bit unsigned codes, including
an array of any length. Starting with a nonzero seed, it XORs in each code,
multiplies by `0x9e3779b97f4a7c15`, then XORs the final word with copies
shifted right by 32 and 48 bits. The second shift lets differences confined
to the top 16 bits affect the starting slot in small tables. Order and leading zeros affect the result.
Even a matching tag requires a full key comparison. All key patterns are usable.

## Publication and growth

A hit uses acquire loads of the current table and slot tags. It takes no lock
and writes no shared state. An empty slot has tag zero. A writer checks for
a competing insertion under a mutex, constructs the key and value, then
publishes the hash with its high bit set via a release store. Readers only
access a slot's contents after observing a matching nonzero tag.

The writer doubles the slot array before an insertion would take it above
half full. It copies the occupied entries using their saved tags and publishes
the completed array with a release store. The owner keeps older arrays alive
so readers can finish without registration. A reader with an older array may
miss a concurrent insertion. The writer's second lookup uses the current array.

A trivially copyable value with a copy constructor fits directly in a slot
when its size is at most 32 bytes. This leaves room for both components of a
`complex<float128>` value. Other values live in stable, individually allocated nodes.
Growth copies only their pointers. The retired arrays together contain fewer
slots than the current array. All entries and arrays remain allocated until
destruction, so choose a different container for workloads that require eviction.
