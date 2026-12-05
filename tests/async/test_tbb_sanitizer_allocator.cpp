#include <oneapi/tbb/tbb_allocator.h>

#include <cstdio>

int main()
{
  using Allocator = oneapi::tbb::tbb_allocator<char>;
  if (Allocator::allocator_type() == Allocator::standard) return 0;
  std::fputs("Expected the fetched oneTBB sanitizer build to use the standard allocator\n", stderr);
  return 1;
}
