#include <uni20/mdspan/extents.hpp>

#include <gtest/gtest.h>

// Keep this translation unit independent of trace.hpp and its mdspan formatters.
namespace
{
using Shape = uni20::extents<int, 2, uni20::dynamic_extent>;
static_assert(Shape(2, 3).extent(1) == 3);

#if !UNI20_USE_STD_EXTENTS && !defined(NDEBUG)
TEST(NativeExtentsDeathTest, ReportsAxisAndStaticExtentPreconditions)
{
  Shape const shape(3);
  EXPECT_DEATH((void)shape.extent(2), "DEBUG_PRECONDITION.*axis < rank");
  EXPECT_DEATH((void)Shape::static_extent(2), "DEBUG_PRECONDITION.*axis < rank");
  EXPECT_DEATH((void)Shape(4, 3), "DEBUG_PRECONDITION.*declared ==");
}
#endif
} // namespace
