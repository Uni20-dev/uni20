#include <gtest/gtest.h>
#include <uni20/common/debug_checks.hpp>

// Keep trace.hpp out of this translation unit. Low-level headers must be
// able to report a failed condition without including the formatters.
namespace
{
constexpr int checked_index(int index) noexcept
{
  DEBUG_PRECONDITION(index >= 0);
  DEBUG_CHECK(index < 4);
  return index;
}

static_assert(checked_index(3) == 3);

#ifndef NDEBUG
TEST(DebugChecksDeathTest, ConditionOnlyChecksLinkWithoutTraceHeader)
{
  EXPECT_DEATH((void)checked_index(-1), "index >= 0 is false");
  EXPECT_DEATH((void)checked_index(4), "index < 4 is false");
}
#else
TEST(DebugChecksTest, ReleaseDiscardsOperandsAndDiagnosticArguments)
{
  int calls = 0;
  DEBUG_CHECK(++calls == 0, ++calls);
  DEBUG_PRECONDITION(++calls == 0, ++calls);
  DEBUG_CHECK_EQUAL(++calls, 0, ++calls);
  DEBUG_PRECONDITION_EQUAL(++calls, 0, ++calls);
  EXPECT_EQ(calls, 0);
}
#endif
} // namespace
