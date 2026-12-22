// test trace macros without NDEBUG
#ifdef NDEBUG
#undef NDEBUG
#endif
#ifdef TRACE_DISABLE
#undef TRACE_DISABLE
#define TRACE_DISABLE 0
#endif

#include <gtest/gtest.h>

#include <uni20/common/trace.hpp>

#if ENABLE_TRACE_TESTMODULE == 0
COMPILER_NOTE("ENABLE_TRACE_TESTMODULE is 0 - trace tests will likely fail.")
#endif

// Disable ANSI colors so death‑tests see plain text
namespace
{
struct DisableColor
{
    DisableColor() { tracer::get_formatting_options().set_color_output(tracer::FormattingOptions::ColorOptions::no); }
} _disableColor;

#if UNI20_HAS_STACKTRACE
char const* kStacktraceDiagnosticRegex = "Stacktrace:";
#else
char const* kStacktraceDiagnosticRegex = "WARNING: std::stacktrace is unavailable";
#endif
} // namespace

TEST(DebugCheckMacro, SupportsConstantEvaluationAndHostValues)
{
  constexpr auto checked = [](int n) constexpr noexcept {
    DEBUG_CHECK(n > 0, n);
    DEBUG_CHECK_EQUAL(n, 1, n);
    DEBUG_PRECONDITION(n > 0, n);
    DEBUG_PRECONDITION_EQUAL(n, 1, n);
    return n;
  };
  static_assert(checked(1) == 1);
  EXPECT_DEATH((void)checked(0), "n = 0");
}

// DEBUG_CHECK / DEBUG_CHECK_EQUAL
TEST(DebugCheckMacroDeathTest, FailingDebugCheckAborts)
{
  GTEST_FLAG_SET(death_test_style, "fast");
  EXPECT_DEATH({ DEBUG_CHECK(false); }, "false is false!");
}

TEST(DebugCheckMacroDeathTest, FailingDebugCheckIncludesStacktraceDiagnostic)
{
  GTEST_FLAG_SET(death_test_style, "fast");
  EXPECT_DEATH({ DEBUG_CHECK(false); }, kStacktraceDiagnosticRegex);
}

TEST(DebugCheckMacro, PassingDebugCheckDoesNotAbort) { DEBUG_CHECK(true); }

TEST(DebugCheckEqualMacroDeathTest, FailingDebugCheckEqualAborts)
{
  GTEST_FLAG_SET(death_test_style, "fast");
  EXPECT_DEATH({ DEBUG_CHECK_EQUAL(1, 2); }, "1 is not equal to 2!");
}

TEST(DebugCheckEqualMacro, PassingDebugCheckEqualDoesNotAbort) { DEBUG_CHECK_EQUAL(42, 42); }

// DEBUG_PRECONDITION / DEBUG_PRECONDITION_EQUAL
TEST(DebugPreconditionMacroDeathTest, FailingDebugPreconditionAborts)
{
  GTEST_FLAG_SET(death_test_style, "fast");
  EXPECT_DEATH({ DEBUG_PRECONDITION(false); }, "false is false!");
}

TEST(DebugPreconditionMacroDeathTest, FailingDebugPreconditionIncludesStacktraceDiagnostic)
{
  GTEST_FLAG_SET(death_test_style, "fast");
  EXPECT_DEATH({ DEBUG_PRECONDITION(false); }, kStacktraceDiagnosticRegex);
}

TEST(DebugPreconditionMacro, PassingDebugPreconditionDoesNotAbort) { DEBUG_PRECONDITION(true); }

TEST(DebugPreconditionEqualMacroDeathTest, FailingDebugPreconditionEqualAborts)
{
  GTEST_FLAG_SET(death_test_style, "fast");
  EXPECT_DEATH({ DEBUG_PRECONDITION_EQUAL(3, 4); }, "3 is not equal to 4!");
}

TEST(DebugPreconditionEqualMacro, PassingDebugPreconditionEqualDoesNotAbort) { DEBUG_PRECONDITION_EQUAL(5, 5); }

// TRACE_MODULE / DEBUG_TRACE_MODULE / DEBUG_TRACE_MODULE_IF
TEST(TraceModuleMacro, TRACE_MODULE_AlwaysAvailable)
{
  std::ostringstream oss;
  tracer::get_formatting_options("TESTMODULE").set_sink([&oss](std::string msg) { oss << msg; });
  auto n = 123;
  TRACE_MODULE(TESTMODULE, "foo", n);
  EXPECT_NE(oss.str().find("foo, n = 123"), std::string::npos) << "Trace output was:\n" << oss.str();
  tracer::get_formatting_options("TESTMODULE").set_output_stream(stderr);
}

TEST(DebugTraceModuleMacro, DEBUG_TRACE_MODULE_EmitsWhenEnabled)
{
  std::ostringstream oss;
  tracer::get_formatting_options("TESTMODULE").set_sink([&oss](std::string msg) { oss << msg; });
  auto n = 456;
  DEBUG_TRACE_MODULE(TESTMODULE, "bar", n);
  EXPECT_NE(oss.str().find("bar, n = 456"), std::string::npos) << "Trace output was:\n" << oss.str();
  tracer::get_formatting_options("TESTMODULE").set_output_stream(stderr);
}

TEST(DebugTraceModuleIfMacro, DEBUG_TRACE_MODULE_IF_EmitsWhenTrue)
{
  std::ostringstream oss;
  tracer::get_formatting_options("TESTMODULE").set_sink([&oss](std::string msg) { oss << msg; });
  bool x = true;
  auto n = 123;
  DEBUG_TRACE_MODULE_IF(TESTMODULE, x, "baz", n);
  EXPECT_NE(oss.str().find("baz, n = 123"), std::string::npos) << "Trace output was:\n" << oss.str();
  tracer::get_formatting_options("TESTMODULE").set_output_stream(stderr);
}

TEST(DebugTraceStackMacro, DebugTraceStackIncludesStacktraceDiagnostic)
{
  std::ostringstream oss;
  tracer::get_formatting_options().set_sink([&oss](std::string msg) { oss << msg; });
  auto n = 789;
  DEBUG_TRACE_STACK("debug-trace-stack", n);
  auto const output = oss.str();
  EXPECT_NE(output.find("DEBUG_TRACE_STACK at"), std::string::npos) << "Trace output was:\n" << output;
  EXPECT_NE(output.find("debug-trace-stack, n = 789"), std::string::npos) << "Trace output was:\n" << output;
#if UNI20_HAS_STACKTRACE
  EXPECT_NE(output.find("Stacktrace:"), std::string::npos) << "Trace output was:\n" << output;
#else
  EXPECT_NE(output.find("WARNING: std::stacktrace is unavailable"), std::string::npos) << "Trace output was:\n"
                                                                                       << output;
#endif
  tracer::get_formatting_options().set_output_stream(stderr);
}

TEST(DebugCheckFloatingEqMacro, PassesWithinTolerance)
{
  float a = 1.0f;
  float b = std::nextafter(a, 2.0f); // 1 ULP away
  DEBUG_CHECK_FLOATING_EQ(a, b, 1);  // should not abort
  SUCCEED();
}

TEST(DebugCheckFloatingEqMacroDeathTest, FailsOutsideTolerance)
{
  GTEST_FLAG_SET(death_test_style, "fast");
  float a = 1.0f;
  float b = std::bit_cast<float>(std::bit_cast<std::uint32_t>(a) + 10);
  EXPECT_DEATH({ DEBUG_CHECK_FLOATING_EQ(a, b, 1); }, "DEBUG_CHECK_FLOATING_EQ");
}

TEST(DebugCheckFloatingEqMacroDeathTest, DefaultToleranceIsFour)
{
  GTEST_FLAG_SET(death_test_style, "fast");
  float a = 1.0f;
  float b = std::bit_cast<float>(std::bit_cast<std::uint32_t>(a) + 4);
  DEBUG_CHECK_FLOATING_EQ(a, b);                                                  // 4 ULPs away, should pass
  EXPECT_DEATH({ DEBUG_CHECK_FLOATING_EQ(a, b, 3); }, "DEBUG_CHECK_FLOATING_EQ"); // but not within 3
}

TEST(DebugCheckFloatingEqMacroDeathTest, FailureMessageIncludesBothExpressionsAndUlps)
{
  GTEST_FLAG_SET(death_test_style, "fast");
  static float lhs = 1.0f;
  static float rhs = std::bit_cast<float>(std::bit_cast<std::uint32_t>(lhs) + 10);
  EXPECT_DEATH({ DEBUG_CHECK_FLOATING_EQ(lhs, rhs, 1); }, "lhs is not approx-equal to rhs \\(to 1 ULP\\)!");
}

TEST(DebugPreconditionFloatingEqMacro, PassesWithinTolerance)
{
  float a = 1.0f;
  float b = std::nextafter(a, 2.0f);       // 1 ULP away
  DEBUG_PRECONDITION_FLOATING_EQ(a, b, 1); // should not abort
  SUCCEED();
}

TEST(DebugPreconditionFloatingEqMacroDeathTest, FailsOutsideTolerance)
{
  GTEST_FLAG_SET(death_test_style, "fast");
  float a = 1.0f;
  float b = std::bit_cast<float>(std::bit_cast<std::uint32_t>(a) + 10);
  EXPECT_DEATH({ DEBUG_PRECONDITION_FLOATING_EQ(a, b, 1); }, "DEBUG_PRECONDITION_FLOATING_EQ");
}

TEST(DebugPreconditionFloatingEqMacroDeathTest, DefaultToleranceIsFour)
{
  GTEST_FLAG_SET(death_test_style, "fast");
  float a = 1.0f;
  float b = std::bit_cast<float>(std::bit_cast<std::uint32_t>(a) + 4);
  DEBUG_PRECONDITION_FLOATING_EQ(a, b); // 4 ULPs away, should pass
  EXPECT_DEATH({ DEBUG_PRECONDITION_FLOATING_EQ(a, b, 3); }, "DEBUG_PRECONDITION_FLOATING_EQ"); // not within 3
}
