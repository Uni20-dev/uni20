#pragma once

/**
 * \file debug_checks.hpp
 * \brief Debug assertions for host and CUDA code, including low-level mdspan headers.
 * \details On the host, include trace.hpp for checks that print values (the equality forms
 *          and checks with extra arguments). Condition-only checks use uni20_common.
 */

// trace_impl.hpp formats mdspans, so these declarations must not depend on that implementation.
namespace tracer
{
template <typename... Args>
[[noreturn]] void DebugCheckCall(char const* cond, char const* exprList, char const* file, int line,
                                 const Args&... args);

template <typename... Args>
[[noreturn]] void DebugCheckEqualCall(char const* a, char const* b, char const* exprList, char const* file, int line,
                                      const Args&... args);

template <typename... Args>
[[noreturn]] void DebugPreconditionCall(char const* cond, char const* exprList, char const* file, int line,
                                        const Args&... args);

template <typename... Args>
[[noreturn]] void DebugPreconditionEqualCall(char const* a, char const* b, char const* exprList, char const* file,
                                             int line, const Args&... args);

// Keep the two argument-free specializations available to translation units that
// only include this header, even when the library itself is built with NDEBUG.
extern template void DebugCheckCall<>(char const*, char const*, char const*, int);
extern template void DebugPreconditionCall<>(char const*, char const*, char const*, int);
} // namespace tracer

#if defined(NDEBUG)
#define DEBUG_CHECK(...)                                                                                               \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)
#define DEBUG_CHECK_EQUAL(...)                                                                                         \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)
#define DEBUG_PRECONDITION(...)                                                                                        \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)
#define DEBUG_PRECONDITION_EQUAL(...)                                                                                  \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)

#elif defined(__CUDA_ARCH__)

// The CUDA front end also parses host functions in the device pass. CUDA's
// __assert_fail is available in both contexts and reports cudaErrorAssert.
#define UNI20_DEVICE_DEBUG_ASSERT(condition, message)                                                                  \
  do                                                                                                                   \
  {                                                                                                                    \
    if (!(condition)) __assert_fail(message, __FILE__, __LINE__, __PRETTY_FUNCTION__);                                 \
  }                                                                                                                    \
  while (0)

#define DEBUG_CHECK(cond, ...) UNI20_DEVICE_DEBUG_ASSERT((cond), "DEBUG_CHECK(" #cond __VA_OPT__(", " #__VA_ARGS__) ")")
#define DEBUG_CHECK_EQUAL(a, b, ...)                                                                                   \
  UNI20_DEVICE_DEBUG_ASSERT((a) == (b), "DEBUG_CHECK_EQUAL(" #a ", " #b __VA_OPT__(", " #__VA_ARGS__) ")")
#define DEBUG_PRECONDITION(cond, ...)                                                                                  \
  UNI20_DEVICE_DEBUG_ASSERT((cond), "DEBUG_PRECONDITION(" #cond __VA_OPT__(", " #__VA_ARGS__) ")")
#define DEBUG_PRECONDITION_EQUAL(a, b, ...)                                                                            \
  UNI20_DEVICE_DEBUG_ASSERT((a) == (b), "DEBUG_PRECONDITION_EQUAL(" #a ", " #b __VA_OPT__(", " #__VA_ARGS__) ")")

#else

#define DEBUG_CHECK(cond, ...)                                                                                         \
  do                                                                                                                   \
  {                                                                                                                    \
    if (!(cond))                                                                                                       \
    {                                                                                                                  \
      ::tracer::DebugCheckCall(#cond, #__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                     \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define DEBUG_CHECK_EQUAL(a, b, ...)                                                                                   \
  do                                                                                                                   \
  {                                                                                                                    \
    if (!((a) == (b)))                                                                                                 \
    {                                                                                                                  \
      ::tracer::DebugCheckEqualCall(#a, #b, (#a "," #b __VA_OPT__("," #__VA_ARGS__)), __FILE__, __LINE__, a,           \
                                    b __VA_OPT__(, __VA_ARGS__));                                                      \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define DEBUG_PRECONDITION(cond, ...)                                                                                  \
  do                                                                                                                   \
  {                                                                                                                    \
    if (!(cond))                                                                                                       \
    {                                                                                                                  \
      ::tracer::DebugPreconditionCall(#cond, #__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));              \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define DEBUG_PRECONDITION_EQUAL(a, b, ...)                                                                            \
  do                                                                                                                   \
  {                                                                                                                    \
    if (!((a) == (b)))                                                                                                 \
    {                                                                                                                  \
      ::tracer::DebugPreconditionEqualCall(#a, #b, (#a "," #b __VA_OPT__("," #__VA_ARGS__)), __FILE__, __LINE__, a,    \
                                           b __VA_OPT__(, __VA_ARGS__));                                               \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#endif
