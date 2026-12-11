#pragma once

#include <uni20/config.hpp>

#include "demangle.hpp"
#include "floating_eq.hpp"

#include <atomic>
#include <cstddef>
#include <fmt/format.h>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#ifndef TRACE_DISABLE
#define TRACE_DISABLE 0
#endif

// stringize helper (two levels needed so that macro args expand first)
#define TRACE_STRINGIZE_IMPL(x) #x
#define TRACE_STRINGIZE(x) TRACE_STRINGIZE_IMPL(x)

namespace tracer::detail
{

[[nodiscard]] constexpr bool is_constant_evaluation() noexcept { return std::is_constant_evaluated(); }

} // namespace tracer::detail

// COMPILER_NOTE emits an information message during compilation. msg must be a string literal.
#if defined(_MSC_VER)
// On MSVC, use __pragma without needing quotes around the entire pragma.
#define COMPILER_NOTE(msg) __pragma(message(msg))
#else
// On GCC/Clang, use the standard _Pragma operator with a string.
#define COMPILER_NOTE(msg) _Pragma(TRACE_STRINGIZE(message msg))
#endif

// COMPILER_WARNING_NOTE(msg):
//   – On GCC/Clang: emits a compile‐time warning via an unnamed lambda with a deprecation attribute.
//   – On MSVC: no effect.
#if defined(__clang__) || defined(__GNUC__)
#define COMPILER_WARNING_NOTE(msg)                                                                                     \
  do                                                                                                                   \
  {                                                                                                                    \
    ([]() __attribute__((deprecated(msg))){})();                                                                       \
  }                                                                                                                    \
  while (0)
#else
#define COMPILER_WARNING_NOTE(msg)                                                                                     \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)
#endif

// TRACE MACROS
// These macros forward both the stringified expression list and the evaluated
// arguments, along with file and line info, to the corresponding trace functions.
// In constexpr context there doesn't seem to be any way to make these work - the only
// option is that in constexpr context they expand to nothing
#define TRACE(...)                                                                                                     \
  do                                                                                                                   \
  {                                                                                                                    \
    if (::tracer::detail::is_constant_evaluation())                                                                    \
    {}                                                                                                                 \
    else                                                                                                               \
    {                                                                                                                  \
      if constexpr (TRACE_DISABLE)                                                                                     \
      {}                                                                                                               \
      else                                                                                                             \
      {                                                                                                                \
        ::tracer::TraceCall(#__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                               \
      }                                                                                                                \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define TRACE_IF(cond, ...)                                                                                            \
  do                                                                                                                   \
  {                                                                                                                    \
    if (::tracer::detail::is_constant_evaluation())                                                                    \
    {}                                                                                                                 \
    else                                                                                                               \
    {                                                                                                                  \
      if constexpr (TRACE_DISABLE)                                                                                     \
      {}                                                                                                               \
      else if (cond)                                                                                                   \
      {                                                                                                                \
        if (::tracer::detail::is_constant_evaluation())                                                                \
        {}                                                                                                             \
        else                                                                                                           \
        {                                                                                                              \
          ::tracer::TraceCall(#__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                             \
        }                                                                                                              \
      }                                                                                                                \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define TRACE_ONCE(...)                                                                                                \
  do                                                                                                                   \
  {                                                                                                                    \
    if (::tracer::detail::is_constant_evaluation())                                                                    \
    {}                                                                                                                 \
    else                                                                                                               \
    {                                                                                                                  \
      if constexpr (TRACE_DISABLE)                                                                                     \
      {}                                                                                                               \
      else                                                                                                             \
      {                                                                                                                \
        static std::atomic_flag _trace_once_flag = ATOMIC_FLAG_INIT;                                                   \
        if (!_trace_once_flag.test_and_set(std::memory_order_relaxed))                                                 \
        {                                                                                                              \
          ::tracer::TraceOnceCall(#__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                         \
        }                                                                                                              \
      }                                                                                                                \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define TRACE_MODULE(m, ...)                                                                                           \
  do                                                                                                                   \
  {                                                                                                                    \
    if (::tracer::detail::is_constant_evaluation())                                                                    \
    {}                                                                                                                 \
    else                                                                                                               \
    {                                                                                                                  \
      if constexpr (ENABLE_TRACE_##m)                                                                                  \
      {                                                                                                                \
        if constexpr (TRACE_DISABLE)                                                                                   \
        {}                                                                                                             \
        else                                                                                                           \
        {                                                                                                              \
          ::tracer::TraceModuleCall(#m, #__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                   \
        }                                                                                                              \
      }                                                                                                                \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define TRACE_MODULE_IF(m, cond, ...)                                                                                  \
  do                                                                                                                   \
  {                                                                                                                    \
    if (::tracer::detail::is_constant_evaluation())                                                                    \
    {}                                                                                                                 \
    else                                                                                                               \
    {                                                                                                                  \
      if constexpr (ENABLE_TRACE_##m)                                                                                  \
      {                                                                                                                \
        if (cond)                                                                                                      \
        {                                                                                                              \
          if constexpr (TRACE_DISABLE)                                                                                 \
          {}                                                                                                           \
          else                                                                                                         \
          {                                                                                                            \
            ::tracer::TraceModuleCall(#m, #__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                 \
          }                                                                                                            \
        }                                                                                                              \
      }                                                                                                                \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define TRACE_STACK(...)                                                                                               \
  do                                                                                                                   \
  {                                                                                                                    \
    if (::tracer::detail::is_constant_evaluation())                                                                    \
    {}                                                                                                                 \
    else                                                                                                               \
    {                                                                                                                  \
      if constexpr (TRACE_DISABLE)                                                                                     \
      {}                                                                                                               \
      else                                                                                                             \
      {                                                                                                                \
        ::tracer::TraceStackCall(#__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                          \
      }                                                                                                                \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define TRACE_IF_STACK(cond, ...)                                                                                      \
  do                                                                                                                   \
  {                                                                                                                    \
    if (::tracer::detail::is_constant_evaluation())                                                                    \
    {}                                                                                                                 \
    else                                                                                                               \
    {                                                                                                                  \
      if constexpr (TRACE_DISABLE)                                                                                     \
      {}                                                                                                               \
      else if (cond)                                                                                                   \
      {                                                                                                                \
        if (::tracer::detail::is_constant_evaluation())                                                                \
        {}                                                                                                             \
        else                                                                                                           \
        {                                                                                                              \
          ::tracer::TraceStackCall(#__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                        \
        }                                                                                                              \
      }                                                                                                                \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define TRACE_ONCE_STACK(...)                                                                                          \
  do                                                                                                                   \
  {                                                                                                                    \
    if (::tracer::detail::is_constant_evaluation())                                                                    \
    {}                                                                                                                 \
    else                                                                                                               \
    {                                                                                                                  \
      if constexpr (TRACE_DISABLE)                                                                                     \
      {}                                                                                                               \
      else                                                                                                             \
      {                                                                                                                \
        static std::atomic_flag _trace_once_stack_flag = ATOMIC_FLAG_INIT;                                             \
        if (!_trace_once_stack_flag.test_and_set(std::memory_order_relaxed))                                           \
        {                                                                                                              \
          ::tracer::TraceStackOnceCall(#__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                    \
        }                                                                                                              \
      }                                                                                                                \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define TRACE_MODULE_STACK(m, ...)                                                                                     \
  do                                                                                                                   \
  {                                                                                                                    \
    if (::tracer::detail::is_constant_evaluation())                                                                    \
    {}                                                                                                                 \
    else                                                                                                               \
    {                                                                                                                  \
      if constexpr (ENABLE_TRACE_##m)                                                                                  \
      {                                                                                                                \
        if constexpr (TRACE_DISABLE)                                                                                   \
        {}                                                                                                             \
        else                                                                                                           \
        {                                                                                                              \
          ::tracer::TraceModuleStackCall(#m, #__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));              \
        }                                                                                                              \
      }                                                                                                                \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define TRACE_MODULE_IF_STACK(m, cond, ...)                                                                            \
  do                                                                                                                   \
  {                                                                                                                    \
    if (::tracer::detail::is_constant_evaluation())                                                                    \
    {}                                                                                                                 \
    else                                                                                                               \
    {                                                                                                                  \
      if constexpr (ENABLE_TRACE_##m)                                                                                  \
      {                                                                                                                \
        if (cond)                                                                                                      \
        {                                                                                                              \
          if constexpr (TRACE_DISABLE)                                                                                 \
          {}                                                                                                           \
          else                                                                                                         \
          {                                                                                                            \
            ::tracer::TraceModuleStackCall(#m, #__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));            \
          }                                                                                                            \
        }                                                                                                              \
      }                                                                                                                \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

// CHECK and PRECONDITION MACROS
// These macros check a condition and, if false, print diagnostic information and abort.
// They forward additional debug information similarly to the TRACE macros.

#define CHECK(cond, ...)                                                                                               \
  do                                                                                                                   \
  {                                                                                                                    \
    if (!(cond))                                                                                                       \
    {                                                                                                                  \
      ::tracer::CheckCall(#cond, #__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                          \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define CHECK_EQUAL(a, b, ...)                                                                                         \
  do                                                                                                                   \
  {                                                                                                                    \
    if (!((a) == (b)))                                                                                                 \
    {                                                                                                                  \
      ::tracer::CheckEqualCall(#a, #b, (#a "," #b __VA_OPT__("," #__VA_ARGS__)), __FILE__, __LINE__, a,                \
                               b __VA_OPT__(, __VA_ARGS__));                                                           \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

// Bind extra arguments for the duration of the check so temporaries remain alive
// and the failure diagnostic uses the same operands and tolerance as comparison.
#define CHECK_FLOATING_EQ(a, b, ...)                                                                                   \
  do                                                                                                                   \
  {                                                                                                                    \
    auto va = (a);                                                                                                     \
    auto vb = (b);                                                                                                     \
    using T = std::decay_t<decltype(va)>;                                                                              \
    static_assert(::uni20::check::UlpComparable<T>, "CHECK_FLOATING_EQ requires a ULP-comparable scalar");             \
    [&](auto const&... extra)                                                                                          \
    {                                                                                                                  \
      auto const ulps = ::tracer::detail::get_ulps(va, vb, extra...);                                                  \
      if (!::uni20::check::FloatingULP<T>::eq(va, vb, ulps))                                                           \
      {                                                                                                                \
        ::tracer::CheckFloatingEqCall(#a, #b, ulps, (#a "," #b __VA_OPT__("," #__VA_ARGS__)),                          \
                                      __FILE__, __LINE__, va, vb, extra...);                                           \
      }                                                                                                                \
    }(__VA_ARGS__);                                                                                                    \
  }                                                                                                                    \
  while (0)

#define PRECONDITION(cond, ...)                                                                                        \
  do                                                                                                                   \
  {                                                                                                                    \
    if (!(cond))                                                                                                       \
    {                                                                                                                  \
      ::tracer::PreconditionCall(#cond, #__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                   \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define PRECONDITION_EQUAL(a, b, ...)                                                                                  \
  do                                                                                                                   \
  {                                                                                                                    \
    if (!((a) == (b)))                                                                                                 \
    {                                                                                                                  \
      ::tracer::PreconditionEqualCall(#a, #b, (#a "," #b __VA_OPT__("," #__VA_ARGS__)), __FILE__, __LINE__, a,         \
                                      b __VA_OPT__(, __VA_ARGS__));                                                    \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define PRECONDITION_FLOATING_EQ(a, b, ...)                                                                            \
  do                                                                                                                   \
  {                                                                                                                    \
    auto va = (a);                                                                                                     \
    auto vb = (b);                                                                                                     \
    using T = std::decay_t<decltype(va)>;                                                                              \
    static_assert(::uni20::check::UlpComparable<T>, "PRECONDITION_FLOATING_EQ requires a ULP-comparable scalar");      \
    [&](auto const&... extra)                                                                                          \
    {                                                                                                                  \
      auto const ulps = ::tracer::detail::get_ulps(va, vb, extra...);                                                  \
      if (!::uni20::check::FloatingULP<T>::eq(va, vb, ulps))                                                           \
      {                                                                                                                \
        ::tracer::PreconditionFloatingEqCall(#a, #b, ulps, (#a "," #b __VA_OPT__("," #__VA_ARGS__)),                   \
                                             __FILE__, __LINE__, va, vb, extra...);                                    \
      }                                                                                                                \
    }(__VA_ARGS__);                                                                                                    \
  }                                                                                                                    \
  while (0)

// PANIC is used to unconditionally abort
#define PANIC(...) tracer::PanicCall(#__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));

// ERROR MACROS
// These macros report an error, printing debug information and then either abort
// or throw an exception based on a global configuration flag.
#define ERROR(...) tracer::ErrorCall(#__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));

#define ERROR_IF(cond, ...)                                                                                            \
  do                                                                                                                   \
  {                                                                                                                    \
    if (cond)                                                                                                          \
    {                                                                                                                  \
      ::tracer::ErrorIfCall(#cond, #__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                        \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

// ---------------------------------------------------------------------------
// DEBUG MACROS (compile to nothing if NDEBUG is defined)
#if defined(NDEBUG)
#define DEBUG_TRACE(...)                                                                                               \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)
#define DEBUG_TRACE_IF(...)                                                                                            \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)
#define DEBUG_TRACE_ONCE(...)                                                                                          \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)
#define DEBUG_TRACE_MODULE(...)                                                                                        \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)
#define DEBUG_TRACE_MODULE_IF(...)                                                                                     \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)
#define DEBUG_TRACE_STACK(...)                                                                                         \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)
#define DEBUG_TRACE_IF_STACK(...)                                                                                      \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)
#define DEBUG_TRACE_ONCE_STACK(...)                                                                                    \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)
#define DEBUG_TRACE_MODULE_STACK(...)                                                                                  \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)
#define DEBUG_TRACE_MODULE_IF_STACK(...)                                                                               \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)
#define DEBUG_CHECK(...)                                                                                               \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)
#define DEBUG_CHECK_EQUAL(...)                                                                                         \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)
#define DEBUG_CHECK_FLOATING_EQ(...)                                                                                   \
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
#define DEBUG_PRECONDITION_FLOATING_EQ(...)                                                                            \
  do                                                                                                                   \
  {}                                                                                                                   \
  while (0)
#else

#define DEBUG_TRACE(...)                                                                                               \
  do                                                                                                                   \
  {                                                                                                                    \
    if constexpr (TRACE_DISABLE)                                                                                       \
    {}                                                                                                                 \
    else                                                                                                               \
      ::tracer::DebugTraceCall(#__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                            \
  }                                                                                                                    \
  while (0)

#define DEBUG_TRACE_IF(cond, ...)                                                                                      \
  do                                                                                                                   \
  {                                                                                                                    \
    if constexpr (TRACE_DISABLE)                                                                                       \
    {}                                                                                                                 \
    else if (cond)                                                                                                     \
    {                                                                                                                  \
      ::tracer::DebugTraceCall(#__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                            \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define DEBUG_TRACE_ONCE(...)                                                                                          \
  do                                                                                                                   \
  {                                                                                                                    \
    if (::tracer::detail::is_constant_evaluation())                                                                    \
    {}                                                                                                                 \
    else                                                                                                               \
    {                                                                                                                  \
      if constexpr (TRACE_DISABLE)                                                                                     \
      {}                                                                                                               \
      else                                                                                                             \
      {                                                                                                                \
        static std::atomic_flag _trace_once_flag = ATOMIC_FLAG_INIT;                                                   \
        if (!_trace_once_flag.test_and_set(std::memory_order_relaxed))                                                 \
        {                                                                                                              \
          ::tracer::DebugTraceOnceCall(#__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                    \
        }                                                                                                              \
      }                                                                                                                \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define DEBUG_TRACE_MODULE(m, ...)                                                                                     \
  do                                                                                                                   \
  {                                                                                                                    \
    if constexpr (TRACE_DISABLE)                                                                                       \
    {}                                                                                                                 \
    else if constexpr (ENABLE_TRACE_##m)                                                                               \
    {                                                                                                                  \
      ::tracer::DebugTraceModuleCall(#m, #__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                  \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define DEBUG_TRACE_MODULE_IF(m, cond, ...)                                                                            \
  do                                                                                                                   \
  {                                                                                                                    \
    if constexpr (TRACE_DISABLE)                                                                                       \
    {}                                                                                                                 \
    else if constexpr (ENABLE_TRACE_##m)                                                                               \
    {                                                                                                                  \
      if (cond)                                                                                                        \
      {                                                                                                                \
        ::tracer::DebugTraceModuleCall(#m, #__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                \
      }                                                                                                                \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define DEBUG_TRACE_STACK(...)                                                                                         \
  do                                                                                                                   \
  {                                                                                                                    \
    if constexpr (TRACE_DISABLE)                                                                                       \
    {}                                                                                                                 \
    else                                                                                                               \
      ::tracer::DebugTraceStackCall(#__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                       \
  }                                                                                                                    \
  while (0)

#define DEBUG_TRACE_IF_STACK(cond, ...)                                                                                \
  do                                                                                                                   \
  {                                                                                                                    \
    if constexpr (TRACE_DISABLE)                                                                                       \
    {}                                                                                                                 \
    else if (cond)                                                                                                     \
    {                                                                                                                  \
      ::tracer::DebugTraceStackCall(#__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));                       \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define DEBUG_TRACE_ONCE_STACK(...)                                                                                    \
  do                                                                                                                   \
  {                                                                                                                    \
    if (::tracer::detail::is_constant_evaluation())                                                                    \
    {}                                                                                                                 \
    else                                                                                                               \
    {                                                                                                                  \
      if constexpr (TRACE_DISABLE)                                                                                     \
      {}                                                                                                               \
      else                                                                                                             \
      {                                                                                                                \
        static std::atomic_flag _debug_trace_once_stack_flag = ATOMIC_FLAG_INIT;                                       \
        if (!_debug_trace_once_stack_flag.test_and_set(std::memory_order_relaxed))                                     \
        {                                                                                                              \
          ::tracer::DebugTraceStackOnceCall(#__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));               \
        }                                                                                                              \
      }                                                                                                                \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define DEBUG_TRACE_MODULE_STACK(m, ...)                                                                               \
  do                                                                                                                   \
  {                                                                                                                    \
    if constexpr (TRACE_DISABLE)                                                                                       \
    {}                                                                                                                 \
    else if constexpr (ENABLE_TRACE_##m)                                                                               \
    {                                                                                                                  \
      ::tracer::DebugTraceModuleStackCall(#m, #__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));             \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

#define DEBUG_TRACE_MODULE_IF_STACK(m, cond, ...)                                                                      \
  do                                                                                                                   \
  {                                                                                                                    \
    if constexpr (TRACE_DISABLE)                                                                                       \
    {}                                                                                                                 \
    else if constexpr (ENABLE_TRACE_##m)                                                                               \
    {                                                                                                                  \
      if (cond)                                                                                                        \
      {                                                                                                                \
        ::tracer::DebugTraceModuleStackCall(#m, #__VA_ARGS__, __FILE__, __LINE__ __VA_OPT__(, __VA_ARGS__));           \
      }                                                                                                                \
    }                                                                                                                  \
  }                                                                                                                    \
  while (0)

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

#define DEBUG_CHECK_FLOATING_EQ(a, b, ...)                                                                             \
  do                                                                                                                   \
  {                                                                                                                    \
    auto va = (a);                                                                                                     \
    auto vb = (b);                                                                                                     \
    using T = std::decay_t<decltype(va)>;                                                                              \
    static_assert(::uni20::check::UlpComparable<T>, "DEBUG_CHECK_FLOATING_EQ requires a ULP-comparable scalar");       \
    [&](auto const&... extra)                                                                                          \
    {                                                                                                                  \
      auto const ulps = ::tracer::detail::get_ulps(va, vb, extra...);                                                  \
      if (!::uni20::check::FloatingULP<T>::eq(va, vb, ulps))                                                           \
      {                                                                                                                \
        ::tracer::DebugCheckFloatingEqCall(#a, #b, ulps, (#a "," #b __VA_OPT__("," #__VA_ARGS__)),                     \
                                           __FILE__, __LINE__, va, vb, extra...);                                      \
      }                                                                                                                \
    }(__VA_ARGS__);                                                                                                    \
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

#define DEBUG_PRECONDITION_FLOATING_EQ(a, b, ...)                                                                      \
  do                                                                                                                   \
  {                                                                                                                    \
    auto va = (a);                                                                                                     \
    auto vb = (b);                                                                                                     \
    using T = std::decay_t<decltype(va)>;                                                                              \
    static_assert(::uni20::check::UlpComparable<T>, "DEBUG_PRECONDITION_FLOATING_EQ requires a ULP-comparable scalar"); \
    [&](auto const&... extra)                                                                                          \
    {                                                                                                                  \
      auto const ulps = ::tracer::detail::get_ulps(va, vb, extra...);                                                  \
      if (!::uni20::check::FloatingULP<T>::eq(va, vb, ulps))                                                           \
      {                                                                                                                \
        ::tracer::DebugPreconditionFloatingEqCall(#a, #b, ulps, (#a "," #b __VA_OPT__("," #__VA_ARGS__)),              \
                                                  __FILE__, __LINE__, va, vb, extra...);                               \
      }                                                                                                                \
    }(__VA_ARGS__);                                                                                                    \
  }                                                                                                                    \
  while (0)

#endif

#include "trace_impl.hpp"

namespace tracer
{

//
// TracingBaseClass
//

/// \brief Compile-time string wrapper for use as a non-type template parameter.
///
/// Usage: Use as `CTStr{"ClassName"}` to pass a string literal as a template parameter.
/// @tparam N The length of the string literal, including the null terminator.
template <size_t N> struct BaseName
{
    char value[N]; ///< The wrapped string literal.
    /// \brief Construct from a string literal.
    /// \param str The string literal (e.g., "AsyncTask").
    constexpr BaseName(const char (&str)[N])
    {
      for (size_t i = 0; i < N; ++i)
        value[i] = str[i];
    }
    /// \brief Convert to std::string_view (excluding null terminator).
    constexpr operator std::string_view() const { return {value, N - 1}; }
};

/// \brief CRTP tracing base class that emits messages with demangled type name.
/// \ingroup trace
///
/// @tparam Tag Compile-time string, e.g., CTStr{"AsyncTask"}.
///
/// Inherit from this class to automatically trace construction, destruction,
/// and assignment of derived objects. All trace messages are tagged with the class name.
template <typename Derived> struct TracingBaseClass
{
    /// \brief Get this pointer as Derived* (for CRTP usage).
    Derived const* This() const noexcept { return static_cast<Derived const*>(this); }
    Derived* This() noexcept { return static_cast<Derived*>(this); }

    /// \brief Get demangled class name of the CRTP derived class.
    [[nodiscard]] std::string DerivedName() const { return uni20::demangle::demangle(typeid(Derived).name()); }

    template <typename T> detail::TraceNameValue OtherPointer(T* x) const
    {
      return detail::TraceNameValue("other", fmt::format("{:p}", fmt::ptr(x)));
    }
    [[nodiscard]] detail::TraceNameValue ThisPointer() const
    {
      return detail::TraceNameValue("this", fmt::format("{:p}", fmt::ptr(this)));
    }

    /// \brief Default constructor. Emits a trace message.
    TracingBaseClass() { TRACE(DerivedName() + " default constructor", ThisPointer()); }

    template <typename... Args> TracingBaseClass(Args&&... args)
    {
      TRACE(DerivedName() + " forwarding constructor", ThisPointer(), args...);
    }

    /// \brief Copy constructor. Emits a trace message.
    TracingBaseClass(const TracingBaseClass& other)
    {
      TRACE(DerivedName() + " copy constructor", ThisPointer(), OtherPointer(&other));
    }

    /// \brief Move constructor. Emits a trace message.
    TracingBaseClass(TracingBaseClass&& other) noexcept
    {
      TRACE(DerivedName() + " move constructor", ThisPointer(), OtherPointer(&other));
    }

    /// \brief Move constructor. Emits a trace message.
    TracingBaseClass(Derived&& other) noexcept
    {
      TRACE(DerivedName() + " move constructor", ThisPointer(), OtherPointer(&other));
    }

    /// \brief Copy assignment. Emits a trace message.
    TracingBaseClass& operator=(const TracingBaseClass& other)
    {
      if (this != &other)
      {
        TRACE(DerivedName() + " copy assignment", ThisPointer(), OtherPointer(&other));
      }
      return *this;
    }

    /// \brief Move assignment. Emits a trace message.
    TracingBaseClass& operator=(TracingBaseClass&& other) noexcept
    {
      if (this != &other)
      {
        TRACE(DerivedName() + " move assignment", ThisPointer(), OtherPointer(&other));
      }
      return *this;
    }

    /// \brief Destructor. Emits a trace message.
    ~TracingBaseClass() { TRACE(DerivedName() + " destructor", ThisPointer()); }
};

#define TRACE_BASE_CLASS(Name) tracer::TracingBaseClass<tracer::BaseName(TRACE_STRINGIZE(Name)), Name>

// #define TRACE_BASE_CLASS(Identifier) tracer::TracingBaseClass<tracer::BaseName{#Identifier}, Identifier>
} // namespace tracer
