#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace uni20::diagnostics
{
/// \brief Symbol information available for one native frame, independent of the unwinder.
struct stacktrace_frame
{
    std::string function{};
    std::string file{};
    std::uint_least32_t line = 0;
};

/// \brief Abbreviate dynamic dimensions of qualified extents types in a demangled signature for display.
std::string display_stacktrace_signature(std::string_view signature);

/// \brief Extract the callable name for display and classification, or an empty string for an undecoded symbol.
std::string stacktrace_function_name(std::string_view signature);

/// \brief Recognize GCC and Clang coroutine resume clones in the original stacktrace description.
bool is_stacktrace_coroutine_body(std::string_view signature) noexcept;

/// \brief Recognize implementation frames that may sit between a capture and an application frame.
bool is_stacktrace_runtime_frame(std::string_view name, std::string_view file) noexcept;

/// \brief Recognize launch and resume frames beyond which callers belong to a different execution context.
bool is_stacktrace_execution_boundary(std::string_view name, std::string_view file) noexcept;
} // namespace uni20::diagnostics
