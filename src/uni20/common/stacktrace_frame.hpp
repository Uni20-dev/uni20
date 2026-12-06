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

/// \brief Extract the callable name from a stacktrace description for display and classification.
std::string stacktrace_function_name(std::string_view signature);

/// \brief Recognize implementation frames that may sit between a capture and an application frame.
bool is_stacktrace_runtime_frame(std::string_view name, std::string_view file) noexcept;

/// \brief Recognize launch and resume frames beyond which callers belong to a different execution context.
bool is_stacktrace_execution_boundary(std::string_view name, std::string_view file) noexcept;
} // namespace uni20::diagnostics
