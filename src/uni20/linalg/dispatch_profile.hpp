#pragma once

#include <string_view>

namespace uni20::linalg::dispatch_diagnostics
{
struct event;

namespace detail
{
/// Reads the process environment once and starts the selected aggregate report or live event log.
bool profile_enabled() noexcept;
void finish_profile_observation() noexcept;
void record_profile(event const& diagnostic, std::string_view dispatch_path) noexcept;
} // namespace detail
} // namespace uni20::linalg::dispatch_diagnostics
