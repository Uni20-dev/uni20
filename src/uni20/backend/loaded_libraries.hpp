#pragma once

#include <uni20/common/program.hpp>

namespace uni20::backend
{
/// \brief Collect loaded numerical libraries for a program's run records and build report.
/// \details Does not create provider handles or initialize CUDA.
[[nodiscard]] std::vector<presentation::loaded_library> loaded_libraries();
} // namespace uni20::backend
