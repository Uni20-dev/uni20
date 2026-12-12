/**
 * \file qnum_presentation.hpp
 * \brief Quantum-number labels for presentation reports.
 */

#pragma once

#include <uni20/common/presentation.hpp>
#include <uni20/symmetry/qnum.hpp>

namespace uni20::presentation
{
/// \brief Build an unpadded charge label with Unicode pretty and exact fraction spellings.
/// \details A report can render the same label under different output policies, even after the QNum goes out of scope.
[[nodiscard]] inline styled_text pretty_charge(symmetry::QNum const& charge,
                                               symmetry::factor_heading heading = symmetry::factor_heading::labels)
{
  styled_text label;
  label.append_with_ascii_fallback(uni20::detail::format_sector(charge, heading, label_notation::pretty),
                                   uni20::detail::format_sector(charge, heading, label_notation::fraction));
  return label;
}
} // namespace uni20::presentation
