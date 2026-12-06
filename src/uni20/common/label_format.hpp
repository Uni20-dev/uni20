/**
 * \file label_format.hpp
 * \brief Shared format options for exact half-integers and symmetry labels.
 */

#pragma once

#include <string_view>

namespace uni20
{
/// \brief Presentation requested for the numbers within a label.
enum class label_notation
{
  decimal,
  fraction,
  pretty
};

namespace detail
{
/// \brief Consume an option word and its optional colon, preserving ordinary fill characters.
template <class ParseContext> constexpr bool take_label_option(ParseContext& ctx, std::string_view word)
{
  auto it = ctx.begin();
  for (char c : word)
  {
    if (it == ctx.end() || *it != c) return false;
    ++it;
  }
  if (it != ctx.end() && *it != '}')
  {
    if (*it != ':') return false;
    ++it;
  }
  ctx.advance_to(it);
  return true;
}

template <class ParseContext> constexpr auto parse_label_notation(ParseContext& ctx) -> label_notation
{
  if (take_label_option(ctx, "r")) return label_notation::fraction;
  if (take_label_option(ctx, "p")) return label_notation::pretty;
  return label_notation::decimal;
}

/// \brief Parse a shared label notation and delegate field layout to the underlying string formatter.
/// \details The protected base keeps its string debug-mode hook out of numeric range and tuple formatting.
template <class StringFormatter> struct label_formatter : protected StringFormatter
{
    template <class ParseContext> constexpr auto parse(ParseContext& ctx)
    {
      notation_ = parse_label_notation(ctx);
      return StringFormatter::parse(ctx);
    }

    template <class Value, class FormatContext> auto format(Value const& value, FormatContext& ctx) const
    {
      return StringFormatter::format(format_label(value, notation_), ctx);
    }

  protected:
    label_notation notation_ = label_notation::decimal;
};
} // namespace detail
} // namespace uni20
