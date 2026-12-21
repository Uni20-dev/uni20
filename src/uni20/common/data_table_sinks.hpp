/**
 * \file data_table_sinks.hpp
 * \brief Synchronous CSV, TSV, JSON and terminal adapters for typed table subscriptions.
 */
#pragma once
#include "data_table_json.hpp"
#include "display.hpp"

namespace uni20::presentation
{
namespace data_table_detail
{
class delimited_sink {
  public:
    delimited_sink(std::ostream& out, char delimiter, delimited_options options)
        : out_(out), delimiter_(delimiter), options_(std::move(options))
    {}
    template <typename Schema>
    void begin(std::string const&, Schema const& schema, table_metadata const&, data_sink_start)
    {
      selection_ = resolve_projection(schema, options_.projection);
      write_delimited_header(out_, schema, selection_, delimiter_);
    }
    template <typename Schema, typename Row> void row(Schema const& schema, Row const& row)
    {
      write_delimited_row(out_, schema, row, selection_, delimiter_, options_);
    }
    void finish(table_metadata const&)
    {
      out_.flush();
      check_output(out_);
    }

  private:
    std::ostream& out_;
    char delimiter_;
    delimited_options options_;
    resolved_projection selection_;
};

class json_sink_adapter {
  public:
    json_sink_adapter(std::ostream& out, data_json_options options) : out_(out), options_(std::move(options)) {}
    template <typename Schema>
    void begin(std::string const& title, Schema const& schema, table_metadata const& metadata, data_sink_start start)
    {
      selection_ = resolve_projection(schema, {.columns = options_.columns});
      json_output out{out_};
      write_json_begin(out, title, schema, metadata, selection_, start);
    }
    template <typename Schema, typename Row> void row(Schema const& schema, Row const& row)
    {
      json_output out{out_};
      if (!std::exchange(first_, false)) out.put(',');
      write_json_row(out, schema, row, selection_);
    }
    void finish(table_metadata const& summary)
    {
      json_output out{out_};
      write_json_end(out, &summary);
      out_.flush();
      check_output(out_);
    }

  private:
    std::ostream& out_;
    data_json_options options_;
    resolved_projection selection_;
    bool first_ = true;
};
} // namespace data_table_detail

/// \brief Stream CSV rows to a borrowed stream, flushing on explicit sink/table finish.
/// \details Generic delimited output omits metadata and summaries to remain rectangular.
[[nodiscard]] inline auto csv_sink(std::ostream& out, delimited_options options = {})
{
  return data_table_detail::delimited_sink(out, ',', std::move(options));
}

/// \brief Stream tab-delimited CSV rows to a borrowed stream, flushing on explicit finish.
[[nodiscard]] inline auto tsv_sink(std::ostream& out, delimited_options options = {})
{
  return data_table_detail::delimited_sink(out, '\t', std::move(options));
}

/// \brief Stream a JSON document. Explicit finish closes its row array, writes summary and flushes.
/// \details An interrupted or failed JSON stream can be incomplete; it is not a checkpoint format.
[[nodiscard]] inline auto json_sink(std::ostream& out, data_json_options options = {})
{
  return data_table_detail::json_sink_adapter(out, std::move(options));
}

/// \brief Independent terminal projection, widths, and destination using the existing display router.
struct data_terminal_options
{
    table_projection projection = {};
    display::stream destination = display::stream::out;
    std::size_t minimum_column_width = 10;
    std::optional<std::size_t> wrap_width = std::nullopt;
    bool show_metadata = true;
    display::sink output = {};
    std::optional<output_policy> policy = std::nullopt;
};

namespace data_table_detail
{
template <typename T> display::formatted_cell terminal_cell(T const& value, data_column_display const& format)
{
  if constexpr (optional_traits<T>::optional)
  {
    if (value) return terminal_cell(*value, format);
    return {.text = styled_text{}.append(format.missing), .decimal_exception = true};
  }
  else
  {
    bool candidate = false;
    bool exception = false;
    if constexpr (Real<T>)
    {
      candidate = uni20::isfinite(value);
      exception = !candidate;
      if constexpr (runtime_real<T>)
        if (value.is_exact() && format.fractions) candidate = false;
    }
    else if constexpr (integer<T>)
      candidate = true;
    else if constexpr (half_integer<T>)
      candidate = !format.fractions;
    return {.text = styled_text{}.append(cell_text(value, format, false)),
            .decimal_candidate = candidate,
            .decimal_exception = exception,
            .keep_together = Real<T> || integer<T> || half_integer<T>};
  }
}

// Decimal digits of the largest exponent a real type can print, so that its column leaves room for it.
// binary128 reaches e+4932; an mpreal value beyond 1e+-9999 still widens its column.
template <typename T> int exponent_digits()
{
  if constexpr (requires { uni20::numeric_limits<T>::max_exponent10; })
  {
    int digits = 0;
    for (int e = uni20::numeric_limits<T>::max_exponent10; e > 0; e /= 10)
      ++digits;
    return digits;
  }
  else
    return 4;
}

// A column's streaming terminal width: its own width if it sets one, otherwise the minimum width of the
// display format that matches its numeric format, with the type's exponent digits, so that the header
// is laid out for the values the format can give. A runtime-precision column takes its default digit
// count from its working precision. Without a digit count, and for exact fractions, the column starts
// at the sink's minimum width.
template <typename Column>
display::column_width terminal_column_width(data_column_display const& display, std::size_t minimum)
{
  if (display.width) return *display.width;
  using real_type = value_type<typename Column::value_type>;
  if constexpr (Real<real_type>)
  {
    auto const& numeric = display.numeric;
    int digits = numeric.precision;
    if constexpr (runtime_real<real_type>)
    {
#if UNI20_HAS_MPREAL
      if (display.fractions) return display::width::fit(minimum);
      if (digits < 0 && display.working_precision)
        digits = static_cast<int>(mpfr_get_str_ndigits(10, display.working_precision->bit_count()));
#endif
    }
    else if (digits < 0)
      digits = uni20::numeric_limits<real_type>::max_digits10();
    if (digits >= 0)
    {
      int const exponent = exponent_digits<real_type>();
      auto const format = numeric.notation == real_format_notation::fixed ? display::format::fixed(digits)
                          : numeric.notation == real_format_notation::scientific
                              ? display::format::scientific(digits, {}, exponent)
                              : display::format::general(digits, {}, exponent);
      return display::width::fit(std::max(minimum, format.minimum_width));
    }
  }
  return display::width::fit(minimum);
}

class terminal_sink_adapter {
  public:
    explicit terminal_sink_adapter(data_terminal_options options) : options_(std::move(options)) {}
    template <typename Schema>
    void begin(std::string const& title, Schema const& schema, table_metadata const& metadata, data_sink_start)
    {
      selection_ = resolve_projection(schema, options_.projection);
      table_.emplace(title, options_.destination);
      if (options_.output) table_->output(options_.output, options_.policy.value_or(plain_policy()));
      if (options_.wrap_width) table_->wrap_width(*options_.wrap_width);
      for (std::size_t p = 0; p < selection_.indices.size(); ++p)
        visit_column(schema, selection_.indices[p], [&](auto const& column) {
          using column_type = std::remove_cvref_t<decltype(column)>;
          auto const& settings = selection_.display[p];
          table_->column(column.label(), terminal_column_width<column_type>(settings, options_.minimum_column_width),
                         settings.alignment, {.decimal_anchor = settings.decimal_anchor});
        });
      this->emit_metadata(metadata);
    }
    template <typename Schema, typename Row> void row(Schema const& schema, Row const& row)
    {
      std::vector<display::formatted_cell> cells;
      cells.reserve(selection_.indices.size());
      visit_selected(schema, row, selection_, [&](auto const&, auto const& value, auto const& format) {
        cells.push_back(terminal_cell(value, format));
      });
      table_->row(std::move(cells));
    }
    void finish(table_metadata const& summary) { this->emit_metadata(summary); }

  private:
    void emit_metadata(table_metadata const& metadata)
    {
      if (!options_.show_metadata) return;
      for (auto const& [key, value] : metadata)
      {
        auto text = styled_text{}.append(key + ": " + value);
        if (options_.output)
          options_.output(display::event{.destination = options_.destination,
                                         .content = std::move(text),
                                         .newline = true,
                                         .context = {},
                                         .where = std::source_location::current()});
        else
          display::emit(std::move(text), options_.destination);
      }
    }
    data_terminal_options options_;
    resolved_projection selection_;
    std::optional<display::streaming_table> table_;
};
} // namespace data_table_detail

/// \brief Stream deferred display formatting through display::streaming_table.
/// \details Uses each column's width, or the fit minimum of its numeric format, and the current display sink;
///          no table history is retained by the adapter.
[[nodiscard]] inline auto terminal_sink(data_terminal_options options = {})
{
  return data_table_detail::terminal_sink_adapter(std::move(options));
}
} // namespace uni20::presentation
