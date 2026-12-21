#include <uni20/common/display.hpp>
#include <uni20/common/presentation.hpp>

#include "env_var_guard.hpp"

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <variant>
#include <vector>

namespace
{
namespace display = uni20::display;
namespace presentation = uni20::presentation;

[[nodiscard]] presentation::output_policy ascii_policy()
{
  auto policy = presentation::strict_ascii_policy();
  policy.color = presentation::color_mode::never;
  return policy;
}

[[nodiscard]] std::string render_ascii(display::event const& event)
{
  auto policy = ascii_policy();
  return std::visit([&](auto const& content) { return presentation::render_plain(content, policy); }, event.content);
}

[[nodiscard]] std::vector<std::string> split_lines(std::string const& text)
{
  std::vector<std::string> lines;
  std::string current;
  for (char ch : text)
  {
    if (ch == '\n')
    {
      lines.push_back(current);
      current.clear();
    }
    else
    {
      current.push_back(ch);
    }
  }
  lines.push_back(current);
  return lines;
}

display::streaming_table capture_numeric_rows(std::vector<std::string>& rows, std::size_t width = 40)
{
  auto table = display::table("");
  table
      .output([&rows](display::event const& event) { rows.push_back(split_lines(render_ascii(event)).back()); },
              ascii_policy())
      .wrap_width(width);
  return table;
}

void expect_no_trailing_spaces(std::string const& text)
{
  for (auto const& line : split_lines(text))
  {
    if (!line.empty())
    {
      EXPECT_NE(line.back(), ' ');
    }
  }
}

} // namespace

TEST(DisplaySink, RedirectedMessagesAndTablesWrapOnlyAtAnExplicitWidth)
{
  uni20::test::EnvVarGuard columns("COLUMNS");
  columns.unset();
  std::string const value(200, 'x');
  auto capture = [&] {
    testing::internal::CaptureStderr();
    presentation::styled_text message;
    message.append(value);
    display::emit(message, display::stream::err);
    auto table = display::table("Log", display::stream::err);
    table.column("id", display::width::fit()).column("value", display::width::share());
    table.row("first", value);
    table.row("second", value + "tail");
    return testing::internal::GetCapturedStderr();
  };
  auto const unbounded = capture();
  EXPECT_TRUE(unbounded.starts_with(value + "\n"));
  EXPECT_NE(unbounded.find(value + "tail"), std::string::npos);
  columns.set("40");
  EXPECT_EQ(capture().find(value), std::string::npos);
}

TEST(DisplaySinkDeathTest, InstalledSinkIsReleasedAtExit)
{
  // The forked child must see the parent's file name; a re-executed child would choose another.
  GTEST_FLAG_SET(death_test_style, "fast");
  // A sink that owns a buffered file must be released at exit, so that its output is flushed.
  // A directory of its own keeps concurrent runs of this test apart.
  std::string pattern = (std::filesystem::temp_directory_path() / "uni20-display-sink-XXXXXX").string();
  ASSERT_NE(mkdtemp(pattern.data()), nullptr);
  std::filesystem::path const directory = pattern;
  auto const path = directory / "transcript.txt";
  EXPECT_EXIT(
      {
        // The sink owns the only reference: std::exit does not unwind this block.
        display::set_sink([file = std::make_shared<std::ofstream>(path)](display::event const& event) {
          if (auto const* text = std::get_if<presentation::styled_text>(&event.content))
            *file << presentation::render_plain(*text) << '\n'; // buffered, never flushed here
        });
        display::info("written before exit");
        std::exit(0);
      },
      ::testing::ExitedWithCode(0), "");
  std::string line;
  {
    std::ifstream written(path);
    std::getline(written, line);
  } // closed before the directory is removed: NFS keeps an unlinked open file as a .nfs entry
  EXPECT_NE(line.find("written before exit"), std::string::npos);
  std::error_code error;
  std::filesystem::remove_all(directory, error);
}

TEST(DisplaySink, StatusHelpersEmitSemanticStyledText)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  display::success("converged in {} sweeps", 6);
  display::warning("bond cap {}", 256);
  display::partial("validated {} of {}", 3, 5);
  display::deferred("policy cleanup");
  display::skipped("CUDA backend unavailable");

  ASSERT_EQ(events.size(), 5U);
  EXPECT_EQ(events[0].destination, display::stream::err);
  EXPECT_TRUE(events[0].newline);
  EXPECT_TRUE(std::holds_alternative<presentation::styled_text>(events[0].content));

  EXPECT_EQ(render_ascii(events[0]), "[OK] converged in 6 sweeps");
  EXPECT_EQ(render_ascii(events[1]), "[WARN] bond cap 256");
  EXPECT_EQ(render_ascii(events[2]), "[PARTIAL] validated 3 of 5");
  EXPECT_EQ(render_ascii(events[3]), "[DEFER] policy cleanup");
  EXPECT_EQ(render_ascii(events[4]), "[SKIP] CUDA backend unavailable");
}

TEST(DisplaySink, StatusHelpersCaptureCallSite)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  auto const line = __LINE__ + 1;
  display::info("located");

  ASSERT_EQ(events.size(), 1U);
  EXPECT_EQ(events[0].where.line(), line);
  EXPECT_NE(std::string(events[0].where.file_name()).find("test_display.cpp"), std::string::npos);
}

TEST(DisplaySink, StatusCellDoesNotEmit)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  auto cell = display::status_cell(presentation::semantic_glyph::failure, "open finding {}", 10);

  EXPECT_TRUE(events.empty());
  EXPECT_EQ(presentation::render_plain(cell, ascii_policy()), "[FAIL] open finding 10");
}

TEST(DisplaySink, EmitCanRouteToStdoutAndSuppressTrailingNewline)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  presentation::styled_text text;
  text.append("plain message");
  display::emit(std::move(text), display::stream::out, false);

  ASSERT_EQ(events.size(), 1U);
  EXPECT_EQ(events[0].destination, display::stream::out);
  EXPECT_FALSE(events[0].newline);
  EXPECT_EQ(render_ascii(events[0]), "plain message");
}

TEST(DisplaySink, EmitReportPreservesReportUntilSinkRendering)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  presentation::report_builder report("Display report");
  report.status(presentation::semantic_glyph::info, "routing through sink").field("rows", 2);
  report.table("Summary")
      .grid()
      .column("state", presentation::table_alignment::left)
      .column("count")
      .row("accepted", 3)
      .row("skipped", 1);

  display::emit(std::move(report), display::stream::out);

  ASSERT_EQ(events.size(), 1U);
  EXPECT_EQ(events[0].destination, display::stream::out);
  EXPECT_TRUE(std::holds_alternative<presentation::report_builder>(events[0].content));

  auto const rendered = render_ascii(events[0]);
  EXPECT_NE(rendered.find("Display report"), std::string::npos);
  EXPECT_NE(rendered.find("[INFO] routing through sink"), std::string::npos);
  EXPECT_NE(rendered.find("accepted"), std::string::npos);
  EXPECT_NE(rendered.find("skipped"), std::string::npos);
}

TEST(DisplaySink, ScopedSinkRestoresPreviousSink)
{
  std::vector<display::event> outer_events;
  std::vector<display::event> inner_events;

  {
    display::scoped_sink outer([&](display::event const& event) { outer_events.push_back(event); });
    display::info("outer");

    {
      display::scoped_sink inner([&](display::event const& event) { inner_events.push_back(event); });
      display::info("inner");
    }

    display::info("outer again");
  }

  ASSERT_EQ(outer_events.size(), 2U);
  ASSERT_EQ(inner_events.size(), 1U);
  EXPECT_EQ(render_ascii(outer_events[0]), "[INFO] outer");
  EXPECT_EQ(render_ascii(inner_events[0]), "[INFO] inner");
  EXPECT_EQ(render_ascii(outer_events[1]), "[INFO] outer again");
}

TEST(DisplayStreamingTable, EmitsHeaderOnceAndKeepsLaterRowsCompact)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  auto table = display::table("Sweeps");
  table.wrap_width(24)
      .column("sweep", display::width::fixed(5))
      .column("status", display::width::fixed(12), presentation::table_alignment::left);

  table.row(1, "accepted");
  table.row(2, "bond cap reached here");
  table.row(3, "ok");

  ASSERT_EQ(events.size(), 3U);
  auto const first = render_ascii(events[0]);
  EXPECT_NE(first.find("Sweeps"), std::string::npos);
  EXPECT_NE(first.find("sweep"), std::string::npos);
  EXPECT_NE(first.find("status"), std::string::npos);
  EXPECT_NE(first.find("accepted"), std::string::npos);
  expect_no_trailing_spaces(first);

  auto const second_lines = split_lines(render_ascii(events[1]));
  EXPECT_GT(second_lines.size(), 1U);
  EXPECT_NE(second_lines[1].find("->"), std::string::npos);
  for (auto const& line : second_lines)
  {
    EXPECT_LE(presentation::display_width(line, ascii_policy()), 24U);
  }
  expect_no_trailing_spaces(render_ascii(events[1]));

  auto const third_lines = split_lines(render_ascii(events[2]));
  ASSERT_EQ(third_lines.size(), 1U);
  EXPECT_NE(third_lines[0].find("ok"), std::string::npos);
  expect_no_trailing_spaces(render_ascii(events[2]));
}

TEST(DisplayStreamingTable, FitNaturalWidthKeepsUnboundedRowsAligned)
{
  uni20::test::EnvVarGuard columns("COLUMNS");
  columns.unset();
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  // Without a width budget the column starts at its natural width, so the row written first is as
  // wide as the longer one written later.
  auto table = display::table("");
  table.column("path", display::width::fit(1, 13), presentation::table_alignment::left)
      .column("n", display::width::fixed(1));
  table.row("leaf", 1);
  table.row("outer -> leaf", 2);

  ASSERT_EQ(events.size(), 2U);
  auto const first = split_lines(render_ascii(events[0]));
  ASSERT_EQ(first.size(), 3U);
  EXPECT_EQ(first[1], "-------------  -");
  EXPECT_EQ(first[2], "leaf           1");
  EXPECT_EQ(split_lines(render_ascii(events[1])), std::vector<std::string>{"outer -> leaf  2"});
}

TEST(DisplayStreamingTable, FitNaturalWidthWithinTheBudgetKeepsRowsAligned)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  // Within the budget the column starts at its natural width, ahead of the shared column.
  auto table = display::table("");
  table.wrap_width(40)
      .column("path", display::width::fit(1, 13), presentation::table_alignment::left)
      .column("note", display::width::share(), presentation::table_alignment::left);
  table.row("leaf", "a");
  table.row("outer -> leaf", "b");

  ASSERT_EQ(events.size(), 2U);
  auto const first = split_lines(render_ascii(events[0]));
  ASSERT_EQ(first.size(), 3U);
  EXPECT_TRUE(first[1].starts_with("-------------  -"));
  EXPECT_EQ(first[2], "leaf           a");
  EXPECT_EQ(split_lines(render_ascii(events[1])), std::vector<std::string>{"outer -> leaf  b"});
}

TEST(DisplayStreamingTable, FitNaturalWidthsThatDoNotFitShareTheSlackEqually)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  // 50 cells less 4 of separators and 3 of headings leave 43. The short column takes the 4 it
  // needs, and the two long ones divide the other 39 instead of the first taking all of it.
  auto table = display::table("");
  table.wrap_width(50)
      .column("s", display::width::fit(1, 5), presentation::table_alignment::left)
      .column("a", display::width::fit(1, 40), presentation::table_alignment::left)
      .column("b", display::width::fit(1, 40), presentation::table_alignment::left);
  table.row("short", "x", "y");

  ASSERT_EQ(events.size(), 1U);
  auto const lines = split_lines(render_ascii(events[0]));
  ASSERT_GE(lines.size(), 2U);
  EXPECT_EQ(lines[1], std::string(5, '-') + "  " + std::string(20, '-') + "  " + std::string(21, '-'));
}

TEST(DisplayStreamingTable, FitNaturalWidthBeyondTheBudgetWrapsWithinItsCell)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  // A natural width wider than the budget neither widens the column past it nor turns the table
  // into vertical records. The long value wraps within its cell.
  auto table = display::table("");
  table.wrap_width(20)
      .column("path", display::width::fit(1, 40), presentation::table_alignment::left)
      .column("n", display::width::fixed(1));
  table.row("outer -> leaf -> leaf -> leaf", 1);

  ASSERT_EQ(events.size(), 1U);
  auto const lines = split_lines(render_ascii(events[0]));
  ASSERT_GT(lines.size(), 3U);
  EXPECT_TRUE(lines[0].starts_with("path"));
  EXPECT_FALSE(lines[0].starts_with("path:"));
  for (auto const& line : lines)
    EXPECT_LE(presentation::display_width(line, ascii_policy()), 20U);
}

TEST(DisplayStreamingTable, HeadingWiderThanAFixedWidthWrapsWithinTheColumn)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  auto table = display::table("");
  table.wrap_width(40)
      .column("Energy", display::width::fixed(3), presentation::table_alignment::left)
      .column("n", display::width::fixed(1));
  table.row(1.5, 7);

  ASSERT_EQ(events.size(), 1U);
  auto const lines = split_lines(render_ascii(events[0]));
  ASSERT_EQ(lines.size(), 4U); // two heading lines, the separator, the row
  EXPECT_EQ(lines[0], "Ene  n");
  EXPECT_EQ(lines[1], "rgy");
  EXPECT_EQ(lines[2], "---  -");
  EXPECT_EQ(lines[3], "1.5  7");
  expect_no_trailing_spaces(render_ascii(events[0]));
}

TEST(DisplayStreamingTable, VeryNarrowWidthUsesVerticalFallback)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  auto table = display::table("Tiny");
  table.wrap_width(16)
      .column("sweep", display::width::fixed(5))
      .column("status", display::width::fixed(12), presentation::table_alignment::left);

  table.row(2, "bond cap reached");

  ASSERT_EQ(events.size(), 1U);
  auto const rendered = render_ascii(events[0]);
  EXPECT_NE(rendered.find("Tiny"), std::string::npos);
  EXPECT_NE(rendered.find("sweep:"), std::string::npos);
  EXPECT_NE(rendered.find("status:"), std::string::npos);
  EXPECT_NE(rendered.find("bond"), std::string::npos);
  EXPECT_NE(rendered.find("->"), std::string::npos);
}

TEST(DisplayStreamingTable, AutomaticNumericValuesStayIntactInNarrowColumns)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });
  auto table = display::table();
  table.wrap_width(16).column("n", display::width::fixed(3));
  table.row(123456);
  ASSERT_EQ(events.size(), 1U);
  EXPECT_NE(render_ascii(events[0]).find("n: 123456"), std::string::npos);
}

TEST(DisplayStreamingTable, DefaultSinkDoesNotWrapAlreadyLaidOutNumericValues)
{
  uni20::test::EnvVarGuard columns("COLUMNS", "16");
  display::scoped_sink use_default(display::sink{});
  ::testing::internal::CaptureStdout();
  auto table = display::table();
  table.wrap_width(16).column("x", display::format::fixed(100));
  table.row(1.25);
  auto const rendered = ::testing::internal::GetCapturedStdout();
  EXPECT_NE(rendered.find("1.25" + std::string(98, '0')), std::string::npos) << rendered;
}

TEST(DisplayStreamingTable, WideSchemaUsesVerticalFallbackInsteadOfTerminalWrap)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  auto table = display::table("Wide");
  table.wrap_width(28)
      .column("sweep", display::width::fixed(5))
      .column("energy", display::width::fixed(14), presentation::table_alignment::decimal)
      .column("delta", display::width::fixed(10), presentation::table_alignment::decimal)
      .column("bond", display::width::fixed(6))
      .column("status", display::width::fixed(12), presentation::table_alignment::left);

  table.row(2, "-12.456789", "-1.1e-1", 256, "accepted");

  ASSERT_EQ(events.size(), 1U);
  auto const rendered = render_ascii(events[0]);
  EXPECT_NE(rendered.find("sweep:"), std::string::npos);
  EXPECT_NE(rendered.find("energy:"), std::string::npos);
  EXPECT_EQ(rendered.find("sweep  energy"), std::string::npos);
  for (auto const& line : split_lines(rendered))
  {
    EXPECT_LE(presentation::display_width(line, ascii_policy()), 28U);
  }
  expect_no_trailing_spaces(rendered);
}

TEST(DisplayStreamingTable, LongTitleWrapsWithContinuationMarker)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  auto table = display::table("Streaming diagnostics for an intentionally narrow terminal");
  table.wrap_width(28).column("sweep", display::width::fixed(5)).column("status", display::width::fixed(12));

  table.row(1, "ok");

  ASSERT_EQ(events.size(), 1U);
  auto const rendered = render_ascii(events[0]);
  auto const lines = split_lines(rendered);
  ASSERT_GE(lines.size(), 2U);
  EXPECT_NE(lines[1].find("->"), std::string::npos);
  for (auto const& line : lines)
  {
    EXPECT_LE(presentation::display_width(line, ascii_policy()), 28U);
  }
  expect_no_trailing_spaces(rendered);
}

TEST(DisplayStreamingTable, MarksWrappedCellEvenWhenFirstColumnWraps)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  auto table = display::table("Labels");
  table.wrap_width(24)
      .column("label", display::width::fixed(10), presentation::table_alignment::left)
      .column("status", display::width::fixed(8), presentation::table_alignment::left);

  table.row("alpha beta gamma", "ok");

  ASSERT_EQ(events.size(), 1U);
  auto const lines = split_lines(render_ascii(events[0]));
  ASSERT_GE(lines.size(), 4U);
  EXPECT_NE(lines.back().find("->"), std::string::npos);
  EXPECT_NE(lines.back().find("gamma"), std::string::npos);
  for (auto const& line : lines)
  {
    EXPECT_LE(presentation::display_width(line, ascii_policy()), 24U);
  }
  expect_no_trailing_spaces(render_ascii(events[0]));
}

TEST(DisplayStreamingTable, NaturalWidthSeedsOnlyTheDeclaredDecimalColumn)
{
  std::vector<std::string> rows;
  auto table = capture_numeric_rows(rows);
  table.column("calls", display::width::fit(10, 3), display::format::number())
      .column("running", display::width::fit(10), presentation::table_alignment::decimal);

  table.row(4, 4);
  table.row(-28, -28);
  table.row(5, 5);

  // A heading and a minimum wider than the values must not move either anchor.
  EXPECT_EQ(rows, (std::vector<std::string>{"  4         4", "-28         -28", "  5           5"}));
}

TEST(DisplayStreamingTable, NaturalWidthSubtractsTheFractionOfTheFirstFiniteValue)
{
  std::vector<std::string> rows;
  auto table = capture_numeric_rows(rows);
  table.column("measurement", display::width::fit(1, 6), display::format::fixed(2));

  table.row("missing");
  table.row(1.25);
  table.row(123.45);
  table.row(-123.5);
  table.row(2.0);

  ASSERT_EQ(rows.size(), 5u);
  EXPECT_EQ(rows[1], "  1.25");
  EXPECT_EQ(rows[2], "123.45");
  EXPECT_EQ(rows[3], "-123.50");
  EXPECT_EQ(rows[4], "   2.00");
}

TEST(DisplayStreamingTable, ExplicitDecimalAnchorOverridesNaturalWidthAndRespectsTheBudget)
{
  std::vector<std::string> rows;
  auto table = capture_numeric_rows(rows, 15);
  auto fixed = display::format::fixed(2);
  fixed.decimal_anchor = 3;
  table.column("x", display::width::fit(1, 8), fixed).column("y", display::width::fixed(5), fixed);

  table.row(1.25, 1.25);
  table.row(-12.5, 12.5);

  EXPECT_EQ(rows, (std::vector<std::string>{"  1.25     1.25", "-12.50    12.50"}));
}

TEST(DisplayStreamingTable, SmallNaturalWidthAndZeroAnchorAllowGrowth)
{
  std::vector<std::string> rows;
  auto table = capture_numeric_rows(rows);
  table.column("x", display::width::fit(8, 2), display::format::fixed(2))
      .column("y", display::width::fit(8, 6), presentation::table_alignment::decimal, {.decimal_anchor = 0});
  table.row(1.25, 1);
  table.row(-12.5, -12);
  table.row(2.0, 2);

  EXPECT_EQ(rows, (std::vector<std::string>{"1.25      1", "-12.50    -12", "  2.00      2"}));
}

TEST(DisplayStreamingTable, DecimalAlignmentKeepsLaterShorterFractionsAligned)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  auto table = display::table("Energy");
  table.wrap_width(60)
      .column("step", display::width::fixed(4))
      .column("energy", display::width::fixed(18), presentation::table_alignment::decimal, display::format::number())
      .column("state", display::width::fixed(6), presentation::table_alignment::left);

  table.row(1, -12.345678901234, "base");
  table.row(2, -12.467, "short");

  ASSERT_EQ(events.size(), 2U);
  auto const first_lines = split_lines(render_ascii(events[0]));
  ASSERT_FALSE(first_lines.empty());
  auto const first_row = first_lines.back();
  auto const second_lines = split_lines(render_ascii(events[1]));
  ASSERT_FALSE(second_lines.empty());
  auto const second_row = second_lines.front();

  ASSERT_NE(first_row.find('.'), std::string::npos);
  ASSERT_NE(second_row.find('.'), std::string::npos);
  EXPECT_EQ(first_row.find('.'), second_row.find('.'));
  expect_no_trailing_spaces(render_ascii(events[0]));
  expect_no_trailing_spaces(render_ascii(events[1]));
}

TEST(DisplayStreamingTable, ColumnNumericFormatAppliesToTypedValues)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  auto table = display::table("Energy");
  table.wrap_width(48)
      .column("step", display::width::fixed(4))
      .column("energy", display::width::fixed(12), display::format::fixed(3));

  table.row(1, 1.25);

  ASSERT_EQ(events.size(), 1U);
  auto const rendered = render_ascii(events[0]);
  EXPECT_NE(rendered.find("1.250"), std::string::npos);
  EXPECT_EQ(rendered.find("1.25  "), std::string::npos);
}

TEST(DisplayStreamingTable, NumericFormatWithoutWidthUsesFitColumn)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  auto table = display::table("Energy");
  table.wrap_width(48)
      .column("step", display::width::fixed(4))
      .column("energy", display::format::fixed(2))
      .column("state", display::width::fixed(5), presentation::table_alignment::left);

  table.row(1, 1234.5, "base");
  table.row(2, 1.25, "next");

  ASSERT_EQ(events.size(), 2U);
  auto const first_lines = split_lines(render_ascii(events[0]));
  auto const second_lines = split_lines(render_ascii(events[1]));
  ASSERT_FALSE(first_lines.empty());
  ASSERT_FALSE(second_lines.empty());

  auto const first_row = first_lines.back();
  auto const second_row = second_lines.front();
  ASSERT_NE(first_row.find('.'), std::string::npos);
  ASSERT_NE(second_row.find('.'), std::string::npos);
  EXPECT_EQ(first_row.find('.'), second_row.find('.'));
  EXPECT_NE(first_row.find("1234.50"), std::string::npos);
  EXPECT_NE(second_row.find("1.25"), std::string::npos);

  auto const header = first_lines.size() > 1 ? first_lines[1] : std::string{};
  auto const energy_position = header.find("energy");
  auto const state_position = header.find("state");
  ASSERT_NE(energy_position, std::string::npos);
  ASSERT_NE(state_position, std::string::npos);
  EXPECT_LT(state_position - energy_position, 14U);

  expect_no_trailing_spaces(render_ascii(events[0]));
  expect_no_trailing_spaces(render_ascii(events[1]));
}

TEST(DisplayStreamingTable, FitNumericColumnGrowsForLaterWideValues)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  auto table = display::table("Residuals");
  table.wrap_width(44)
      .column("id", display::width::fixed(2))
      .column("value", display::format::fixed(2))
      .column("status", display::width::share(1, 8), presentation::table_alignment::left);

  table.row(1, 1.25, "accepted");
  table.row(2, 123456789.12, "accepted");

  ASSERT_EQ(events.size(), 2U);
  auto const second = render_ascii(events[1]);
  EXPECT_NE(second.find("123456789.12"), std::string::npos);
  EXPECT_EQ(second.find("->"), std::string::npos);
  for (auto const& line : split_lines(second))
  {
    EXPECT_LE(presentation::display_width(line, ascii_policy()), 44U);
  }
  expect_no_trailing_spaces(second);
}

TEST(DisplayStreamingTable, NumericColumnTreatsTextAsExceptionalCell)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  auto table = display::table("Energy");
  table.wrap_width(64)
      .column("step", display::width::fixed(4))
      .column("energy", display::width::fixed(18), presentation::table_alignment::decimal, display::format::fixed(6))
      .column("state", display::width::fixed(8), presentation::table_alignment::left);

  table.row(1, -12.5, "base");
  table.row(2, "non-converged", "fail");
  table.row(3, -1.25, "after");

  ASSERT_EQ(events.size(), 3U);
  auto const first_lines = split_lines(render_ascii(events[0]));
  auto const second_lines = split_lines(render_ascii(events[1]));
  auto const third_lines = split_lines(render_ascii(events[2]));
  ASSERT_FALSE(first_lines.empty());
  ASSERT_FALSE(second_lines.empty());
  ASSERT_FALSE(third_lines.empty());

  auto const first_row = first_lines.back();
  auto const second_row = second_lines.front();
  auto const third_row = third_lines.front();

  EXPECT_NE(second_row.find("non-converged"), std::string::npos);
  EXPECT_EQ(second_row.find('.'), std::string::npos);
  ASSERT_NE(first_row.find('.'), std::string::npos);
  ASSERT_NE(third_row.find('.'), std::string::npos);
  EXPECT_EQ(first_row.find('.'), third_row.find('.'));
}

TEST(DisplayStreamingTable, RejectsMismatchedRowsAndLateSchemaChanges)
{
  auto table = display::table("Schema");
  table.wrap_width(40).column("a").column("b");

  EXPECT_THROW(table.row("only one cell"), std::invalid_argument);

  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });
  table.row("left", "right");

  EXPECT_THROW(table.column("c"), std::logic_error);
  EXPECT_THROW(table.wrap_width(80), std::logic_error);
  EXPECT_THROW(table.header_separator(false), std::logic_error);
}

TEST(DisplayStreamingTable, PreservesStyledCells)
{
  std::vector<display::event> events;
  display::scoped_sink capture([&](display::event const& event) { events.push_back(event); });

  auto red_bold = presentation::style("Red;Bold");
  auto table = display::table("Styled");
  table.wrap_width(36)
      .column("sweep", display::width::fixed(5))
      .column("status", display::width::share(1), presentation::table_alignment::left);

  table.row(1, red_bold(presentation::semantic_glyph::warning, "stagnated"));

  ASSERT_EQ(events.size(), 1U);

  auto color_policy = ascii_policy();
  color_policy.color = presentation::color_mode::always;
  auto const rendered = std::visit(
      [&](auto const& content) { return presentation::render_terminal(content, color_policy); }, events[0].content);

  EXPECT_NE(rendered.find("\033[1;31m[WARN]\033[0m"), std::string::npos);
  EXPECT_NE(rendered.find("\033[1;31mstagnated\033[0m"), std::string::npos);
  EXPECT_NE(render_ascii(events[0]).find("[WARN] stagnated"), std::string::npos);
}
