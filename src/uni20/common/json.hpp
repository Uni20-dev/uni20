/**
 * \file json.hpp
 * \brief JSON string encoding and live JSON Lines output for presentation sinks.
 */
#pragma once

#include <filesystem>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace uni20::presentation
{
/// \brief Write a quoted UTF-8 JSON string, escaping syntax and control characters.
/// \throws std::invalid_argument If the value contains invalid UTF-8.
void write_json_string(std::ostream& out, std::string_view value);

/// \brief Exclusively create a JSON Lines file and publish each completed record to the operating system.
/// \details Callers sharing a writer must serialize their calls. A file write error closes the writer, leaving earlier
///          records intact and at most an unterminated tail. Closing never replays record bytes.
class jsonl_writer {
  public:
    explicit jsonl_writer(std::filesystem::path const& path);
    jsonl_writer(jsonl_writer const&) = delete;
    jsonl_writer& operator=(jsonl_writer const&) = delete;
    ~jsonl_writer();

    [[nodiscard]] bool is_open() const noexcept { return fd_ >= 0; }

    /// \brief Encode one JSON value on a single physical line. The writer supplies its terminating newline.
    /// \details The encoder receives a stream using the classic locale. If it throws, the file is untouched
    ///          and the writer may be reused. The encoder is responsible for the JSON syntax of its value.
    template <typename Encoder> void write_record(Encoder&& encode)
    {
      if (!this->is_open()) throw std::logic_error("JSONL writer is closed");
      std::ostringstream record;
      record.exceptions(std::ios::badbit | std::ios::failbit);
      record.imbue(std::locale::classic());
      std::forward<Encoder>(encode)(record);
      this->append_record(std::move(record).str());
    }

    /// \brief Close the file and report close errors. Repeated calls are harmless.
    void close();

  private:
    void append_record(std::string record);
    int fd_;
};
} // namespace uni20::presentation
