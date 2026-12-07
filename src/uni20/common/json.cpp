#include "json.hpp"

#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <limits>
#include <system_error>
#include <unistd.h>

namespace uni20::presentation
{
void write_json_string(std::ostream& out, std::string_view value)
{
  // Reject invalid UTF-8, overlong sequences, surrogate code points and values beyond U+10FFFF.
  for (std::size_t i = 0; i < value.size();)
  {
    auto c = static_cast<unsigned char>(value[i++]);
    if (c < 0x80) continue;
    unsigned count = c >= 0xC2 && c <= 0xDF ? 1 : c >= 0xE0 && c <= 0xEF ? 2 : c >= 0xF0 && c <= 0xF4 ? 3 : 0;
    if (!count || count > value.size() - i) throw std::invalid_argument("invalid UTF-8 in JSON string");
    unsigned code = c & ((1U << (6 - count)) - 1);
    for (unsigned j = 0; j < count; ++j)
    {
      auto next = static_cast<unsigned char>(value[i++]);
      if ((next & 0xC0) != 0x80) throw std::invalid_argument("invalid UTF-8 in JSON string");
      code = (code << 6) | (next & 0x3F);
    }
    if ((count == 1 && code < 0x80) || (count == 2 && code < 0x800) || (count == 3 && code < 0x10000) ||
        (code >= 0xD800 && code <= 0xDFFF) || code > 0x10FFFF)
      throw std::invalid_argument("invalid UTF-8 in JSON string");
  }
  out.put('"');
  constexpr char hex[] = "0123456789abcdef";
  for (unsigned char c : value)
  {
    if (c == '"' || c == '\\')
    {
      out.put('\\');
      out.put(static_cast<char>(c));
    }
    else if (c < 0x20)
    {
      out.write("\\u00", 4);
      out.put(hex[c >> 4]);
      out.put(hex[c & 15]);
    }
    else
      out.put(static_cast<char>(c));
  }
  out.put('"');
}

jsonl_writer::jsonl_writer(std::filesystem::path const& path)
    : fd_(::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666))
{
  if (fd_ < 0)
  {
    int const error = errno;
    throw std::system_error(error, std::generic_category(), "could not create JSONL file " + path.string());
  }
}

jsonl_writer::~jsonl_writer()
{
  if (this->is_open()) ::close(fd_);
}

void jsonl_writer::append_record(std::string record)
{
  if (record.find_first_not_of(" \t") == std::string::npos || record.find_first_of("\r\n") != std::string::npos)
    throw std::invalid_argument("expected one nonempty line of JSON");
  record += '\n';
  std::string_view remaining(record);
  while (!remaining.empty())
  {
    auto const size = std::min<std::size_t>(remaining.size(), std::numeric_limits<ssize_t>::max());
    auto const written = ::write(fd_, remaining.data(), size);
    if (written < 0 && errno == EINTR) continue;
    if (written <= 0)
    {
      int const error = written == 0 ? EIO : errno;
      ::close(std::exchange(fd_, -1));
      throw std::system_error(error, std::generic_category(), "could not write JSONL record");
    }
    remaining.remove_prefix(static_cast<std::size_t>(written));
  }
}

void jsonl_writer::close()
{
  if (this->is_open() && ::close(std::exchange(fd_, -1)) < 0)
    throw std::system_error(errno, std::generic_category(), "could not close JSONL file");
}
} // namespace uni20::presentation
