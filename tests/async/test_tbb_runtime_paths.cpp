#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <link.h>
#include <uni20/backend/loaded_libraries.hpp>

namespace
{
struct Library
{
    std::filesystem::path expected;
    bool loaded = false;
};

using Libraries = std::array<Library, 2>;

int record_library(dl_phdr_info* info, std::size_t, void* data)
{
  std::error_code error;
  auto const path = std::filesystem::canonical(info->dlpi_name, error);
  if (!error)
    for (auto& library : *static_cast<Libraries*>(data))
      if (path == library.expected) library.loaded = true;
  return 0;
}
} // namespace

int main(int argc, char** argv)
{
  if (argc != 3) return 1;
  Libraries libraries{Library{std::filesystem::canonical(argv[1])}, Library{std::filesystem::canonical(argv[2])}};
  dl_iterate_phdr(record_library, &libraries);
  for (auto const& library : libraries)
    if (!library.loaded)
    {
      std::fprintf(stderr, "Expected %s to be loaded at startup\n", library.expected.c_str());
      return 1;
    }
  auto const reported = uni20::backend::loaded_libraries();
  auto const tbb = std::ranges::find(reported, "tbb", &uni20::presentation::loaded_library::id);
  if (tbb == reported.end() || tbb->version.empty() || !std::filesystem::equivalent(tbb->path, libraries[0].expected))
  {
    std::fprintf(stderr, "Loaded library report did not identify the mapped oneTBB at %s\n",
                 libraries[0].expected.c_str());
    return 1;
  }
  if (libraries[0].expected.parent_path() == libraries[1].expected.parent_path()) return 0;
  std::fprintf(stderr, "Loaded oneTBB libraries from different directories: %s and %s\n", libraries[0].expected.c_str(),
               libraries[1].expected.c_str());
  return 1;
}
