# Uni20 Build Information

Uni20 records CMake build metadata in a generated C++ header. The same generated data backs the C++ API, the Python binding, and the terminal example.

## C++ API

Include `<uni20/buildinfo.hpp>` and query the current build:

```cpp
#include <uni20/buildinfo.hpp>

auto const info = uni20::build_info::current();
```

`current()` returns a lightweight view with string fields for the generator, build type, system, and compiler, plus two spans:

- `info.build_options`: `UNI20_*` cache options and dependency settings.
- `info.detected_environment`: detected `UNI20_DETECTED_*` entries.

Each entry has:

```cpp
std::string_view key;
std::string_view value;
std::string_view help;
```

## Loaded libraries

CMake records the dependencies it found during configuration. The loader can
choose a different file when a program starts. For example, a directory in
`LD_LIBRARY_PATH` can supply a newer compatible oneTBB. Compare the **Loaded
libraries** table in `xy_hotrg_example --build-info` with **Detected dependencies**.
The table gives the runtime name, version when available, and path for oneTBB,
BLAS, the CUDA runtime, cuBLAS, cuSOLVER and cuTENSOR when present. OpenBLAS
reports its full configuration string. BLIS and AOCL-BLAS report the version
string returned by `bli_info_get_version_str()` when the library providing
`dgemm_` exports that function.

A path of `(static)` means the provider is part of the program image. A static
archive can omit an unused version function. A path of `(unknown)` means the
loader could not identify the file.

To include this table and the corresponding [run metadata](../diagnostics/run_context_usage.md#timing-and-provenance),
link the executable with `uni20_loaded_libraries` and supply the collector on
the same program description used for both reports.

```cpp
#include <uni20/backend/loaded_libraries.hpp>

uni20::presentation::program_info program{
    .name = "my_solver",
    .loaded_libraries = uni20::backend::loaded_libraries};
```

The collector queries symbols already present in the program. It creates no
CUDA handles and needs no device. Programs that omit the callback keep the
build report and run record without library details.

## Python API

The Python binding exposes the same data as a dictionary:

```bash
export PYTHONPATH="$(pwd)/build/bindings/python:${PYTHONPATH}"
python3 -c "import pprint, uni20; pprint.pp(uni20.buildinfo())"
```

The dictionary has scalar fields such as `generator`, `build_type`, and `cxx_compiler_id`, plus `build_options` and `detected_environment` sub-dictionaries. Each sub-dictionary entry has a `value` field and, when available, a `help` field.

Use `buildinfo_pretty()` when a formatted string is more convenient than the raw dictionary:

```bash
python3 -c "import uni20; print(uni20.buildinfo_pretty())"
```

## Pretty-Print Example

Build and run the C++ example:

```bash
cmake --build build --target buildinfo_example
./build/examples/buildinfo_example
```

The example uses the common presentation layer for color, glyphs, display-cell width handling, and wrapping. It does not define build-info-specific environment variables. Existing general controls apply:

- `UNI20_GLYPHS`: selects `emoji`, `unicode`, or `ascii` semantic glyphs.
- `UNI20_CHARSET`: selects `utf8`, `escape`, or `replace` text rendering.
- `UNI20_COLOR`: selects `auto`, forced color, or disabled color.
- `NO_COLOR`: disables automatic ANSI color output when set to a non-empty value.
- `COLUMNS`: overrides destination-specific terminal width detection for wrapping when set to a positive integer.
- `UNI20_FALLBACK_TERMINAL_WIDTH`: CMake fallback for a terminal that cannot report its size (default 132). Files and pipes have no automatic width.
