# Common Infrastructure Examples

- `buildinfo_example.cpp` renders configured compiler, provider, feature, and
  environment metadata through the presentation layer.
- The native math examples cover `beta_example`, `digamma_example`,
  `dilog_example`, `expint_example`, `zeta_example`, `upper_gamma_example`,
  `airy_example`, `factorial_example`, `native_agm_example`,
  `native_reciprocal_math_example`, `native_compound_example` and
  `native_exponential_math_example`. See the [scalar math guides](../../docs/tensor/).
- With `UNI20_ENABLE_MPREAL=ON`, `mpreal_example`, `mpreal_exact_example`
  and `mpreal_utilities_example` show exact and finite arithmetic.
  `mpcomplex_example` covers the corresponding complex values.
  `tensor_precision_example` shows how [tensor precision](../../docs/tensor/mpreal.md#tensor-precision)
  governs element assignment, views and explicit conversion.
- With [MPLAPACK MPFR/MPC](../../docs/linalg/mplapack_mpfr.md),
  `mplapack_mpfr_example` solves a nearly singular complex system at 400 bits.
- `mpreal_elementary_example.cpp` compares cancellation-prone formulas with
  `expm1` and `log1p` using one generic function for `double` and `mpreal`, then
  shows exact rational results and an explicit-precision hyperbolic function.
  It requires `UNI20_ENABLE_MPREAL=ON` and exits normally.
- `mpreal_special_example.cpp` explains exact special-function values, log-Gamma
  signs, cancellation-safe extensions, pi-scaled argument reduction, compound
  result rounding and precision-aware constants. It requires MPFR and exits normally.
- `gtest_floating_eq_example.cpp` demonstrates real and complex ULP-aware
  GoogleTest assertions. It intentionally contains failing tests and should
  exit nonzero.
- `trace_example.cpp` exercises trace formatting, module channels, containers,
  and thread annotations, then intentionally terminates with `PANIC`.

See the [examples index](../), [Build Information](../../docs/development/build_information.md),
and [Trace Macros](../../docs/diagnostics/trace_macros.md).

## Inspecting stacktrace frames

`stacktrace_frame_probe` captures the same named call site on the application
thread and inside a oneTBB task. It prints every captured frame, youngest
first, including entries whose symbol or file is unknown. Line zero means that
the source line was unavailable. Run it with the build type and compiler flags
of the program you want to profile.

```sh
cmake -S . -B build-profile -DCMAKE_BUILD_TYPE=RelWithDebInfo -DUNI20_BUILD_EXAMPLES=ON
cmake --build build-profile --target stacktrace_frame_probe
./build-profile/examples/stacktrace_frame_probe
```

The application's marker is `frame_probe::stacktrace_probe_marker`. Look for its
frame index, then for `application_callsite` among the older frames. Compare the
rest of the two stacks to see which frames the runtime supplies below the call
site. This identifies a boundary in a capture that contains a recognizable
marker. Changing the call path, optimization, or symbol information can change
the recovered frames. A worker stack ends in its scheduler and thread entry
points. The thread that submitted the task has its own stack.

When C++23 stacktrace support is unavailable or disabled, the Linux and macOS
probe tries native `backtrace` with `dladdr`. The native report includes the
program counter, exported symbol, image path and image load address. It marks
when it reaches its 256-frame capture limit. Retain the matching executable
and debug symbols for source-line lookup. The probe reports when neither
capture method is available.

To check the application-thread capture using only the system C++23 toolchain
on macOS, compile the same file directly. Exporting symbols makes the marker
visible to the native lookup.

```sh
c++ -std=c++23 -O2 -g -Wl,-export_dynamic examples/common/stacktrace_frame_probe.cpp -o stacktrace_frame_probe
./stacktrace_frame_probe
```

On Linux use `-rdynamic` for exported symbols and append `-ldl` for the
native lookup. For a libstdc++ installation that supplies C++23 stacktrace
symbols in a separate library, append `-lstdc++exp`. When sharing a capture,
include the compiler and standard library, build type, and whether the binary
was stripped.
