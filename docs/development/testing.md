# Testing uni20

This document describes how uni20 tests are configured, built, and run.

## Overview

uni20 testing uses:

- [Google Test](https://github.com/google/googletest) for C++ unit tests
- [CTest](https://cmake.org/cmake/help/latest/manual/ctest.1.html) for test discovery and execution
- CMake [`gtest_discover_tests`](https://cmake.org/cmake/help/latest/module/GoogleTest.html) for automatic registration

Tests live in `tests/` and are organized by module.

Scalar-generic numerical changes use the shared cases and evidence requirements
in [Numerical precision validation](numerical_testing.md). A type compiling or
an aggregate suite passing does not certify every operation at that precision.

Register tests for configured features and applicable supported combinations.
Keep known coverage gaps in the numerical coverage report, and fail when
expected support is missing. Reserve runtime skips for conditions such as
unavailable hardware topology; a fully configured build should otherwise run
all its registered tests.

## Integration checks before pushing

Changes to shared scalar traits, numeric limits, initialization, or other widely
included templates need complete builds and unfiltered CTest runs in the affected
CI configurations. Building only the new numerical tests can miss failures in
storage, formatting, CLI examples, and Python bindings that consume those same
headers. Keep examples, CLI, and bindings enabled wherever the corresponding CI
job enables them. A successful targeted run is useful during development but is
not a replacement for this integration check.

For cross-cutting scalar changes, cover the GCC Debug and Release configurations,
Clang Debug, and the optional MPLAPACK configuration when affected. Include the
arbitrary-precision family disabled and enabled, with and without MPLAPACK
kernels. The Clang job disables the optional float80 alias so that native
`long double` support is tested independently of that alias. Run an
unfiltered `cmake --build <build-dir>` before `ctest --test-dir <build-dir>
--output-on-failure`; test discovery after a partial build is not evidence that
the entire suite built. Record compiler/configuration details, actual failures,
and skip counts, and identify unavailable configurations explicitly. Do not claim
GPU, MPI, or macOS validation from a Linux CPU run.

## Host CMake integration tests

CTest label `cmake-host` selects eleven host integration tests covering parent
projects, CLI configuration, BLAS discovery, and developer targets. They also
carry the `cmake` label. Run them with `ctest -L '^cmake-host$'` in the build
directory. The project-ci policy excludes this label on `polaron-cuda129`
and `fracton-cuda129`. The `fracton-cuda135` profile and all CPU profiles retain it.

## Tests that need a GPU

CTest label `gpu` marks the tests that need a CUDA device. Configuring, building
and running every other test needs no GPU:

```bash
ctest --test-dir build --output-on-failure -LE '^gpu$'
ctest --test-dir build --output-on-failure -L '^gpu$'
```

Pass `GPU` to `add_test_module` for a test program that is only for the GPU. In
any other program, put `Cuda` in the suite or test name of a test that needs a
device, and it gets the label. Set `LABELS gpu` on tests added with `add_test`.

## Required CI checks on main

The `protect_main` ruleset requires three checks:

- `local-ci`, project-ci's aggregate commit status over its configured profiles;
- the GitHub Actions check `CI result`;
- `Validate Doxygen`, published by the separate Docs PR workflow.

Use bare job names such as `CI result` in the ruleset search. GitHub shows the
workflow name `CI` beside the job in the PR interface.

The Docs PR workflow runs for every pull request, including one stacked on
another PR's branch. The CI workflow runs only for pull requests based on
`main`.
Add each new CI job to the aggregate job's `needs` list so its failures reach
the required check. The [macOS job](#macos-ci-job) is the one exception. Give
each new build job the same `timeout-minutes` as the
others, 120. The wide-scalar jobs take longest and have 180, because a slow
GitHub runner can need more than two hours for them. Install packages with
`scripts/ci-apt-install.sh PACKAGE...` in a step limited to 25 minutes, as the
existing jobs and the documentation workflows do.

- **Each attempt has its own time limits:** two minutes for `apt-get update`
  and six minutes for the install.
- **A failed or stalled attempt is retried**, up to three attempts, after
  repairing any interrupted `dpkg` state. A stalled package mirror therefore
  costs a few minutes inside the running job instead of failing it.
- **The step limit** still ends a broken mirror long before GitHub's six-hour
  default.

Every PR targeting main starts the CI workflow. The build jobs skip a PR when
every changed path is a Markdown file anywhere in the repository, a root LaTeX
file, or a documentation page, bibliography, PDF, or illustration under
`docs/`. A README next to the code in `src/` or `examples/` therefore no longer
starts the builds. The Docs PR workflow still checks every page. A change to a
compiled root README snippet runs the builds. Any other change under
`.github/`, `cmake/`, `scripts/`, `src/`, `tests/`, or `examples/` runs them
too. Pushes to main and manual runs always run the full matrix.

CI runs the base branch's copy of the standalone classifier. Other CI
providers can extract the same script and call it against a working tree or
bare Git repository containing both commits.

```sh
python3 scripts/classify-change.py --repo "$repo" "$merge_base" "$head"
```

Only exit status zero with stdout `docs-only` permits skipping builds.
An empty diff selects `full`. Errors exit with status 2 and callers run full
CI. Add `--explain` to list the paths that require a build on standard error.

`CI result` runs after the path check and every build job. Successful and
skipped jobs pass the check. A failure or cancellation fails it.

A new push to a pull request cancels that pull request's previous CI run. Pushes
to `main` are never cancelled or replaced by a later push. Each merge commit
therefore gets a complete result of its own.

## macOS CI job

The job `macOS Release` builds and tests Uni20 on macOS. Every other CI job
runs on Ubuntu with libstdc++, so this is the job that finds code which
libstdc++ accepts and libc++ rejects.

| Setting | Value |
|---------|-------|
| Runner | `macos-26`: Apple silicon (arm64), 3 cores, 7 GB of memory |
| Compiler | Homebrew Clang 20 (`llvm@20`) with its libc++ headers |
| BLAS and LAPACK | OpenBLAS from Homebrew |
| Build type | Release |

- **When it runs:** on pushes to `main` and on manual runs of the CI workflow,
  not on pull requests. To test a branch on macOS before it is merged, start a
  manual run on it: `gh workflow run CI --ref BRANCH`.
- **Not a required check:** `CI result` does not list the job in `needs`. A
  failure marks the run on `main` as failed and blocks no pull request.
- **What it builds and tests:** the library, every example, including the model
  programs that need `UNI20_BUILD_CLI=ON`, and every test program. Then it runs
  the whole CTest suite.
- **What it leaves out:** `mpreal`, the binary128 family, MPLAPACK, the Python
  bindings, the benchmarks, the assembly dumps, the combined test program, CUDA
  and MPI. The float80 family is absent as well: `long double` has 64 bits on
  arm64. So is C++23 `<stacktrace>`, which libc++ 20 does not provide.
- **Memory:** the model sources compile one at a time
  (`UNI20_MODEL_COMPILE_JOBS=1`), everything else with two jobs.
- **Packages:** `brew install` takes the place of `scripts/ci-apt-install.sh`.
  Homebrew links neither `llvm@20` nor `openblas` into its default prefix, so
  the job sets `CC`, `CXX` and `CMAKE_PREFIX_PATH` in the environment. The
  nested builds of the CMake integration tests inherit them.
- **SDK path:** the job also sets `SDKROOT`. Homebrew's `clang++` reads the SDK
  path from a configuration file, and its `clang-scan-deps` does not. CMake
  runs `clang-scan-deps` on C++20 sources that it scans for modules, as some
  nested builds do. Without `SDKROOT` that scan does not find the system
  headers.

## Header self-containment

`Headers.FirstInclude` preprocesses each configured source header as the first
include in a separate translation unit. This catches a feature macro used
before its defining header, even when ordinary builds happen to include the
configuration earlier. The check uses the build's own include paths, definitions
and language mode, with undefined macros treated as errors. CUDA builds also
check CUDA-facing headers with the configured CUDA compiler.

Run `cmake --build build --target uni20_check_first_includes` or
`ctest --test-dir build -R '^Headers.FirstInclude$' --output-on-failure`.
Ninja and Makefile generators supply the compilation database. The manifest in
`build/tests/headers/headers-<config>.txt` lists the language of each probe
and the reason for each skipped header.

The GCC 16 standard-mdspan CI profile runs
`cmake --build build --target uni20_compile_first_includes` to catch incomplete
types, include cycles, and missing declarations. The target compiles each
eligible `.hpp` as host C++ and each `.cuh` as CUDA and prints the configuration
manifest. In a CUDA build the target also runs the preprocessing check, including
the CUDA compiler pass over CUDA-facing host headers. Other CI profiles run the
preprocessing check.

## README example check

With `UNI20_BUILD_TESTS=ON`, Python 3 is required to extract the README's marked
`product_step` definition and calls into generated includes. The
`uni20_docs_tests` target compiles those exact snippets with ordinary and async
matrices, then CTest checks both results against an independent exact fixture.
The optional combined test executable includes the same test.

The invisible `tested-snippet` HTML markers must immediately precede their
`cpp` fences, with optional blank lines. Missing, duplicated, empty, or malformed
blocks fail the build. Changes to the README or extraction script regenerate the
includes; compiler diagnostics point back to README source lines. Keep the
example code in the README rather than maintaining a copy in the test harness.

```sh
cmake --build build --target uni20_docs_tests
ctest --test-dir build --output-on-failure -R 'ReadmeExample|Documentation.SnippetExtraction'
```

The extraction script's regression tests also run in Docs PR CI through
`python3 -m unittest discover -s tests/docs -v`; compilation and execution of the
README example belong to the normal C++ build and test jobs.

## Sanitizer boundaries

For NVIDIA Compute Sanitizer, see
[Compute Sanitizer memcheck](../backends/cuda/buffers.md#compute-sanitizer-memcheck).
GoogleTest death tests stalled under Compute Sanitizer 2026.4.0 on Fracton, so
exclude them with `--gtest_filter`. For example, use `-CudaFatalTest.*` for
`uni20_linalg_cuda_tests`.

Use `-DUNI20_SANITIZE=address,undefined` to instrument Uni20. Commas and
semicolons are both accepted, including mixed lists. Quote semicolon-separated
arguments in a shell, for example `'-DUNI20_SANITIZE=address;undefined'`.
Compiler flags, dependency policies, and sanitizer test registration all use
the same normalized list.

An embedding application that supplies global `-fsanitize` flags must also set
this option to activate Uni20's dependency policy; the option alone does not
instrument parent-directory application targets.

MPFR-enabled test builds with GCC or Clang also compile the
`uni20_mpfr_ubsan_compile` object target with `-fsanitize=undefined`, including
when the rest of the build is not instrumented. It checks real and complex
provider dispatch without requiring a sanitizer runtime or running numerical
code. GCC with UBSan rejects constant-expression equality comparisons between
distinct externally declared functions; the scalar wrappers select operations
by template identity instead. The ordinary scalar tests check the resulting
exact and approximate numerical behavior. See the related
[GCC discussion of constexpr address comparisons and sanitizer null checks](https://gcc.gnu.org/pipermail/gcc-patches/2025-July/688787.html).

Uni20 excludes the compiled oneTBB scheduler (`TBB::tbb`) and its fetched NUMA
binding libraries from address, undefined-behavior and thread instrumentation.
TSan cannot observe the scheduler's handoff of affinity data to the binding
library when only the binding is instrumented. The instrumented resumable-task teardown in
oneTBB 2022.3 binds a reference through a null `thread_data` pointer. This boundary
predates that reproducer and does not claim that oneTBB has passed sanitizer validation.
The exclusion is private to the provider targets. Uni20, application code and
inline oneTBB code compiled in those consumers retain their checks.
Imported oneTBB libraries are left unchanged; their instrumentation is determined
by whoever built them.
For ASan/TSan builds, the fetched provider keeps its thread-backed resumable-task
implementation even without instrumentation, avoiding a switch to
`makecontext`/`swapcontext`, which ASan does not fully support.

With any `UNI20_SANITIZE` setting enabled, Uni20 builds the fetched scheduler
and its available NUMA binding libraries in a separate output directory.
For ASan, TSan, MSan and LSan, the scheduler loads those libraries without
glibc's `RTLD_DEEPBIND` so their calls use the sanitizer interceptors.
Uni20 omits `tbbmalloc` so ASan can track allocations made by oneTBB containers
and tasks through the system allocator. When staging a sanitizer installation,
use a prefix without a previous sibling `tbbmalloc`.

A prebuilt oneTBB cannot be recompiled. It loads its NUMA binding library with
`RTLD_DEEPBIND` unless the environment sets `TBB_ENABLE_SANITIZERS=1`, and ASan,
TSan and MSan end the process when a library is loaded with that flag. In ASan,
TSan, MSan and LSan builds that use a prebuilt oneTBB, CTest sets the variable
for tests run from the top of the build tree, and keeps a value that is already
set. Set it yourself to run a test or a program directly:

```sh
TBB_ENABLE_SANITIZERS=1 ./build/tests/async/uni20_async_tbb_tests
```

On Linux, GCC's standalone LeakSanitizer can hang when hwloc initializes its
plugins. When `UNI20_SANITIZE` includes `leak` without `address`, GCC builds
of fetched oneTBB disable automatic hwloc discovery and use a separate scheduler
directory. With automatic discovery disabled, oneTBB reports its single fallback
node unless a parent explicitly supplies an hwloc target or library. Stage the
standalone LSan runtime in a clean prefix to keep earlier bindings out of its
library search path.

`UNI20_DEBUG_DAG` deliberately retains `NodeInfo` metadata for process-lifetime
diagnostics. This is an accepted diagnostic allocation policy, not ownership of
the calculation's result payload. When leak-checking with DAG diagnostics
enabled, or MPFR caches on terminating provider threads, explicitly select
Uni20's test suppression policy:

```sh
DEBUGINFOD_URLS= \
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
LSAN_OPTIONS=suppressions=/path/to/uni20/tests/sanitizers/lsan.supp:print_suppressions=0 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  ctest --test-dir build --output-on-failure
```

The MPFR rules include its log-Gamma Bernoulli cache (`mpfr_bernoulli_cache`).
The subprocess policy tests compare retained-cache and local-cleanup runs,
then deliberately leak an owning log-Gamma result to verify that its storage
is still reported. These rules affect only opt-in leak checking, not runtime
cache lifetime or reclamation.

Remainder operations also retain temporary integers in MPFR's thread-local
pool. Their allocation frame, `mpfr_rem1`, is private and can be absent from
a stripped system library. Its exact suppression needs matching local debug
symbols. Prepare these **before** launching sanitizer tests, for example on
Ubuntu with its explicit debuginfod server:

```sh
python3 scripts/prepare-sanitizer-symbols.py \
  --library /usr/lib/x86_64-linux-gnu/libmpfr.so.6 \
  --output-dir build/sanitizer-symbols --symbolizer llvm-symbolizer-19 \
  --server https://debuginfod.ubuntu.com
export ASAN_SYMBOLIZER_PATH="$PWD/build/sanitizer-symbols/llvm-symbolizer"
```

Use the actual MPFR shared-library path selected by your build (recorded as
`UNI20_MPFR_LIBRARY` in `CMakeCache.txt`). Other distributions need their own
server or `--debug-file /path/to/libmpfr.debug`. The helper verifies the GNU
build ID and DWARF information, reuses a verified local file, and records its
SHA-256 in `symbols.json`. No server is consulted if a verified file is already
cached. Preparation fails explicitly for missing or mismatched symbols.
The generated wrapper supplies the local search path and disables remote
symbol lookup during tests; it does not change the library or global shell
configuration. The helper requires Python 3, `readelf` and `llvm-symbolizer`.

This wrapper supplies LLVM's symbolizer. GCC's sanitizer runtime can instead
use its built-in `libbacktrace`, which does not use LLVM's search directory.
For that configuration, install the matching distribution debug symbols in
the standard GNU build-ID/debuglink locations. An isolated check can also load
an unchanged copy of the shared library with its matching debuglink file in
an adjacent `.debug/` directory. Verify that the remainder allocation is named
in the report before relying on the suppression; setting the LLVM wrapper
alone does not establish that GCC can resolve the private frame.

`Sanitizers.MpfrCachePolicy` checks retained remainder pools, explicit cleanup,
the policy with only the remainder rule removed, and deliberately leaked
owning remainder results. A failed retained-pool check with an unnamed MPFR
frame means symbol preparation is incomplete; do not suppress all GMP, MPFR,
or owning scalar allocations to hide it.

Automated sanitizer runs should clear `DEBUGINFOD_URLS` in their test environment
so symbolization does not depend on remote debug-symbol downloads. A stalled
request can otherwise consume the test timeout while a sanitizer formats its
report. This preserves local symbolization and every sanitizer check; system
library stack traces may have less detail when their debug symbols are not
installed locally. Keep this policy in test commands or CI/preset environments,
not in the library or the user's global shell configuration. See
[LLVM's debuginfod options](https://llvm.org/docs/CommandGuide/llvm-symbolizer.html#cmdoption-llvm-symbolizer-debuginfod).

The file matches allocation stacks in `uni20/async/async_node.hpp`, the
debug-metadata header, or the qualified `uni20::async::NodeInfo::create<`
factory name. Reduced debug information can omit a frame's qualification or
source location. The factories retain a non-inlined allocation frame so that
the qualified symbol remains available even when GCC's built-in `libbacktrace`
omits the source location. Neither rule matches general Async constructors or
changes payload ownership.
`Sanitizers.DagMetadataPolicy` and `Sanitizers.DagMetadataSymbolPolicy` check
both factories with and without source-line information, and verify that
orphaned owned payloads and unrelated heap allocations still fail. Like any LSan
suppression, the rule can also hide allocations reachable from a suppressed
metadata object; these controls do not certify that all leaks are detectable.
Leak detection remains enabled; general Async allocation stacks are not suppressed.

The same file suppresses observed MPFR cache/pool allocations through the exact
C functions `mpfr_atan`, `mpfr_cos`, `mpfr_cache`, and `mpfr_exp_2` (the
exponential's internal evaluation path). These caches belong to
operating-system threads and can remain allocated after a provider thread
terminates. They are separate from the result storage owned by `mpreal`, which
is released by its destructor. See [MPFR's memory-handling contract](https://www.mpfr.org/mpfr-current/mpfr.html#Memory-Handling).
This is an opt-in test policy, not runtime cleanup or a claim that every MPFR
allocation is harmless. A function-based rule also excludes other internal
allocations with that function in their stack; do not broaden it to GMP,
`libmpfr`, or all `mpreal` allocations.

Keep the `^...$` anchors: LSan matches patterns against every symbolized stack
frame, and an unanchored `mpfr_atan` also matches the C++ wrapper
`mpreal_access::apply<&mpfr_atan>`. That wrapper allocates the owning result
*before* calling MPFR, so a substring rule could hide a real leaked payload.
Linux ASan/LSan builds with MPFR register `Sanitizers.MpfrCachePolicy`, which
compares retained trigonometric and exponential caches with explicit local
cleanup and verifies that leaked `atan`/`exp` result payloads and ordinary heap
allocations still fail. The isolated probe
disables LSan's TLS roots to expose cache allocations without depending on
worker scheduling or termination; ordinary application tests retain TLS roots.
Local symbolization must be available for these checks; set
`ASAN_SYMBOLIZER_PATH` to the matching `llvm-symbolizer` if it is not on `PATH`.
See [LLVM's suppression documentation](https://clang.llvm.org/docs/LeakSanitizer.html#suppressions).

Downstream applications should select this file from their pinned Uni20 source
instead of maintaining independent MPFR rules. Suppression statistics are quiet
so that successful CLI calls keep their usual stderr behavior; actual errors
still print and fail. This does not
change allocation or lifetime behavior in ordinary builds. For a complementary
leak check without retained diagnostic pointers, use `UNI20_DEBUG_DAG=OFF`.

Runtime reclamation is deferred. The async documentation records future options
for [diagnostic metadata](../async/task_registry_debug.md#diagnostic-memory-lifetime-and-deferred-reclamation-options)
and [MPFR caches](../async/tbb_execution_primer.md#mpfr-cache-lifetime-and-deferred-cleanup-options).
These proposals add no cleanup API.

## Test Layout

Current test modules include:

- `tests/async`
- `tests/backend`
- `tests/cli` (only when `UNI20_BUILD_CLI=ON`)
- `tests/common`
- `tests/cmake` (downstream configure, build, and execution regressions)
- `tests/core`
- `tests/docs` (compiled README example and Python documentation-tool tests)
- `tests/kernel`
- `tests/krylov`
- `tests/linalg`
- `tests/mdspan`
- `tests/models`
- `tests/numerics` (shared real/complex precision and backend matrix)
- `tests/sanitizers` (optional instrumentation and suppression probes)
- `tests/symmetry`
- `tests/tensor`
- `tests/python` (only when `UNI20_BUILD_PYTHON=ON`)

`tests/krylov` contains Uni20-native C++ matrix-free interface tests, native
solver tests, Matrix Market fixture checks, and optional MPLAPACK binary128
probes when `UNI20_ENABLE_FLOAT128=ON` and `UNI20_BACKEND_MPLAPACK=ON`.

## Configuration Options

Primary CMake options:

The `ON` defaults below apply to standalone builds. Tests, combined tests, and
Python bindings default to `OFF` when Uni20 is embedded in another project.

| Option | Default | Description |
|--------|---------|-------------|
| `UNI20_BUILD_TESTS` | `ON` | Build and register C++ tests |
| `UNI20_BUILD_COMBINED_TESTS` | `ON` | Build `tests/uni20_tests` combined test executable |
| `UNI20_BUILD_PYTHON` | `ON` | Also enable `tests/python` CTest entries |
| `UNI20_ENABLE_FLOAT80` | `AUTO` | Detect native 80-bit scalars; `ON` requires them, `OFF` omits them |
| `UNI20_ENABLE_FLOAT128` | `OFF` | Binary128 scalar family (`AUTO/ON/OFF`) |
| `UNI20_ENABLE_MPREAL` | `AUTO` | Detect GMP, MPFR and MPC for the arbitrary-precision scalar family; `ON` requires them, `OFF` omits it |
| `UNI20_BACKEND_MPLAPACK` | `OFF` | Enable MPLAPACK kernels for all enabled optional scalar families |

Example configure:

```bash
cmake -S . -B build -DUNI20_BUILD_TESTS=ON -DUNI20_BUILD_COMBINED_TESTS=ON
```

To disable tests:

```bash
cmake -S . -B build -DUNI20_BUILD_TESTS=OFF
```

To enable the optional MPLAPACK binary128 probes, configure MPLAPACK separately
and point Uni20 at the resulting CMake package. See
[MPLAPACK Binary128 Setup](../linalg/mplapack_binary128.md) for the full package
build and validation workflow:

```bash
cmake -S . -B build \
  -DUNI20_ENABLE_FLOAT128=ON -DUNI20_BACKEND_MPLAPACK=ON \
  -Dmplapack_DIR=/path/to/mplapack-build-binary128
```

## Building Tests

After configuration, build with:

```bash
cmake --build build -j
```

## Running Tests

List discovered tests:

```bash
ctest --test-dir build -N
```

Run all tests:

```bash
ctest --test-dir build --output-on-failure
```

Run only matching tests:

```bash
ctest --test-dir build --output-on-failure -R IterationPlan
```

You can also run binaries directly:

```bash
./build/tests/common/uni20_common_tests
./build/tests/uni20_tests --gtest_filter=TraitsTest.*
```

## Separate vs Combined Test Executables

uni20 supports both modes:

- Per-module executables like `uni20_common_tests`, `uni20_async_tests`
- Combined executable `uni20_tests`

When both modes are enabled, CTest registers the per-module executables discovered via `gtest_discover_tests(...)`. The combined `uni20_tests` binary is built for manual runs, but it is not registered with CTest by default.

## Initialization diagnostics

Owning tensors initialize stored numerical values to zero by default.
The explicit `uni20::uninitialized` tag requests values that must be written
before use; see [tensor construction](../tensor/creation_and_reshape.md#owning-tensor-initialization).
Diagnostic filling and memory-tool annotations apply to fresh uninitialized
allocations, including internal scratch buffers. Acquiring mutable access to an
existing tensor does not change its initialization state.

| Setting or tool | Behavior |
| --- | --- |
| `UNI20_FILL_UNINITIALIZED_SNAN=AUTO` (default) | Fill supported floating-point values, including both complex components, with signaling NaNs in `Debug` and `DebugOpt` |
| `UNI20_FILL_UNINITIALIZED_SNAN=ON` / `OFF` | Enable or disable that fill in every configuration, independently of `NDEBUG` |
| Clang `UNI20_SANITIZE=memory` | Track undefined host values with MemorySanitizer; annotations follow the active translation unit's instrumentation |
| `UNI20_ENABLE_VALGRIND=ON` (default `OFF`) | Compile Memcheck annotations; requires `valgrind/memcheck.h`, and works with GCC or Clang |
| GCC/Clang address, undefined-behavior, or thread sanitizers | Complement these checks; they do not track general uninitialized numerical values |

Signaling NaNs help numerical failures become visible but do not guarantee a
trap. Uni20 does not change the process's floating-point exception settings.
Unsupported scalar types receive no invented NaN representation. Nontrivial
objects retain their required construction and destruction; diagnostic poisoning
does not invalidate their bookkeeping.

Host memory-tool annotations mark fresh values undefined **after** the optional
sNaN fill. Consequently, writing a diagnostic bit pattern does not conceal a
missing write from MSan or Memcheck. Instrumented assignments define the bytes
they write, and copies preserve the source's definedness. These tools detect
use of undefined values, not redundant zero initialization before a complete
overwrite.

For a GCC or Clang Memcheck build, for example:

```bash
cmake -S . -B build_codex/memcheck -DCMAKE_BUILD_TYPE=Debug \
  -DUNI20_ENABLE_VALGRIND=ON
cmake --build build_codex/memcheck --target uni20_common_tests uni20_initialization_diagnostic_probe
ctest --test-dir build_codex/memcheck --output-on-failure -R '^InitializationDiagnostic\.'
valgrind --error-exitcode=97 build_codex/memcheck/tests/common/uni20_common_tests \
  --gtest_filter='Initialization.*'
```

The subprocess tests distinguish complete initialization, a missing write, and
copying an undefined value. The latter two succeed as tests only when the tool
reports the expected error. They register automatically when the corresponding
tool configuration is enabled; Memcheck tests also require the `valgrind`
executable. Run MSan and Memcheck configurations separately.

For Clang MSan, set `UNI20_SANITIZE=memory` in a separate build. Origin tracking
can be enabled with `-fsanitize-memory-track-origins=2`. MSan requires compatible
instrumentation of dependencies or precise annotations at external boundaries;
an ordinary uninstrumented BLAS/LAPACK or C++ library is not a fully supported
MSan execution environment. This initial integration verifies the allocation
and copy hooks with small subprocess tests. It does not yet annotate all
BLAS/LAPACK or device-transfer boundaries. See the
[MSan requirements](https://clang.llvm.org/docs/MemorySanitizer.html#handling-external-code)
and [Memcheck client requests](https://valgrind.org/docs/manual/mc-manual.html#mc-manual.clientreqs).

For CUDA, run Compute Sanitizer's `initcheck` on a build configured with
`UNI20_FILL_UNINITIALIZED_SNAN=OFF`. A GPU diagnostic fill is itself a write,
so leaving it enabled would hide missing initialization from `initcheck`.
Host MSan and Memcheck annotations do not track GPU loads and stores. See
[CUDA buffer initialization](../backends/cuda/buffers.md) and the
[initcheck documentation](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#initcheck-tool).

The `CMakeSubproject.initialization_*` tests check configuration propagation, including
Ninja Multi-Config, explicit overrides, and deliberate disagreement with
`NDEBUG`.

## Adding New Tests

### CMake integration tests

CI runs the GCC Debug build with CMake 3.28.3 and the Clang Debug build with a
current CMake 4.x release. This covers the supported minimum and newer imported
target policies explicitly, independently of the runner's preinstalled tools.

Run `ctest --test-dir build --output-on-failure -R '^CMakeSubproject\.'` to
configure, build, and execute small parent projects using `add_subdirectory`
and FetchContent. The consumers deliberately request C++17, own common helper
target names, and check that Uni20 preserves their settings. Their linked
Uni20 targets must supply C++23, generated headers, and transitive libraries.
The parent enables C++ module scanning; Uni20 disables it only for its own
targets and preserves the parent's setting.
Embedded LTO defaults to off, so the parent can link Uni20 without enabling IPO
on its own targets. The optimized Ninja Multi-Config consumer checks this with
the outer build's compiler, including Clang's bitcode-sensitive archive linkage.
Small IPO fixtures build and run a static library and its executable with
automatic IPO enabled, disabled, unsupported, or inherited from a parent. They
check that Debug skips the probe, that directory defaults do not alter earlier
dependencies or parent targets, and that all four optimized configurations work
with Ninja Multi-Config.
Additional checks cover parent-owned package hints and shared dependency
options. ABI contract checks accept matching 4/8-byte declarations and reject
missing, ambiguous, invalid, and conflicting declarations for existing BLAS and
LAPACK targets. An embedded consumer reuses real parent LP64 targets, calls BLAS
and LAPACK, and verifies that the provider targets remain unchanged; another
checks ABI rejection before Uni20 changes its local discovery hints.
Synthetic imported targets additionally check reuse with package discovery
disabled, both with and without the BLAS backend. They deliberately supply
unrelated package variables to detect accidental reuse of stale link flags or
vendor metadata. A dependency export containing multiple include directories
inside a generator expression checks that warning handling preserves valid
install exports, as required by fetched MPLAPACK.
A small fetched dependency also checks an actual default build: linked libraries
must build and run, and a warning-producing dependency header must compile in
the consumer under `-Werror`. An unrelated dependency target is excluded by
default and included with `UNI20_BUILD_EXTERNAL_TESTS=ON`.
A dependency-argument check requires a specific diagnostic for omitted or empty
`TARGET` arguments before the helper can perform package discovery.
An existing-target check gives Uni20 targets that a parent created with an older,
a newer, or no recorded version. It requires configure-time rejection of the
older ones, including CLI11 and a case where Uni20's own package hint names a
newer installation. The version reported must be the parent's, or none when
the parent's target has no recorded version. With `UNI20_USE_SYSTEM_<NAME>=OFF`,
the parent's target must still be linked rather than fetched again.
Vendor-detection checks cover imported configuration mappings, fallback
locations, and import libraries, using CMake's resolved locations as an
independent oracle. The configuration-only vendor fixture models a Windows
target system to exercise independent DLL/import-library fallbacks on every
host without requiring a Windows compiler or runtime. On CMake 4.2 or newer,
both `CMP0200` modes are tested with the detector defined under the opposite
policy, ensuring that the imported target's saved policy governs resolution.
A separate package-hint check resolves private packages in
a fresh child configure through the same arguments used by the consumers.
On Unix with a Python interpreter, recording stand-ins execute the
documentation and formatting target commands and validate their arguments
without rewriting the source checkout. When Python bindings are enabled in the
outer build, an embedded consumer builds the extension and runs its Python
tests from the parent build root. It reuses installed GoogleTest and nanobind
packages or fetched sources according to the outer build's dependency policy;
when GoogleTest is fetched, it also checks requested GoogleMock population.
When the outer build uses an
installed MPLAPACK package, the consumers also compile and execute binary128
arithmetic and a BLAS call. Fetched MPLAPACK builds use ordinary precision in
these nested checks to avoid repeatedly compiling the full provider;
the main test suite covers their binary128 operations.

These tests reuse the outer build's dependency source locations or package
paths and generator platform, toolset, and instance settings, with separate
build directories under `tests/cmake`. The consumer retains `ConsumerSpecial`
and generates the standard configurations, `DebugOpt`, and any requested custom
configuration. Ninja builds additionally exercise a real Ninja Multi-Config
consumer in `RelWithDebInfo`. The Python package hints and disconnected-fetch
policy are forwarded so an offline outer build does not silently require
downloads in its nested consumers. These tests register
directly with CTest because they test CMake integration rather than C++ units.

### C++ unit tests

1. Add the source file in the appropriate `tests/<module>/` directory.
2. Add it to that module’s `tests/<module>/CMakeLists.txt` via `add_test_module(...)`.

Example:

```cmake
add_test_module(mdspan
  SOURCES
    test_concepts.cpp
    test_iteration_plan.cpp
    test_transform_view.cpp
    test_new_case.cpp
  LIBS
    uni20_mdspan
)
```

### Time limits

A time limit in a test only stops a hang. CI hosts are often busy, and a test
can then take many times longer than usual. Give a wait inside a test at least
one minute, and a child process or a CTest `TIMEOUT` several minutes. Without
its own `TIMEOUT`, a test gets the limit passed to `ctest`, which is 600 seconds
in most Project CI profiles. Short waits are correct only where the test expects
the wait to time out.

## Numerical Comparisons

Choose the comparison from the numerical contract being tested:

| Intent | Preferred check |
| --- | --- |
| Exact integer, enum, shape, pointer, or state equality | `EXPECT_EQ` / `ASSERT_EQ` |
| Direct floating or complex scalar result, where a small ULP difference is the expected rounding uncertainty | `EXPECT_FLOATING_EQ` / `ASSERT_FLOATING_EQ` from `<uni20/common/gtest.hpp>` |
| Residual, reconstruction error, orthogonality defect, or cancellation result expected near zero | An explicit absolute or scale-aware error bound |
| Iterative algorithm, eigensolver, matrix function, or transcendental result | A tolerance derived from precision, problem scale, and algorithmic error |

`EXPECT_FLOATING_EQ` supports Uni20's native float32/64/80/128 real types,
the corresponding `uni20::complex<T>` types, and optional `mpreal`.
MPFR operands follow the [runtime-precision assertion contract](numerical_testing.md#choosing-a-numerical-assertion);
`complex<mpreal>` is not yet supported. Prefer it for
scalar-generic or complex tests, and over separate real/imaginary `EXPECT_NEAR`
checks or casting an extension scalar to `double`. GoogleTest's
`EXPECT_FLOAT_EQ` and `EXPECT_DOUBLE_EQ` have similar ULP semantics for tests
that are intentionally fixed to those built-in types.

Do not use ULP distance mechanically:

- Comparing a cancellation residual with exact zero can report a very large ULP
  distance even when the residual is numerically excellent.
- Reconstruction and orthogonality checks should measure a norm or component
  error against a scale-aware tolerance.
- Iterative and decomposition algorithms can accumulate more than a fixed
  number of ULPs while still satisfying their mathematical accuracy contract.

See [Trace Macros](../diagnostics/trace_macros.md#googletest-integration) for
the assertion syntax and supported scalar types.

## Internals

`cmake/Uni20TestHelpers.cmake` defines `add_test_module(...)`, creates per-module test executables, and accumulates sources/libs for the optional combined executable.

## GCC internal errors when compiling Uni20 sources

GCC's garbage collector frees memory that the compiler still uses while it
compiles some Uni20 sources.

| GCC | Status |
| --- | --- |
| 13.3, 13.4, 13.5, 14.2 | Have the defect. Ubuntu 24.04 ships 13.3 and 14.2. The 13 branch was never fixed. |
| 14.3, 15.1, 15.2, 16 | Good: no failure under sixty collection schedules each. 14.3 is the lowest good version. |

The failure takes one of two forms:

- an internal compiler error while compiling, reported "during IPA pass: modref",
  as a segmentation fault or as `tree code ... is not supported in LTO streams`;
- a clean compile followed by an internal compiler error at link time,
  `in lto_tag_to_tree_code, at lto-streamer.h`, because the object's LTO section
  cannot be read back.

Whether a build fails depends on when the collector runs, and so on details as
remote as the length of the build path. A tree that builds in one directory can
fail in another. The failure also moves from file to file with the build
configuration: it has appeared in `tests/linalg/test_cuda_transform.cpp` and in
`tests/linalg/test_cuda_reference_ops.cpp`. No optimization option removes it,
and splitting a file only moves it.

`cmake/Uni20GccCollector.cmake` therefore switches the collector off for all of
Uni20's own C++ sources when the compiler is a GCC older than 14.3. It adds
`--param=ggc-min-heapsize=67108864`. The parameter does not affect code
generation. The compiler uses more memory for large sources: about a third more
for `tests/linalg/test_cuda_transform.cpp`. CUDA sources go through `nvcc` and
are not covered; the defect has not been seen there. The version condition makes
the remedy lapse on its own, and the module can be removed when Uni20 no longer
supports a GCC older than 14.3.

The programs in `examples/models` and `tests/models` need the most memory by far.
With the collector off, `xy_hotrg_example.cpp` takes about 12 GiB in a Debug build
with binary128 kernels (9 GiB with it on), and others take 6 to 9 GiB. Two of them
exceed the 16 GB of a GitHub runner. On a host with little memory, configure with
`-DUNI20_MODEL_COMPILE_JOBS=1 -DUNI20_BUILD_COMBINED_TESTS=OFF`. Ninja then compiles
these sources one at a time and builds everything else in parallel as before. The
combined test program compiles the model tests a second time without the limit. The
GitHub job for wide scalars uses both options. The default is no limit.

Code outside Uni20's build is not covered. A program that includes Uni20 headers
and shows one of these errors with an affected GCC needs the same parameter.

To check an object, read every function body back. A corrupt object reports the
link-time error in about a second:

```bash
lto-dump-13 -gimple-stats path/to/file.cpp.o
```

Use the `lto-dump` of the compiler that built the object. The measurements are
in [issue 469](https://github.com/Uni20-dev/uni20/issues/469).

## Linux crash handler slowdown (Apport)

uni20 includes many GoogleTest death tests (`EXPECT_DEATH`/`ASSERT_DEATH`) that intentionally call `std::abort()` to verify contract failures.

The configuration of some Linux systems may interpret these as system crashes which are directed to Apport, via the `kernel.core_pattern` sysctl knob. When this is enabled, each death test crash can launch an Apport Python helper. With many death tests, this can dramatically slow down the total test time.

Check current setting:

```bash
cat /proc/sys/kernel/core_pattern
```

For development and CI environments focused on fast death-test runs, prefer:

```bash
sudo sysctl -w kernel.core_pattern=core
```

To persist this setting you could use

```bash
echo "kernel.core_pattern=core" | sudo tee /etc/sysctl.d/99-local-core-pattern.conf
sudo sysctl --system
```
or disable the `apport` service.
