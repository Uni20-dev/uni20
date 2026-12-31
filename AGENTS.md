# Uni20 Contributor Guide

> This document defines the reproducible environment, coding rules, and documentation standards for Uni20.
> It serves both human developers and automated agents (e.g., Codex, Copilot Workspace, ChatGPT Code Interpreter).
> **In a fresh hosted container, agents run the “Environment Setup” section before running CMake.**
> On an existing development machine, use the installed toolchain instead.

---

## 1. Environment Setup (fresh hosted containers)

Run this block only in a fresh hosted container that lacks the toolchain, such as a
cloud agent sandbox or a CI image. Typical developer and user installs have no root
or `apt` access. On those machines use the compilers and libraries already installed,
with the checkout's local configuration (for example `.codex/instructions.local.md`),
and let CMake fetch any missing optional dependencies.

```bash
sudo apt-get update -y && \
sudo apt-get install -y \
    cmake ninja-build g++ \
    libopenblas-dev liblapack-dev libbenchmark-dev libgtest-dev
```

**Notes for hosted environments:**

* Do **not** modify `CMakeLists.txt` to bypass dependency detection.
* If BLAS/LAPACK detection fails, re-run the install step above.
* Uni20 requires CMake 3.28 or newer. Ubuntu 24.04's CMake 3.28.3 meets
  this minimum, including the CUDA C++20 configuration requirements.
* Uni20 requires oneTBB 2022.3 or newer. CMake fetches the pinned oneTBB
  source when no compatible system installation is available. Ubuntu 24.04's
  `libtbb-dev` 2021.11 package is below the supported minimum.
* Uni20 requires fmt 11.1 or newer. CMake fetches the pinned fmt source when no
  compatible system installation is available. Ubuntu 24.04's `libfmt-dev`
  9.1 package is below the supported minimum.
* Hosted agents should run this block before their first build in a fresh container.

**Optional packages**

These packages are automatically fetched from GitHub if they are not detected.
```
sudo apt-get install -y libbenchmark-dev libgtest-dev
```

Install `libtbb-dev` only when the distribution provides oneTBB 2022.3 or
newer, and install `libfmt-dev` only when it provides fmt 11.1 or newer. In
network-restricted environments, provide compatible package directories or
pre-populate the CMake FetchContent sources instead.

---

## 2. General Expectations

* Keep commits focused, small, and logically scoped.
* Update documentation in `docs/` or `README.md` whenever APIs change.
* Add or update unit tests for new functionality.
* Commit messages should clearly describe what changed and why.
* Always run the tests, unless explicitly instructed otherwise.

### 2.1 Development-Stage API Design

* Uni20 is still in active design. Unless the user explicitly asks for
  compatibility with a released interface, prefer the clearest correct design
  over preserving existing development names, aliases, or field layouts.
* Do not add compatibility shims, duplicate legacy fields, or vague transitional
  names solely because current in-tree development code used them. Rename the
  call sites, examples, tests, and docs in the same scoped change.
* Avoid framing unfinished in-tree paths as "production" versus "prototype"
  unless the repository already defines that boundary. Name the exact algorithm,
  backend, or execution path instead.
* If a better API shape becomes clear while implementing a feature, choose that
  shape and update the nearby guidance/tests rather than layering a compatibility
  wrapper around the older design.

### 2.2 Agent-Assisted Development

* Interactive maintainer-agent development is the default workflow. A maintainer
  decision made during the working session is sufficient authority to proceed;
  a separate issue, worktree, or work log is not required unless requested.
* When semantics remain unresolved, present the alternatives and obtain a
  maintainer decision before encoding one. Do not treat current code as the
  intended contract merely because it is implemented.
* Keep durable decisions in canonical subsystem documentation. Keep verification
  in the commit or pull-request summary, and do not commit raw transcripts or
  temporary agent working notes.
* Use independent review in proportion to numerical, ownership, concurrency,
  symmetry, backend, and architectural risk. Deterministic evidence remains the
  primary verification mechanism.
* Review findings must demonstrate a reachable execution using inputs permitted
  by the documented API and subsystem invariants. The extrema of an underlying
  integer carrier are not automatically valid tensor dimensions, allocation or
  workspace sizes, strides, or model quantum numbers. Treat counterexamples
  which require physically unconstructible storage, model-invalid metadata, or
  violation of an established precondition as contract questions rather than
  correctness defects. Do not add hot-path checks solely to defend against such
  states.
* This reachability rule does not excuse overflow in parsers of user input,
  provider integer lowering, allocation planning, or arithmetic reached by
  ordinary valid inputs. A credible overflow finding should identify the exact
  operation and explain why earlier validation does not reject its operands.
* Serialized data and data received over MPI are trusted. Do not validate their
  contents on load or receive: a malformed file is a bug in the code that wrote
  it.
* Place permanent runtime checks at the boundary where an invariant is
  established or user input enters. If failure of a downstream check
  necessarily implies that an earlier established invariant has already been
  violated, prefer fixing or validating that earlier boundary; use downstream
  checks only when they provide justified invariant diagnostics, not as new
  normal-operation failure modes.
* Keep a cheap runtime check in every build, including one on a level 1
  operation. Use `DEBUG_CHECK` or `DEBUG_PRECONDITION` for a check that shows up
  in a profile, or for an internal invariant that only a bug in Uni20 can break.
  This is a tradeoff to judge case by case.
* Do not repeat a check that the provider makes, such as leading dimensions.
  Check that operand shapes agree, in every build: BLAS receives one set of
  sizes and cannot detect a mismatch.
* Use `ERROR_IF` for user input that must become a Python exception, and
  `CHECK`, `PRECONDITION` or their Debug forms for C++ misuse. Debug forms do not
  evaluate their condition in Release, so never put required work inside one.
* The review bot merges `main` into a pull request branch that is behind before
  it reviews a new head. Fetch and fast-forward a local pull request branch
  before pushing to it, and never force-push over the bot's merge commit. See
  `docs/development/labels.md`.
* See `docs/development/agent_assisted_development.md` and
  `docs/development/code_review.md` for the current workflow and review
  guidance.

### 2.3 Platform Scope

* Linux is the primary platform. Windows users should use the Linux build
  through WSL.
* macOS CPU portability is an intended target and is in scope for reviews,
  subject to Uni20's C++23 and compiler/library requirements. Distinguish
  intended portability from configurations actually verified by tests.
* Native Windows support is out of scope. Unless explicitly requested, do not
  raise findings or add work solely for MSVC, the Windows CRT, Win32 APIs, or
  native Windows build tooling. Issues that also affect Linux or macOS remain
  actionable.
* Existing Windows-specific branches, upstream dependency support, or synthetic
  Windows test fixtures do not imply a native Windows support commitment.

---

## 3. Core Development Rules

### 3.1 C++ Standard

* Uni20 requires **C++23**.
* Supported compiler floors are **GCC 13** and upstream **Clang 19**. Clang 18
  is not supported because its C++20 alias-template CTAD implementation is
  incomplete for Uni20's tensor aliases.
* Use `int const& x` style — `const` follows the type.
* When calling member functions from within other members, use `this->foo()` to clarify scope.
* Use trailing underscores (`_`) on private member variables, except for simple aggregates.
* Use C++20 designated initializers for aggregate configuration objects when
  they improve readability. For aggregate config structs intended for
  designated initialization, give every optional/defaulted field an explicit
  default member initializer (`= ...` or `= {}`). Treat fields without explicit
  defaults as required. In C++ aggregate list-initialization, omitted
  non-reference members are already initialized from `{}` when no default member
  initializer exists, so `-Wmissing-field-initializers` is a style/API signal
  rather than an uninitialized-memory warning: a warning should mean either a
  required field was omitted or the aggregate should spell out its default.
* Use `constexpr`, `consteval`, and concepts from C++23 wherever they simplify code or improve correctness.
* Put kernel type eligibility in `kernel_accepts_types`. Keep dispatch-level
  `try_kernel` parameters unconstrained except where C++ overload resolution
  needs a distinction, and annotate that distinction with `// Overload resolution:`
  and its reason. Keep constraints on any lower-level helper whose callability
  the probe uses. See [kernel dispatch](docs/architecture/kernel_dispatch.md#expressing-the-accepted-type-domain).
* Use Uni20’s `mdspan`, layout and extents names. CMake selects the extents
  implementation for the whole build.
* Uni20 uses square brackets `[]` for multi-dimensional indexing of tensors. This may mean adding brackets when code like `[a,b]` is used in a macro invocation, especially in TRACE and gtest macros.
* Spell complex scalar types as `uni20::complex<T>` in Uni20 code, tests,
  examples, and docs. Native real types retain `std::complex<T>` identity;
  `complex<mpreal>` selects the MPC-backed owning scalar when enabled. Deduce
  generic complex value types directly through `Complex C`, since the selecting
  alias is not a deduction surface. Direct `std::complex<T>` spellings should
  be limited to the native alias definition, explicit alias tests/docs, or
  narrow external interop boundaries. Internal standard-family adapters may
  use `detail::standard_complex<T>` where real-type deduction is required.
* Use `uni20::numeric_limits<T>` in scalar-generic Uni20 algorithms. It
  delegates to `std::numeric_limits<T>` for ordinary arithmetic types and is the
  project customization point for extension or library scalar types with
  missing/incomplete standard-library limits.
  Precision-dependent queries are functions: use `digits(value)`/`epsilon(value)`
  or pass `precision_of(value)`. Fixed types also provide `constexpr` no-argument
  queries such as `digits()`. Explicit operation precision must match fixed
  result types; see `docs/tensor/scalar_policy.md#generic-precision`.
* Use `uni20::math` from `core/math.hpp` for scalar-generic host math where the
  operation is provided, and `uni20::isfinite` for finite-value classification.
  Keep scalar-specific ADL overloads in their scalar layer; do not duplicate
  subsystem-private `adl_*` wrappers. See `docs/tensor/scalar_math_design.md`.

---

### 3.2 Coroutine Safety

**Rule:**
Lambdas that define async coroutines **must not have capture lists and must be defined static.**

```cpp
// ❌ Wrong
auto f = [x]() -> AsyncTask { foo(x); co_return; };

// ✅ Correct
auto f = [](int x) static -> AsyncTask { foo(x); co_return; };
```

**Why:**
Async coroutine lambdas are lambdas that return anything derived from `BasicAsyncTask`
(so `AsyncTask`, `CudaTask`, etc). This is a wrapper for a `coroutine_handle`, and
that coroutine handle has a lifetime that is distinct from the lambda itself. Captured
values are stored inside the lambda closure object, and hence go out of scope as soon
as the lambda variable is destroyed. They are not copied onto the coroutine stack frame.
If the lifetime if the coroutine is longer than the lifetime of the lambda,
then any use of the captured variable inside the coroutine will be referring to something that no longer
exists (a dangling reference). Passing values explicitly puts them into the coroutine frame ensures safety
and reproducible async semantics. This is ensured by making the lambda `operator()`` function `static`,
using the C++23 `static` lambda modifier.

> **Agents must enforce:** no coroutine lambda that is passed into the scheduler may have a capture list. To ensure this, always use the `static` modifier on the lambda function.
> Use the codebase formatting convention `static -> AsyncTask` for coroutine lambdas.

The same considerations apply to function objects that return coroutine handles, where it is clear that the function object
cannot contain state that might have a shorter lifetime than the coroutine itself.

---

### 3.3 Asynchronous Execution Model

* `Async<T>` is the canonical async value wrapper.
* Task schedulers (`DebugScheduler`, `TbbScheduler`, etc.) manage task lifetimes.
* **Do not** use raw `std::thread` or manual synchronization primitives.
* The cuTensorNet adapter may give each handle a dedicated thread because
  cuTensorNet requires calls on the thread that created the handle. Callers
  may use a mutex and condition variable to hand off a provider call and
  wait for its result. The owner thread runs only provider calls. Scheduling,
  task lifetimes and dependencies remain the scheduler's responsibility. See the
  [cuTensorNet handle lifecycle](docs/backends/cuda/cutensornet.md).
* In oneTBB contexts, use **application thread** for a thread created by the
  application and **worker thread** for a thread managed by oneTBB. Use
  **host thread** only for host/device distinctions. Mention oneTBB's
  **external thread** or legacy **master thread** terminology only when
  translating upstream documentation.

**Why:**
Schedulers coordinate task causality and epoch ordering.
Direct threading bypasses dependency tracking, leading to data races or missed wakeups.

---

### 3.4 Thread Safety

* Access to shared state must go through `EpochQueue`, `ReadBuffer`, or `WriteBuffer`.
* Mutations must be atomic or mutex-protected.

**Why:**
These primitives enforce *causal consistency*: all reads and writes occur in dependency order, ensuring determinism across async tasks.

---

### 3.5 Symmetry and Block-Sparse Tensor Invariants

* Quantum-number metadata is part of the tensor type semantics. Do **not** drop
  `LocalSpace`, `BlockSpace`, `QNum`, or leg-orientation metadata when moving
  between MPS, MPO, environment, SVD, TensorContraction, CUDA, or MPI layers.
* Symmetry-aware MPS/MPO/DMRG code must preserve explicit block structure. Do
  **not** silently flatten a block-sparse tensor into one dense matrix unless
  the API name and documentation make the conversion explicit, for example a
  debug/reference helper named `to_dense_reference`, `materialize_dense_debug`,
  or similar.
* There is no dense fallback for a symmetry-typed path. A dense calculation is
  a distinct no-symmetry model/path, for example the dense Heisenberg executable
  whose local states both carry the identity charge, or an explicit conversion
  that changes the symmetry group and exits the U(1) path.
* Dense debug/reference projections may exist only as terminal diagnostics:
  they must be explicitly named, documented as leaving the symmetry-aware
  execution path, and must not feed back into U(1) MPS/MPO/DMRG state.
  Production U(1) DMRG paths must reject unsupported block-sparse operations
  rather than silently using a symmetry-erasing dense implementation.
* Every block-sparse operation must validate and/or construct blocks through
  the applicable selection rule. For the MPSKit site orientation
  `(left bond, physical) ← right bond`, a U(1) block obeys
  `q_left + q_physical = q_right`. Local operator coefficients use
  `q_bra = q_ket + q_operator`. An MPO site
  `(left auxiliary, bra) ← (ket, right auxiliary)` obeys
  `q_left_aux + q_bra = q_ket + q_right_aux`.
* TensorContraction worklists generated from symmetry-aware tensors must carry
  logical block keys and placement metadata. If a temporary dense bridge is
  still required, isolate it behind an explicitly named adapter and add tests
  proving that quantum-number sector information is preserved at the adapter
  boundary.
* Agents must treat loss of symmetry metadata as a correctness bug, not an
  optimization tradeoff. If maintaining symmetry metadata is impossible for a
  requested change, stop and report the limitation instead of adding an
  implicit dense path.

**Why:**
Symmetry sectors define which tensor blocks exist and which contractions are
legal. Losing that metadata changes the mathematical problem, hides invalid
states, and prevents the CUDA/MPI block distribution strategy needed for large
DMRG calculations.

---

### 3.6 Mdspan Accessor Semantics

* Do not infer direct memory readability or writeability from
  `data_handle_type` alone. A pointer-shaped data handle only identifies a
  storage handle; the mdspan accessor defines the value semantics of
  `access(...)`.
* A Uni20 accessor that presents a read-only semantic view must declare a const
  `element_type`, even when `access(...)` returns a calculated value rather than
  a reference. Do not encode read-only behavior only in the handle type or
  `reference` alias. `MutableMdspanLike` uses const `element_type` together with
  indexed assignment validity to reject ordinary mutation. An opaque
  device-memory accessor without assignable element semantics does not model
  `MutableMdspanLike` or `MutableMdspecLike`; resolve it to an accessor with
  the required reference semantics before mutation.
* A tensor view's const interface must resolve an mdspan with const
  `element_type`. Mutable access belongs on the non-const `mdspan()` overload;
  shallow-const descriptors must not make `TensorView const&` writable.
* Direct provider calls such as BLAS/LAPACK may bypass the accessor and read the
  storage through raw pointers only when the accessor is known to be
  `uni20::default_accessor<T>` or when the wrapper understands and
  lowers the accessor semantics, for example Uni20's conjugating accessor into a
  BLAS transpose/conjugation flag.
* Treat custom accessors, transform accessors, scaling accessors, zip accessors,
  and other proxy accessors as semantic views that require explicit lowering,
  materialization, or a generic elementwise path. A pointer data handle does not
  make them BLAS-addressable.
* Mark Uni20-owned mapping, accessor, proxy-reference, generator, and tensor
  transform execution surfaces with `UNI20_HOST_DEVICE`. Stored function
  objects invoked through CUDA-accessible accessors must annotate the invoked
  call operator the same way. Do not add a separate function- or mapping-domain
  trait: an actual CUDA compilation probe is the check for device-callability.
* Keep device-callability separate from memory-domain semantics.
  `enable_accessor_in_domain` states where an acquired handle may be evaluated;
  `UNI20_HOST_DEVICE` only makes the execution code available to both
  compilers. A device-callable accessor still needs an explicit precompiled
  backend lowering or a sufficiently general execution plan.
* Uni20's lazy conjugation follows the C++26 `std::linalg::conjugated_accessor`
  model from WG21 P3050R3, but the user-facing helper is `uni20::conj(span)`.
  Do not use `std::conj` to decide real-mdspan behavior: `uni20::conj` is the
  project customization point that preserves real scalar type semantics.

**Why:**
Mdspan layouts and accessors are not just tags. A view can preserve the original
pointer while changing every value observed through `access(...)`; bypassing
that accessor silently changes the mathematical operation.

---

### 3.7 Tensor Initialization

* Ordinary owning Tensor shape constructors initialize stored numerical elements
  to zero. `DenseMatrix<T>(rows, cols)` therefore permits diagonal-only or other
  partial population; untouched elements remain zero. This includes native real
  and complex scalars. Runtime-precision constructors such as
  `DenseMatrix<complex<mpreal>>(rows, cols, p)` create actual zeros at `p`.
* Use the tag-first API `DenseMatrix<T>(uninitialized, rows, cols)` when values
  will be supplied later. Every element must receive a value before it is read.
  The tag preserves required object lifetimes; runtime-precision scalars use
  unset placeholders on this path.
* Distinguish Tensor construction from raw storage allocation. The low-level
  `HostBuffer(size)` and `CudaBuffer(size)` APIs have allocation-only contracts;
  they do not determine the initialization policy of an owning Tensor.
* In reviews, trace the actual constructor or output-allocation path before
  reporting uninitialized reads. Do not require redundant zero-fills after
  ordinary numerical shape construction. See the canonical
  [initialization contract](docs/tensor/creation_and_reshape.md#owning-tensor-initialization)
  and the tests in `tests/tensor/test_tensor_initialization.cpp` and
  `tests/tensor/test_tensor_precision.cpp`.

---

### 3.8 Precision and Rounding

The [precision policy](docs/tensor/precision_policy.md) applies to library code,
examples and tests, for built-in types and for `mpreal`.

* A value with more bits than the operation is rounded without a request. A value
  with fewer bits is an error, also when the caller passes a precision.
  `assume_exact(x)` is the only way to raise a value. Do not add another one.
* **Never add `assume_exact` to remove an error or to make a test pass.** Find
  where the digits were lost and compute the value with enough bits. It is right
  for data whose stored digits are meant: the tensors of a residual, the iterate
  of a correcting iteration, the argument of a function that works with guard
  digits, or a binary value known to be exact. Add a comment if the reason is not
  visible from the code.
* In scalar-generic code, do not write a decimal such as `S(0.1)` for a value that
  enters the result. It has the error of a `double` in every wider type. Use
  integers, `S(1) / S(3)`, `0.1_mp`, text, or `uni20::pi<Real>`. A plain conversion
  of a literal that is exact in binary, such as `S(0.5)`, is correct.
* A new operation compares the precision of its operands with its own before it
  prepares the output, using the shared checks. An output whose old value is read
  is an operand. Mark tolerances inside the library.
* Test all three cases: fewer bits are refused and the output is unchanged, more
  bits are rounded, and a marked value is accepted.

---

## 4. Testing

```bash
ctest --test-dir build --output-on-failure
```

* Add or modify tests in `tests/<module>/`.
* Register new tests using `add_test_module(...)` in the relevant CMakeLists.txt.
* Keep tests deterministic; avoid random seeds without `REQUIRE_SEED`.
* For scalar-generic numerical changes, use the shared cases in `tests/numerics/`
  and follow `docs/development/numerical_testing.md`. Preserve tested precision
  in inputs, tolerances, and error measurements. Record unsupported, unavailable,
  and inapplicable operation/scalar/backend combinations in the coverage report;
  register executable tests only for configured, supported combinations. Missing
  expected support must fail compilation or testing, not remove a test. Reserve
  runtime skips for runtime conditions such as unavailable hardware topology.
  Do not treat a fallback as provider validation.
* Before pushing changes to shared scalar traits, numeric limits, initialization,
  or other widely included templates, complete an unfiltered build and test run
  in the affected CI configurations, including examples, CLI, and bindings where
  enabled. Targeted tests are iteration checks, not sufficient integration
  evidence. Report configurations not exercised and separate skipped tests from
  passing tests.

---

## 5. CUDA Profiling

When profiling TensorContraction CUDA benchmarks with Nsight Systems, always
disable CUDA event tracing explicitly:

```bash
nsys profile \
  --trace=cuda,nvtx,osrt,cublas,cusolver,mpi,openmp \
  --mpi-impl=openmpi \
  --sample=process-tree \
  --cpuctxsw=process-tree \
  --backtrace=fp \
  --cuda-event-trace=false \
  --cuda-memory-usage=true \
  --cudabacktrace=memory,sync,other \
  -o profiling/<report-name> \
  <command>
```

**Why:** Nsight Systems defaults `--cuda-event-trace` to `auto`. On CUDA 12.8+
drivers this may behave like enabled for TensorContraction workloads. These
workloads create many `cudaEventRecord` and `cudaStreamWaitEvent` calls, so CUDA
event tracing can add massive profiler-induced overhead and false dependencies.
In local profiling on a single-GPU `L=20, m=512` DMRG run, event tracing caused a
short two-sweep profile to time out after only 58 benchmark rows, while the same
run with `--cuda-event-trace=false` completed all 77 rows.

Use `--cuda-event-trace=true` only for a targeted CUDA event investigation, and
then run a much smaller benchmark with an explicit timeout. Do not use Nsight's
implicit `auto` setting for TensorContraction profiling.

---

## 6. Python Bindings

* Source files live under `bindings/python/`.
* Follow the same C++ style and coroutine safety rules.
* Update API documentation in `docs/` when adding or modifying bindings.

---

## 7. Documentation

* All developer docs reside in `docs/`.
* Use Markdown tables and fenced code blocks for clarity.
* Sync all docs with behavior and API changes.
* When linking to a repository directory whose index is `README.md`, link to
  `directory/`, not `directory/README.md`, so GitHub shows the directory listing
  before the rendered index. Link directly to `README.md` only when a fragment
  identifies a specific section.
* When changing scalar aliases, scalar traits, scalar numeric-limits behavior,
  or scalar spelling policy, update `docs/tensor/scalar_policy.md`.
* When changing Krylov algorithms, supported scalar types, public Krylov
  parameters, default values, or internal convergence/restart tuning, update
  `docs/krylov/algorithms.md`. If scalar support changes, also update
  `docs/krylov/precision_validation.md`.
* When adding or removing dense BLAS/LAPACK wrappers, provider routine coverage,
  or quarantined dense helper probes, update
  `docs/linalg/dense_blas_lapack_coverage.md`. Keep provider-wide coverage
  inventories out of the Krylov algorithm contract.

---

## 8. Doxygen Documentation Policy

**Purpose:** keep generated API documentation useful without forcing noisy,
mechanical comments into ordinary implementation code.

### 8.1 Comment Types
* `///` is the preferred Doxygen form for ordinary function, class, alias,
  concept, and member documentation. Treat contiguous `///` lines immediately
  preceding a declaration as that declaration's documentation block.

* `/** ... */` **may** appear for:

  * File- or module-level overviews (e.g., containing `\file`, `\ingroup`, `\defgroup`).
  * Long multi-paragraph or LaTeX-heavy doc blocks.
  * Existing comments where converting form would create churn without improving
    the documentation.

* `/* ... */` and `//` are **non-Doxygen implementation comments.**
  They are free for agents to clean, rewrite, or insert to clarify logic, lifetime, or invariants.
  These comments do not appear in generated documentation.

### 8.2 Formatting Rules

* New or substantially edited public API Doxygen blocks should begin with a
  concise `\brief`.
* Do not add blank lines after `\brief` unless they improve readability for a
  multi-paragraph block.
* Include `\param`, `\tparam`, and `\return` when they clarify behavior,
  requirements, ownership, lifetime, or non-obvious semantics. Do not add
  tautological tags solely to satisfy a checklist.
* Only emit `\return` for callable entities (functions, lambdas, or overloaded operators)
  whose declaration includes parentheses and is not a constructor or destructor.
* Do NOT add `\return` for:
  - typedefs, using-aliases
  - structs, classes, enums, concepts
  - variables or constants
* Remove any spurious \return lines previously added to such declarations.
* When several tags are present, use this order:
  `\brief`, `\details`, `\pre`, `\post`, `\throws`, `\note`, `\warning`, `\tparam`, `\param`, `\return`, `\ingroup`.
* Preserve indentation relative to the documented entity.

### 8.3 Enforcement

When cleaning or generating documentation:

1. **Document intentionally**

   * Add Doxygen for new or changed public APIs, conceptual interfaces,
     cross-module contracts, and declarations with important invariants.
   * Internal helpers should be documented when their behavior, lifetime, or
     invariants are not obvious from the code.
   * Do not synthesize placeholder comments such as `[TODO] Document this
     function`.
   * Avoid documentation-only churn outside the files and declarations touched
     for the task.

2. **Normalize comment form**

   * Prefer `///` for new ordinary declaration docs.
   * File- or module-level headers using `/** ... */` may remain block-style.
   * Preserve existing block comments unless the surrounding edit already makes
     cleanup worthwhile.
   * When a description line (for `\brief`, `\details`, `\note`, `\warning`, etc.) wraps, indent the following lines so that the first character of text aligns under the first character of the text on the previous line.
     - Example:

       ```cpp
       /// \details Real numbers are unchanged by conjugation, so the value is returned verbatim.
       ///          The overload is `constexpr`, enabling compile-time evaluation for literal arguments.
       ```

3. **Maintain implementation commentary**

   * Preserve and, when useful, rewrite `//` or `/* ... */` comments to improve clarity or correctness.
   * Agents may insert new internal comments where explanation would aid maintainability.
   * Do not upgrade implementation comments to Doxygen unless the declaration is
     part of the documented API surface or carries a useful invariant.

4. **Use grouping sparingly**

   * Define groups at module or file boundaries, not on every declaration.
   * Add `\ingroup` only where it materially improves generated navigation.
   * Do not repeat `\ingroup` on members, nested types, or declarations already
     covered by the surrounding file or type documentation.

5. **File and module headers**

   * When generating or repairing top-of-file documentation, use a block comment:

     ```cpp
     /**
      * \file tensor_ops.hpp
      * \ingroup core
      * \brief Tensor addition and contraction routines.
      */
     ```

6. **Internal vs. Public Documentation**

Uni20 does not currently define a stable "public API" boundary.  
Treat headers under `src/uni20/` as potentially developer-facing, but do not
document every internal helper mechanically.

- Use `\internal ... \endinternal` only when generated documentation must hide
  or distinguish a non-public declaration.
- Namespaces such as `uni20::internal`, `detail`, or directories named
  `internal` or `detail` already signal internal scope; do not add redundant
  internal grouping tags unless they help the generated docs.
