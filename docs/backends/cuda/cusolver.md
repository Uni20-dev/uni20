# CUDA/cuSOLVER Architecture Notes

With cuSOLVER, `svd(matrix, options)` computes a blocking exact SVD for tall,
square, and wide CUDA matrices with real or complex fp32/fp64 elements.
The exact, one-sided and truncated calls run `gesvd` with `SvdDriver::Default`
and `gesvdj` with `SvdDriver::Jacobi`.
A divide-and-conquer request raises `std::invalid_argument`, including
for empty inputs. See [driver selection](../../tensor/operations.md#svd-driver-selection).
`singular_values(matrix)` returns the real singular values on the input device.
The backend solves real symmetric and complex Hermitian eigenproblems at both precisions.
The CUDA two-site DMRG sweep uses a device-resident BlockTensor sector bridge
for real fp32/fp64 tensors.

The generic host-execution and dispatch contract is defined in
[CUDA Kernel Dispatch and Device Scheduling](kernel_dispatch.md). This note
keeps the cuSOLVER-specific consequences.

cuSOLVER accepts a direct user matrix when its storage, starting at the view
offset, covers every pitched column including the final padding. A valid
column-major view ending at its last logical element may be shorter. QR, exact
SVD and self-adjoint eigensystems stage each such operand independently in
compact same-device storage on the execution stream. In-place results and
output factors are copied back column by column, preserving neighboring elements.

## Primary References

- NVIDIA cuSOLVER documentation:
  [Thread Safety](https://docs.nvidia.com/cuda/archive/12.9.0/cusolver/index.html#thread-safety),
  [Parallelism with Streams](https://docs.nvidia.com/cuda/archive/12.9.0/cusolver/index.html#parallelism-with-streams),
  and
  [cusolverDnSetStream](https://docs.nvidia.com/cuda/archive/12.9.0/cusolver/index.html#cusolverdnsetstream).
- NVIDIA CUDA Programming Guide:
  [CUDA Streams](https://docs.nvidia.com/cuda/archive/13.1.0/cuda-programming-guide/02-basics/asynchronous-execution.html#cuda-streams)
  and the surrounding asynchronous execution section.

The key interpretation for uni20 is:

- CUDA streams are ordered work queues.  Work enqueued into one stream executes
  in stream order; multiple streams can expose independent work to the runtime.
- cuSOLVER is thread-safe, so independent host scheduler threads may use
  independent cuSOLVER handles.
- A cuSOLVER handle has an associated stream.  That stream association is part
  of the execution context for the solver call.
- If a uni20 operation immediately copies results to host and synchronizes, the
  operation is effectively blocking at the API boundary even if cuSOLVER queued
  device work asynchronously internally.
- Synchronous host/device `cudaMemcpy` calls are blocking; asynchronous copies
  still become blocking if the API boundary immediately waits for the stream.

The cuSOLVERDn handle retains NVIDIA's deterministic default. Fix the routine,
its parameters, hardware and software for bitwise replay. A composite solver
that also uses cuBLAS inherits its stream and workspace conditions.
[CUDA provider reproducibility](../../architecture/reproducibility.md)

## Resource Model

Uni20 has one canonical `DeviceResources` set per enrolled CUDA device. It owns
the actually-idle stream pool and lazily constructs a bounded cuSOLVER handle
pool:

```text
CUDA device context
  -> device scheduler arena
  -> actually-idle stream pool
  -> exclusive cuSOLVER handle pool
  -> per-operation workspace and completion resources
```

The handle pool belongs to the device rather than to scheduler threads. Host
submission concurrency, stream capacity, and cuSOLVER handle capacity are
separate tunables. The scheduler must retain the capability to use multiple
host submitters for a device, but one is the default for general fine-grained
CUDA work. The initial target for cuSOLVER is two handles per device, independent
of that default submitter count. The canonical pool now implements that default,
capped by stream capacity. `cusolver::execution_pool(resources, count)` may set a
different count before the first provider use.

A solver request acquires an exclusive cuSOLVER handle first and then an
actually-idle stream. The first blocking backend allocates workspace with
`cudaMallocAsync`, binds the handle to the leased stream, calls the provider,
copies `devInfo` to host, and synchronizes that stream before returning. Keeping
handles independent from streams lets a handle rotate onto whichever pool
stream becomes idle next.

For QR least squares the same slot lazily creates one companion cuBLAS handle.
TRSM and residual GEMM bind that handle to the solver's leased stream. This
allows one-stream device configurations and retains both handles across calls.

cuSOLVER launches into the calling thread's current CUDA device. The backend
therefore selects the operand device for the workspace query, the solver call,
and the `devInfo` copy, rather than relying on the caller. A device scheduler
arena already establishes its device on each participant, but application
threads and the debug scheduler do not.

Do not create and destroy cuSOLVER handles per operation. Handle creation is
runtime state setup, not useful numerical work. Handles are device-local leased
resources, not permanent properties of particular oneTBB worker threads.

An exclusive handle lease may move between physical workers in the same device
arena because the arena observer establishes the same CUDA device on every
participant. Different operations must not mutate one handle concurrently.
Provider-specific state that remains live after host-call return stays retained
until the relevant completion boundary.

The operation may rotate through the bounded stream pool. Workspace and
completion tracking follow the submitted operation and selected stream, not the
handle alone.

Multiple handle leases allow independent solver work with host-side concurrency.
A cuSOLVER call such as SVD may occupy one device-scheduler participant while
launching and coordinating many device kernels, even though device work may
remain pending after the API returns. Scheduler concurrency and handle-pool
capacity therefore provide separate bounds.

Multiple cuSOLVER leases are already useful at the blocking boundary. A
scheduler batch can run independent symmetry sectors from multiple application
or oneTBB worker threads; each participant blocks only on its own provider call
and operation stream. A future asynchronous backend can retain the same pool
while publishing GPU completion tokens instead of synchronizing in the call.

Raw cuSOLVER handles remain internal to RAII leases and backend adapters. An
internal coroutine may await ordered resource admission, but the actual
backend walk and cuSOLVER call are ordinary non-coroutine code. No further
`co_await` occurs while the provider call is in progress.

The first implementation runs cuSOLVER directly from the active scheduler batch
participant. A separate provider scheduler or lane is justified only if
profiling shows that host-intensive calls starve lightweight submission or
unrelated device continuations.

## Host Blocking Boundaries

The main numerical cuSOLVER calls should be treated as potentially asynchronous
device-work submissions.  They can still perform nontrivial CPU-side setup, and
the amount of host work is implementation- and routine-dependent, so profiling
with Nsight Systems remains the authority for performance decisions.

Known host-side boundaries are:

- handle creation and destruction;
- workspace-size queries and other metadata/setup calls;
- `cusolverDnSetStream`, which mutates the handle state for the next call;
- synchronous `cudaMemcpy` between host and device;
- explicit synchronization such as `cudaStreamSynchronize`,
  `cudaDeviceSynchronize`, or `cudaEventSynchronize`;
- copying device outputs such as `devInfo`, singular values, or factor data back
  to host and then waiting for those copies.

For example, `cusolverDnDgesvd` writes `devInfo` on the device.  A wrapper that
needs `devInfo` on the CPU before returning must enqueue a D2H copy and wait, so
the wrapper is host-blocking even if the solver call itself was submitted
asynchronously.

### Host API return versus solver completion

Calling a cuSOLVER routine and completing the solver operation are different
boundaries. NVIDIA states that cuSOLVER keeps execution asynchronous as much as
possible, but it does not promise that every provider call is a negligible or
strictly nonblocking host operation. A call can perform substantial host-side
planning, launch many kernels, or contain implementation-specific
synchronization before it returns. The selected stream remains the authoritative
completion boundary for the device outputs.

This permits one host submission lane to maintain multiple in-flight solver
operations when the provider calls return before their device work completes:

```text
host lane
  -> acquire handle A and stream A
  -> submit sector A SVD; retain its resources until stream A completes
  -> acquire handle B and stream B
  -> submit sector B SVD; retain its resources until stream B completes
  -> ...
  -> wait for or compose all sector completions
```

The provider calls are serial on that host lane, but work already submitted to
different streams may execute concurrently on the GPU. Each in-flight operation
needs an exclusive handle because binding a stream mutates handle state. It also
needs retained workspace, input/output access state, device `devInfo`, and any
host destination used for an asynchronous result copy.

The current exact SVD wrapper does not use this model. It enqueues the
factorization, copies `devInfo` asynchronously into a stack variable, and
immediately synchronizes the stream. The stack destination and immediate error
check therefore make the whole wrapper host-blocking. An asynchronous wrapper
would instead retain a pinned host `devInfo` destination in the pending
operation, record or publish the stream completion, and check the value only
after completion. Singular values needed for global truncation can use the same
submit-all-then-join structure.

One host lane is not an unconditional design requirement. If profiling shows
that a particular solver routine spends enough time inside the host API call to
underfeed the GPU, a small provider-specific submission lane may be useful. That
limit must remain separate from general CUDA block-operation submission:
allowing every fine-grained GEMM, copy, event, and callback operation to use the
same host parallelism creates driver contention without increasing stream
capacity.

### Asynchronous SVD implementation consequences

Removing the explicit stream synchronization is simple at the provider call,
but the retained operation must replace several assumptions currently supplied
by that synchronization:

- `devInfo` cannot be copied into a stack variable. A pending SVD must retain a
  pinned host destination, or retain device status storage, until its completion
  is collected.
- The input/output buffer accesses must publish one shared operation-tail
  completion instead of using `release_after_synchronization()`. The existing
  CUDA buffer completion machinery already supports this.
- The workspace and device-status allocations use stream-ordered allocation and
  can enqueue their frees after the solver work. They do not require the host to
  retain their C++ wrappers until device completion.
- Owning CUDA tensor temporaries may leave scope once every access guard has
  published its completion. `CudaBuffer` transfers those completions to its
  shared allocation and queues `cudaFreeAsync` on the device-local reclamation
  stream, so ordinary tensor destruction does not restore host blocking.
- The cuSOLVER handle must remain unavailable until the operation stream reaches
  the conservative handle-return boundary. The existing execution-lease tail
  callback already provides that behavior.
- Provider submission errors remain immediate and terminal after work has been
  enqueued. Numerical failure reported through `devInfo` is deferred and must be
  checked when the pending result is collected.

The current block-SVD path has an additional ordering constraint. Each sector
function immediately copies its singular values to host after the SVD. That copy
would wait for the same sector and preserve serialization even if the provider
wrapper returned early. The useful one-submitter structure is therefore:

```text
phase 1: for each sector in cost order
  assemble device matrix
  submit SVD on a leased handle and stream
  enqueue pinned host copies of devInfo and compact singular values
  retain a pending sector result

phase 2: for each pending sector
  wait for or compose completion
  validate devInfo
  publish host singular values and device-resident factors
```

With a two-handle pool, the third submission may wait for either earlier handle
to return. That is intentional admission control: one host lane can keep at most
two solver operations in flight without creating unbounded workspace pressure.
If any collection reports failure, all already-submitted sector operations must
still be drained before the batch propagates the error. Performance measurement
must also attribute completion rather than the return of the submission call;
the current lightweight-batch item timer would otherwise report only enqueue
time as sector SVD time.

## SVD Boundary

The exact SVD kernel takes a destructive tall column-major workspace, a real
singular-value vector, and separate U and V† outputs on the same CUDA device.
It supports real and complex fp32/fp64 with independent full or reduced bases.
With `SvdDriver::Jacobi` the kernel only reads the workspace and computes
economy-size bases.
Each matrix operand can be a pitched view. If its allocation ends before the
last column's padding, the adapter stages its logical elements in compact storage.

Both `svd(matrix, options)` and `truncated_svd(matrix, policy)` accept tall
and wide CUDA matrices. For a wide input they factor its transpose and transpose
the factors back in reverse order. The resulting U, real singular values, and
V† stay on the input device. Truncation returns right-sized factors.
`svd_left` and `svd_right` also keep their requested basis and singular values
on the device. With the default driver each uses a single vector-producing job
in `gesvd`. The unrequested side uses job `N` and requires no factor allocation.
With `SvdDriver::Jacobi`, `gesvdj` computes both factors in private device
storage and the call returns the requested one. For a wide
input, the requested left basis comes from the right factor of the transpose
and the requested right adjoint comes from its left factor.
Like `svd`, both reject `SvdDriver::DivideAndConquer` with
`std::invalid_argument`, before the working precision is checked and also for
empty inputs.

The synchronous result always includes host truncation statistics. Computing
them transfers the full vector of `min(rows, cols)` singular values, including
the discarded tail. The host applies the same compensated rank and weight
calculation used for CPU tensors. With an async input, accuracy cutoffs and
a finite positive rank limit with `Keep` or `Drop` require the host rank
before publishing the factors. With no accuracy cutoffs, `Split`, an
unbounded rank or a zero limit allows independent factor publication.
See [SVD cluster selection](../../tensor/operations.md#svd-truncation-and-degenerate-clusters). The existing solver still checks `devInfo` before releasing
the decomposition to either task.

The singular-values backend (`singular_values_op`) accepts a destructive matrix
and a real value vector on one device, for real and complex `float` and
`double`. It calls `gesvd` with `jobu = jobvt = 'N'`, passing null U and VT:
LAPACK and cuSOLVER do not reference them for job `'N'`. The `rwork` array is
allocated rather than passed as null. A matrix and its transpose have the same
singular values, so the backend accepts any workspace whose provider shape is
tall: tall column-major, or wide row-major read as its tall transpose. Wide
column-major and tall row-major workspaces decline as unsupported layouts. Empty
matrices succeed without device work.

`linalg::singular_values` keeps CUDA-buffer inputs of these scalars on their
device and returns a `CudaTensor` of values there. The preserving form copies to
column-major work for tall input and row-major work for wide input, on the
device. The consuming form uses a tall column-major or wide row-major input as
the workspace directly and otherwise makes the same device copy. Async forms
follow the same routing. Builds without cuSOLVER reject CUDA operands at compile
time rather than copying them to the host.

Do not pass null U/V buffers to `gesvdj` or `gesvdp` in their no-vector modes.
cuSOLVER does not document those buffers as unreferenced. Cytnx crashes on
exactly this for `gesvdj` with rectangular matrices
([#1102](https://github.com/Cytnx-dev/Cytnx/issues/1102)) and for `gesvdp`
([#831](https://github.com/Cytnx-dev/Cytnx/issues/831)). The singular-values
tests run under `compute-sanitizer --tool memcheck` without errors.

The BlockTensor bridge keeps bulk factorization data resident:

```text
packed CUDA BlockTensor with one logical buffer per block
  -> assemble one dense matrix per charge sector on CUDA
  -> transpose wide sectors on-device when required
  -> run independent cuSOLVER SVDs from a scheduler batch
  -> retain U, S, and Vt in CUDA tensors
  -> copy only compact singular values to host for global selection
  -> gather selected factors directly into CUDA BlockTensor storage
```

Each packed CUDA block retains an independent completion ledger even though all
blocks share one physical allocation. This permits concurrent block transfers
and multiple blocking cuSOLVER calls from different scheduler participants.
Measured and unmeasured BlockTensor entry points share this same bridge; the
measured form attributes the per-sector scheduler batch to its caller-supplied
event. Repartitioned centers obtain device placement from their retained block
descriptors rather than requiring access to an owning storage object. All
blocks must be on one CUDA device. Packed sparse and complete `ColumnMajor`
blocks can have several dense axes on each side. The bridge combines each
side in column-major order and splits the selected vectors back into blocks.
Strided views, including permuted, repartitioned and adjoint views, still
require one dense axis per side.

A full-vector sector whose charge occurs on only one boundary has no provider
factorization to perform. The bridge constructs its side-specific identity null-space factor directly on CUDA.

## Jacobi Decompositions

`eigh_jacobi` selects cuSOLVER `syevj` for real symmetric matrices and
`heevj` for complex Hermitian matrices.
`svd_jacobi` selects `gesvdj` and returns reduced factors, including for wide
inputs. Both accept real and complex fp32/fp64 and preserve their input. The
selected triangle defines the self-adjoint matrix for `eigh_jacobi`. Eigenvalues
are real and ascending. Singular values are real and descending. The factorization runs on
the input device with one cuSOLVER lease. The host receives the provider's
status and stopping diagnostics.

```cpp
auto [factors, convergence] = uni20::linalg::eigh_jacobi(
    device_gram, {.tolerance = 1e-12, .maximum_sweeps = 30});
```

The tolerance and sweep limit override cuSOLVER defaults when supplied. If the
solver reaches its sweep limit before meeting the tolerance, the result still
contains its approximate factors and reports `convergence.converged == false`.
`convergence.residual` is the provider's internal off-diagonal norm. Check
reconstruction, orthogonality, or the retained subspace separately when
comparing accuracy across drivers. Empty inputs return shape-correct empty
factors with zero sweeps and zero residual.

`SvdDriver::Jacobi` runs the same `gesvdj` through `svd`, `truncated_svd`,
their grouped tensor forms, `svd_left` and `svd_right`,

```cpp
auto cut = uni20::linalg::truncated_svd(device_matrix, policy, {.driver = uni20::linalg::SvdDriver::Jacobi});
```

The driver uses cuSOLVER's default tolerance and sweep limit. It raises
`JacobiNotConvergedError` if the solver reaches the limit, before it writes any
output. Like a dispatch error this aborts unless errors are set to throw. For a
nonempty matrix the driver refuses a `Full` factor larger than the reduced one
with `SvdDriverDispatchError`. An empty matrix needs no solver, and its `Full`
factors are identities as with `Default`. The kernel copies the input, solves in
private buffers on the input device, and forms V† there from the V that `gesvdj`
returns. Only the solver status and stopping diagnostics reach the host. Call
`svd_jacobi` for another tolerance or sweep limit, or to receive the convergence
report.
BlockTensor SVD does not accept this driver.

The polar SVD routine `cusolverDnXgesvdp` reports a perturbation magnitude
`h_err_sigma` and uses separate host and device workspace. cuSOLVER may perturb
small singular values when computing a full unitary basis, so the magnitude is
relevant when a cut approaches the near-zero tail.
[NVIDIA cuSOLVER documentation](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdnxgesvdp)

## Scheduler Boundary

The CUDA/cuSOLVER layer should not become a second dependency DAG. CPU-side
epochs establish causal readiness: a GPU operation is submitted only once its
metadata and object lifetime are valid. The current GPU runtime lowers this
through scoped `buffer.read_synchronized_with(stream)` /
`buffer.write_synchronized_with(stream)` guards and
retained writer/reader completions, without reconstructing an independent epoch
graph.

This keeps the split clear:

- async epoch model: task ordering, object lifetime, and high-level dependency
  causality;
- unified scheduler: execution of `CudaTask` activations in the arena for their
  effective device, selected from explicit affinity or the scheduler default,
  with bounded host participation;
- GPU storage/runtime: buffer access completions, stream/event synchronization,
  resource leasing, and device work submission;
- cuSOLVER backend: a non-suspending solver call that consumes leased resources
  and either publishes completion state or synchronizes at a documented
  blocking boundary.

The current exact SVD entry point is ordinary blocking code rather than a
`CudaTask`. It acquires resources inside the selected backend, executes without
operation-tag redispatch, and returns after stream synchronization. Future
coroutine entry points may await resource admission, but the provider call
itself remains an ordinary non-coroutine leaf.

Temporary cuSOLVER workspace follows the device allocation capability. Devices
with stream-ordered memory-pool support use `cudaMallocAsync` and
`cudaFreeAsync` on the leased execution stream. Other devices use the blocking
`cudaMalloc` and `cudaFree` fallback; the exact SVD boundary already
synchronizes the execution stream before those allocations are released.

## Open Questions

- Whether profiling eventually justifies a separate bounded cuSOLVER execution
  lane rather than direct execution on the device scheduler.
- Which routine families return early enough for one host lane to keep multiple
  streams supplied.
- Whether a provider-specific retained handle can be safely reused after host
  API return; the conservative implementation retains it until stream completion.
- Whether block-sparse SVD should use one cuSOLVER call per sector, batched
  Jacobi SVD for many small sectors, or a hybrid policy.
- How much cuSOLVER workspace should be cached per handle or operation class,
  and how workspace pressure should interact with the broader CUDA allocator.
- How MPI client-server scheduling should assign symmetry-sector SVD blocks to
  remote CUDA workers.

## Randomized SVD

`svd_gesvdr(matrix, {.rank = k, .oversampling = p, .power_iterations = q})`
preserves a real or complex fp32/fp64 CUDA matrix and returns compact U, real
singular values and the right adjoint on the input device. The two boolean options `left_vectors`
and `right_vectors` default to true and can be disabled independently. A disabled
side has zero retained columns or rows. Rank zero returns empty factors. For
positive rank the provider requires `k + p < min(m,n)`.

The adapter acquires the output buffers before calling Xgesvdr. It copies the
compact factors and then reads the status word. The host workspace and status
word stay alive until the solver stream finishes, including when submission
or a copy throws.

cuSOLVER chooses its own sketch. Use `randomized_truncated_svd` to replay a Uni20
Philox identity. The provider adapter acquires one stream, queries host and device
workspace, reserves the documented square backing array for each requested vector
side, and copies only its leading columns into compact results. See the
[NVIDIA Xgesvdr reference](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdnxgesvdr).
