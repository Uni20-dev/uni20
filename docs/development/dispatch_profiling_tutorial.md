# Profile a batch of matrix products

Eight independent products of 256 × 256 matrices are ready to run. How much faster can they finish if Uni20 chooses the backend? The [async matrix-product example](../../examples/async/async_tbb_matrix_product_batch_example.cpp) can request the CPU reference implementation or let dispatch choose. Both choices run on the CPU. The example validates every output element and reports setup, execution and validation times separately.

We will time the batch, use dispatch counts to explain what changed, and trace a product back to its task and operands. The last example applies the same tools to a tensor contraction with several call sites.

## Build the two executables

Start a Bash shell in the repository root. This example uses OpenBLAS, Uni20's [build prerequisites](../getting_started.md), and `jq` for reading saved profiles. Use the same compiler and optimization settings in both builds. The profiling build keeps line information for `caller` and `stack`. These modes require a compiler and standard library with C++23 stacktrace support. `counts` also works on builds without it.

```bash
root=build/dispatch-tutorial
common=(-DCMAKE_BUILD_TYPE=Release -DUNI20_BLAS_VENDOR=OpenBLAS
        -DUNI20_BUILD_EXAMPLES=ON -DUNI20_BUILD_CLI=ON -DUNI20_ENABLE_LTO=OFF
        -DUNI20_BUILD_PYTHON=OFF -DUNI20_BUILD_TESTS=OFF -DUNI20_BUILD_BENCH=OFF)
cmake -S . -B "$root/bench" "${common[@]}" -DUNI20_ENABLE_DISPATCH_DIAGNOSTICS=OFF
cmake -S . -B "$root/profile" "${common[@]}" -DUNI20_ENABLE_DISPATCH_DIAGNOSTICS=ON -DCMAKE_CXX_FLAGS=-g1
batch=async_tbb_matrix_product_batch_example
cmake --build "$root/bench" --parallel 3 --target "$batch"
cmake --build "$root/profile" --parallel 3 --target "$batch" xy_hotrg_example
```

The benchmark executable compiles out the observation hooks. Set the batch to one TBB runner and one BLAS thread so that switching backends is the only change between measurements. Each product waits on the same scalar `alpha` and has its own matrices `A`, `B`, and `C`.

```bash
bench="$root/bench/examples/$batch"
profile="$root/profile/examples/$batch"
args=(--size=256 --products=8 --threads=1 --precision=fp64)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset UNI20_DISPATCH_PROFILE UNI20_DISPATCH_PROFILE_OUTPUT
out=$(mktemp -d)
```

## Measure the backend change

`run_all` measures wall time from releasing the scheduled work until the CPU batch finishes. The program checks that all eight outputs are ready, then compares each element with an independently calculated value. Warm up each backend once, then alternate their order across seven trials. Each file retains the full execution and validation report.

```bash
(
  set -e
  for backend in cpu auto; do "$bench" "${args[@]}" --backend="$backend" >/dev/null; done
  for trial in {1..7}; do
    order=(cpu auto)
    if (( trial % 2 )); then order=(auto cpu); fi
    for backend in "${order[@]}"; do
      "$bench" "${args[@]}" --backend="$backend" > "$out/$backend-$trial.txt"
      printf '\n%s, trial %s\n' "$backend" "$trial"
      grep -E 'validation passed|run_all ' "$out/$backend-$trial.txt"
    done
  done
)
```

Compare the median `run_all` row for each backend. On an Intel Core i7-12700KF with GCC 13.3 and OpenBLAS, all runs validated with eight outputs ready.

| Backend request | Median `run_all` | Range over seven trials |
| --- | ---: | ---: |
| `cpu` | 67.95 ms | 67.38–69.27 ms |
| `auto` | 5.77 ms | 5.64–6.47 ms |

Automatic selection ran this batch about **11.8× faster** on this machine. These timings cover the scheduler and matrix products. The input construction and result checks have their own rows. To explain the difference, check which implementation accepted each product.

## Count the dispatches

`counts` prints a summary on stderr at normal exit. Keep the example's stdout in a separate file. For the second run, send the same table to a new text file using `terminal:path`.

```bash
UNI20_DISPATCH_PROFILE=counts "$profile" "${args[@]}" --backend=cpu > "$out/cpu.txt"
UNI20_DISPATCH_PROFILE=counts UNI20_DISPATCH_PROFILE_OUTPUT="terminal:$out/auto-counts.txt" \
  "$profile" "${args[@]}" --backend=auto > "$out/auto.txt"
cat "$out/auto-counts.txt"
```

| Operation | `--backend=cpu` | `--backend=auto` | Calls per run |
| --- | --- | --- | ---: |
| `gemm` | `cpu_reference` | `blas` | 8 |
| `transform` | `cpu_reference` | `cpu_reference` | 8 |

Host `assign_product` dispatches `gemm` with zero beta. Both runs dispatched the same number of products. Automatic selection sent all eight to BLAS. The eight transforms come from `make_rhs`, which fills each right-hand matrix before the execution timer starts. This is why the process-wide profile includes a kernel that contributes nothing to the `run_all` interval. The evidence points to the product backend as the source of the improvement. The DAG below lets us test a separate hypothesis about scheduler parallelism.

## Find a caller and inspect its stack

Use `caller` to group selections by the nearest identifiable caller, then `stack` when you need the full sequence of frames. `named-json:path` writes tables with column IDs and types. It encodes 64-bit integers as decimal strings. The XY example below uses `tonumber` to sort counts numerically. Give each report a fresh pathname. An existing destination produces a diagnostic on stderr. Unsetting `UNI20_DISPATCH_PROFILE`, or setting it to `off`, disables the automatic report.

```bash
for mode in caller stack; do
  UNI20_DISPATCH_PROFILE="$mode" UNI20_DISPATCH_PROFILE_OUTPUT="named-json:$out/$mode.json" \
    "$profile" "${args[@]}" --backend=auto > "$out/$mode.txt"
done

# Emit one object per row, using the column IDs supplied by the table.
rows() {
  jq -c --arg table "$1" '.tables[] | select(.name == $table) | .data
    | [.columns[].id] as $keys | .rows[]
    | [$keys, .] | transpose | map({(.[0]): .[1]}) | add' "$2"
}
rows dispatches "$out/caller.json" | jq -r '[.operation, .backend, .calls, .caller] | @tsv'

sid=$(rows dispatches "$out/stack.json" | jq -cs 'map(select(.operation == "gemm"))[0].stack_id')
rows stacks "$out/stack.json" | jq -r --argjson id "$sid" \
  'select(.stack_id == $id) | [.frame, .function, .file, .line] | @tsv'
```

In the GCC 13 sample, `caller` grouped all eight BLAS products under `co_dispatch_kernel`, the coroutine executing the product. The example's call to `assign_product` had already returned when the scheduler resumed that coroutine. Caller attribution stops at the resumption boundary.

Read the full `stack` from frame zero outward. After `co_dispatch_kernel` and coroutine resumption, the sample shows oneTBB's `local_wait_for_all` and the example's `run` function at `scheduler.run_all()`. These frames show how the application thread came to execute the work. Optimization and available symbols can change the labels. A null `stack_id` means the runtime captured no frames.

## Find the owning task and its inputs

Enable DAG debugging in a third build to see which task used each `Async` value. `counts` is sufficient for this query. Run this section in the same shell so that `rows`, `common` and `args` are available.

```bash
cmake -S . -B "$root/dag" "${common[@]}" -DUNI20_ENABLE_DISPATCH_DIAGNOSTICS=ON -DUNI20_DEBUG_DAG=ON
cmake --build "$root/dag" --parallel 3 --target "$batch"
UNI20_DISPATCH_PROFILE=counts UNI20_DISPATCH_PROFILE_OUTPUT="named-json:$out/dag.json" \
  "$root/dag/examples/$batch" "${args[@]}" --backend=auto > "$out/dag.txt"

did=$(rows dispatches "$out/dag.json" | jq -c 'select(.operation == "gemm") | .dispatch_id')
rows tasks "$out/dag.json" | jq -c --argjson id "$did" 'select(.dispatch_id == $id)'
tid=$(rows tasks "$out/dag.json" | jq -cs --argjson id "$did" 'map(select(.dispatch_id == $id))[0].task_id')
rows task_values "$out/dag.json" | jq -r --argjson id "$tid" 'select(.task_id == $id) | [.role, .node_id] | @tsv'
rows task_values "$out/dag.json" | jq -s 'map(select(.role == "read"))
  | group_by(.node_id) | max_by(length) | {shared_node: .[0].node_id, readers: length}'
```

In the sample report there are eight tasks with one product call each. Task 2 read nodes `8`, `9` and `24` and wrote node `0`. The last query found that all eight tasks read node `24`, identifying the shared scalar `alpha`. The other two reads belong to the input matrices, and each task writes its own output. IDs can change between runs. Use the joins above to follow the IDs in your report.

### Can the eight products run in parallel?

Look at the output nodes as well as the shared input. Each product writes a distinct node, and none of those nodes appears among the products' reads. Once the publisher supplies `alpha`, all eight products can run independently. The publisher itself dispatches no kernel and has no task row in this profile. With `--threads=1` the scheduler can execute only one product at a time. Keep BLAS single-threaded and give TBB more runners to test how much of that parallelism is usable.

```bash
rows task_values "$out/dag.json" | jq -s '
  map(select(.role == "write").node_id) as $written
  | map(select(.role == "read").node_id) as $read
  | {distinct_outputs: ($written | unique | length), outputs_read_by_products: [$written[] | select(IN($read[]))]}'
for threads in 1 2 4; do
  "$bench" --size=256 --products=8 --precision=fp64 --backend=auto --threads="$threads" \
    > "$out/threads-$threads.txt" && grep -E 'TBB concurrency|run_all ' "$out/threads-$threads.txt"
done
```

The query gives `distinct_outputs: 8` and `outputs_read_by_products: []`. In a separate sweep on the same machine, with one warm-up per setting and seven timed runs per setting in rotating order, median `run_all` was **6.44 ms** at one runner, **5.49 ms** at two and **3.25 ms** at four. All 24 batches validated. DAG profiles at each setting showed the same eight BLAS calls and the same dependency pattern. The graph establishes that eight products are eligible to overlap. The measured gain at four runners was about 2×. The report has no task start or finish times from which to measure actual overlap.

### What changes when the tasks depend on each other?

The [DAG gallery](../../examples/async/async_dag_gallery_example.cpp) squares eight inputs and then sums the results using a binary tree. Its coroutines use scalar arithmetic directly, so their dependencies are visible in the scheduler's Graphviz snapshot. Build the gallery in the DAG configuration. Its first reduction snapshot captures the tasks before the scheduler starts the arithmetic. The final command renders the graph if you have Graphviz installed.

```bash
cmake --build "$root/dag" --parallel 3 --target async_dag_gallery_example
"$root/dag/examples/async_dag_gallery_example" "$out/gallery"
graph="$out/gallery/async-dag-gallery-reduction-01-constructed.dot"
dot -Tsvg "$graph" -o "$out/reduction.svg"
```

Trace `square task[0]` through its output to `sum L0[0]`, then `sum L1[0]`, then `sum L2[0]`. Each sum needs two inputs. One branch can advance as soon as its pair is ready. There are **15 arithmetic tasks** (8 squares and 4 + 2 + 1 sums), but even with unlimited runners the result still requires **four tasks in sequence** along a leaf-to-root path. If each task cost one time unit and scheduling were free, the best possible speedup over serial execution would be 15/4 = 3.75×. This is a bound for that cost model. The gallery uses a debug scheduler to expose the graph and prints the resulting sum, `204`. [Reading the DAG snapshots](../async/dag_debug_examples.md)

## Locate repeated calls in XY HOTRG

The XY example runs these CPU contractions synchronously. Its DAG-enabled dispatch report has no task or value rows for this workload. Caller attribution can still distinguish source lines that reach the same backend. One round of the square-lattice XY example constructs a Gram matrix to choose a smaller basis and applies that basis to the tensor. Each block contraction can issue a dense matrix multiplication. Use the same `rows` function to rank the individual call sites by frequency.

```bash
UNI20_DISPATCH_PROFILE=caller UNI20_DISPATCH_PROFILE_OUTPUT="named-json:$out/xy.json" \
  "$root/profile/examples/xy_hotrg_example" --window=2 --bond=9 --rounds=1 --quiet
rows dispatches "$out/xy.json" | jq -rs '
  map(select(.path == "contract -> gemm" and .backend == "blas"))
  | sort_by(.calls | tonumber) | reverse[] | [.calls, .caller] | @tsv'
```

On the sample build, three `gram_y` sites made 650 BLAS calls each. The three `apply_isometry` sites made 658, 2,394 and 658 calls. That accounts for all **5,660** nested GEMMs. The enclosing `contract` rows count the same contractions at their outer dispatch level. Start an investigation of per-call overhead at the 2,394-call site. To establish where elapsed time goes, measure its phase in a benchmark build. Matrix sizes can differ across sectors, so the most frequent call can still be cheap. [Contraction source](../../examples/models/abelian_hotrg.hpp) · [Performance measurements](performance_measurements.md) · [Dispatch profile reference](../architecture/kernel_dispatch.md#profiling-dispatches)
