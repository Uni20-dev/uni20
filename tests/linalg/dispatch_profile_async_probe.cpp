#include <uni20/async/async.hpp>
#include <uni20/async/debug_scheduler.hpp>
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/linalg/async/dispatch.hpp>

#include <algorithm>
#include <cstdio>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::linalg;
using namespace uni20::async;

struct outer
{
    static constexpr std::string_view name = "outer";
};
struct queued
{
    static constexpr std::string_view name = "queued";
};
struct direct
{
    static constexpr std::string_view name = "direct";
};
struct waiting
{
    static constexpr std::string_view name = "waiting";
};
struct pump
{
    static constexpr std::string_view name = "pump";
};
struct batch_op
{
    static constexpr std::string_view name = "batch";
};

struct detached
{
    static constexpr std::string_view name = "detached";
};
struct producer
{
    static constexpr std::string_view name = "producer";
};

struct backend
{
    static constexpr std::string_view name = "probe";
    TbbScheduler& scheduler;
    Async<int>& gate;
};

template <class Op> consteval auto kernel_accepts_types(backend const&, Op const&, int&) { return kernel_types_yes; }
template <class Op> KernelAttempt try_kernel(backend const&, Op, int& value)
{
  ++value;
  return KernelAttempt::success;
}

AsyncTask publish(backend b, WriteBuffer<int> output)
{
  int value = 1;
  dispatch_kernel(b, producer{}, value);
  (co_await output) = value;
}

KernelAttempt try_kernel(backend const& b, detached, int& value)
{
  b.scheduler.execute_batch(1, [&](std::size_t) { ++value; });
  return KernelAttempt::success;
}

KernelAttempt try_kernel(backend const& b, waiting, int& value)
{
  // A single-worker arena must suspend this stack to run the independent producer.
  Async<int> result;
  b.scheduler.schedule(publish(b, result.write()));
  value += result.get_wait(b.scheduler);
  dispatch_kernel(b, direct{}, value);
  return KernelAttempt::success;
}

// Execute on a distinct activation even on a single-core test host. A
// synchronous batch must carry the submitting operation onto this runner.
class BatchScheduler : public DebugScheduler {
  private:
    static AsyncTask run_item(LightweightTaskBatch const& batch)
    {
      batch(0);
      co_return;
    }
    void execute_batch_impl(LightweightTaskBatch const& batch) override
    {
      this->schedule(run_item(batch));
      this->run_all();
    }
};

KernelAttempt try_kernel(backend const& b, batch_op, int& value)
{
  BatchScheduler scheduler;
  scheduler.execute_batch(1, [&](std::size_t) { dispatch_kernel(b, direct{}, value); });
  return KernelAttempt::success;
}

AsyncTask provider_task(backend b, int& value)
{
  value += co_await b.gate.read();
  co_await co_dispatch_kernel(b, queued{}, value);
  dispatch_kernel(b, waiting{}, value);
  dispatch_kernel(b, batch_op{}, value);
}

KernelTaskAttempt<AsyncTask> try_make_kernel_task(backend const& b, outer, int& value)
{
  return KernelTaskAttempt<AsyncTask>{provider_task(b, value)};
}

[[maybe_unused]] consteval auto kernel_accepts_types(backend const&, pump, DebugScheduler&) { return kernel_types_yes; }
KernelAttempt try_kernel(backend const&, pump, DebugScheduler& scheduler)
{
  scheduler.run_all();
  return KernelAttempt::success;
}
AsyncTask run_detached(backend b)
{
  int value = 0;
  dispatch_kernel(b, detached{}, value);
  co_return;
}

AsyncTask operation(backend b, ReadBuffer<int> input, WriteBuffer<int> output)
{
  int value = co_await input;
  co_await co_dispatch_kernel(b, outer{}, value);
  (co_await output) = value;
}

} // namespace

int main(int argc, char** argv)
{
  using namespace uni20::async;
  using namespace uni20::linalg;
  TbbScheduler scheduler(1);
  Async<int> input(2), output(0), gate;
  backend b{scheduler, gate};
  if (argc == 2 && std::string_view(argv[1]) == "--observer-only")
  {
    std::vector<std::string> observed;
    DebugScheduler independent;
    independent.schedule(run_detached(b));
    int value = 0;
    dispatch_diagnostics::scoped_sink sink([&](auto const& e) {
      observed.push_back(e.operation);
      if (e.operation == "queued")
      {
        dispatch_kernel(b, direct{}, value);
        independent.run_all();
      }
    });
    dispatch_kernel(b, queued{}, value);
    return value == 2 && observed == std::vector<std::string>{"queued", "detached"} ? 0 : 7;
  }
  // Make the application's first arena entry inside a DebugScheduler task, while
  // both its resume scope and the enclosing synchronous dispatch are active.
  DebugScheduler independent;
  independent.schedule(run_detached(b));
  dispatch_kernel(b, pump{}, independent);
  auto task = operation(b, input.read(), output.write());
#if UNI20_DEBUG_DAG
  task.debug_name("operation");
  input.debug_name("input");
  output.debug_name("output");
  auto snapshot = uni20::TaskRegistry::snapshot();
  auto const owner = std::ranges::find(snapshot.tasks, "operation", &uni20::TaskRegistryGraphTask::label);
  auto const read = std::ranges::find(snapshot.data_nodes, "input", &uni20::TaskRegistryGraphDataNode::label);
  auto const write = std::ranges::find(snapshot.data_nodes, "output", &uni20::TaskRegistryGraphDataNode::label);
  if (owner == snapshot.tasks.end() || read == snapshot.data_nodes.end() || write == snapshot.data_nodes.end())
    return 1;
  std::vector<dispatch_diagnostics::event> events;
  dispatch_diagnostics::scoped_sink sink([&](auto const& e) { events.push_back(e); });
#endif
  scheduler.schedule(std::move(task));
  scheduler.run_all(); // The provider has suspended on gate.
  scheduler.schedule(publish(b, gate.write()));
  scheduler.run_all();
  if (output.get_wait(scheduler) != 9) return 2;
#if UNI20_DEBUG_DAG
  if (events.size() != 8) return 3;
  for (auto const& e : events)
  {
    if (!e.task) return 4;
    if (e.operation == "producer")
    {
      if (e.task->task_id == owner->id) return 5;
      continue;
    }
    if (e.task->task_id != owner->id || e.task->read_node_ids != std::vector{read->id} ||
        e.task->write_node_ids != std::vector{write->id})
      return 6;
  }
  std::printf("%zu %llu %llu\n", owner->id, static_cast<unsigned long long>(read->id),
              static_cast<unsigned long long>(write->id));
#endif
}
