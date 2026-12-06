#include <array>
#include <gtest/gtest.h>
#include <uni20/async/task_stacktrace.hpp>

namespace
{
using uni20::async::detail::select_task_frame;
using uni20::diagnostics::stacktrace_frame;

TEST(TaskStacktrace, NamedAlgorithmSurvivesLibraryOnlyLineInformation)
{
  std::array const schedule{stacktrace_frame{"uni20::async::DebugScheduler::schedule_host()", "", 0},
                            stacktrace_frame{"(anonymous namespace)::reduction_gallery(path const&)", "", 0},
                            stacktrace_frame{"main", "", 0},
                            stacktrace_frame{"__libc_start_call_main", "../sysdeps/nptl/libc_start_call_main.h", 58}};
  EXPECT_EQ(select_task_frame(schedule, false), &schedule[1]);
  EXPECT_EQ(select_task_frame(schedule, true), &schedule[1]);
  EXPECT_EQ(select_task_frame(std::span(schedule).subspan(2), true), nullptr);
}

TEST(TaskStacktrace, CreationSkipsTheFactoryWhenThePromiseCallIsVisible)
{
  std::array const trace{stacktrace_frame{"application::AlternateHostPromise::get_return_object()", "", 0},
                         stacktrace_frame{"square", "examples/gallery.cpp", 174},
                         stacktrace_frame{"reduction_gallery", "examples/gallery.cpp", 203}};
  EXPECT_EQ(select_task_frame(trace, true), &trace[2]);
  EXPECT_EQ(select_task_frame(std::span(trace).subspan(1), false), &trace[1]);
}

TEST(TaskStacktrace, SymbolOnlyCallerCanImmediatelyFollowAnInlinedFactory)
{
  std::array const trace{stacktrace_frame{"uni20::async::AsyncTaskPromise::get_return_object()", "", 0},
                         stacktrace_frame{"branch_dynamic", "", 0}, stacktrace_frame{"branch_gallery", "", 0}};
  EXPECT_EQ(select_task_frame(trace, true), &trace[1]);
}

TEST(TaskStacktrace, InternalCoroutineFactoryConsumesTheFactorySlot)
{
  std::array const trace{
      stacktrace_frame{"uni20::async::AsyncTaskPromise::get_return_object()", "", 0},
      stacktrace_frame{"uni20::async::async_binary_op()", "/build/src/uni20/async/async_ops.hpp", 90},
      stacktrace_frame{"branch_gallery", "gallery.cpp", 66}, stacktrace_frame{"main", "gallery.cpp", 303}};
  EXPECT_EQ(select_task_frame(trace, true), &trace[2]);
}

TEST(TaskStacktrace, InstalledAlgorithmHeadersAndFileOnlyFramesAreEligible)
{
  std::array const trace{
      stacktrace_frame{"std::__1::function<void ()>::operator()()", "/sdk/usr/include/c++/v1/functional", 18},
      stacktrace_frame{"", "/usr/include/my_solver/step.hpp", 25}};
  EXPECT_EQ(select_task_frame(trace, false), &trace[1]);
}

TEST(TaskStacktrace, CannotRecoverTheSubmitterFromAWorkerStack)
{
  std::array const trace{stacktrace_frame{"std::__n4861::coroutine_handle<void>::resume() const", "", 0},
                         stacktrace_frame{"work_while_waiting", "simulation.cpp", 28}};
  EXPECT_EQ(select_task_frame(trace, false), nullptr);
  std::array const startup{stacktrace_frame{"dyld4::start(void*)", "dyldMain.cpp", 100},
                           stacktrace_frame{"_pthread_start", "", 0}};
  EXPECT_EQ(select_task_frame(startup, false), nullptr);
  std::array const user_start{stacktrace_frame{"start_thread", "/usr/include/my_solver/pool.hpp", 34}};
  EXPECT_EQ(select_task_frame(user_start, false), &user_start[0]);
}
} // namespace
