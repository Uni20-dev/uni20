#include <array>
#include <gtest/gtest.h>
#include <uni20/async/task_stacktrace.hpp>

namespace
{
using uni20::async::detail::select_task_frame;
using uni20::diagnostics::stacktrace_frame;

// Clang's resume entry for template<std::integral T> application::task application::step(T).
constexpr char constrained_resume[] = "_ZN11application4stepITkSt8integraliEENS_4taskET_.resume";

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

TEST(TaskStacktrace, UnresolvedSymbolsDoNotDisplaceSourceOrApplicationSymbols)
{
  // GNU's demangler can leave Clang's constrained constructors and awaitables in Itanium form.
  std::array const creation{stacktrace_frame{"_ZN5uni205async5AsyncIiEC2EvQnt16is_async_alias_vIT_E", "", 0},
                            stacktrace_frame{"main", "", 0}};
  EXPECT_EQ(select_task_frame(creation, false), nullptr);
  EXPECT_EQ(select_task_frame(creation, true), nullptr);

  std::array const awaiting{
      stacktrace_frame{"_ZN5uni205async15TaskPromiseBase22suspend_task_awaitableITkNS0_13TaskAwaitableENS0_"
                       "10ReadBufferIiEEEEDaNS0_10TaskHandleERT_",
                       "", 0},
      stacktrace_frame{"(anonymous namespace)::sum(ReadBuffer<int>) [clone .resume]", "", 0}};
  EXPECT_EQ(select_task_frame(awaiting, false), &awaiting[1]);

  std::array const located{stacktrace_frame{constrained_resume, "/usr/include/solver/step.hpp", 24}};
  EXPECT_EQ(select_task_frame(located, false), &located[0]);
  EXPECT_TRUE(uni20::diagnostics::stacktrace_function_name(located[0].function).empty());
  std::array const observer{stacktrace_frame{"", "/opt/include/uni20/linalg/dispatch_diagnostics.hpp", 120},
                            stacktrace_frame{"", "/build/uni20/linalg/dispatch_profile.cpp", 80}, located[0]};
  EXPECT_EQ(select_task_frame(observer, false), &observer[2]);
}

TEST(TaskStacktrace, InternalCoroutineBodiesEndTheTaskEvenWithEveryResumeWrapperInlined)
{
  std::array const unresolved_or_internal_bodies{
      stacktrace_frame{"uni20::async::async_binary_op<int>(int)::{lambda(auto:1)#1}::operator()<int>(int) "
                       "[clone .actor] [clone .lto_priv.0]",
                       "", 0},
      stacktrace_frame{"operator() [clone .resume]", "/opt/include/uni20/async/async_ops.hpp", 205},
      stacktrace_frame{constrained_resume, "", 0}};
  for (auto const& body : unresolved_or_internal_bodies)
  {
    std::array const trace{body, stacktrace_frame{"(anonymous namespace)::wait_for_control(Async<int>&)", "", 0}};
    EXPECT_EQ(select_task_frame(trace, false), nullptr) << body.function;
    EXPECT_EQ(select_task_frame(trace, true), nullptr) << body.function;
  }

  // Some line tables drop the clone suffix, leaving only the dispatch loop as a recognizable boundary.
  std::array const loop{stacktrace_frame{"operator()", "/opt/include/uni20/async/async_ops.hpp", 205},
                        stacktrace_frame{"uni20::async::DebugScheduler::run()", "", 0},
                        stacktrace_frame{"(anonymous namespace)::wait_for_control(Async<int>&)", "", 0}};
  EXPECT_EQ(select_task_frame(loop, false), nullptr);

  // When the parent coroutine creates a task, its executing body can immediately follow an inlined child factory.
  std::array const application{stacktrace_frame{"uni20::async::AsyncTaskPromise::get_return_object()", "", 0},
                               stacktrace_frame{"app::solve() [clone .actor]", "solve.cpp", 24},
                               stacktrace_frame{"(anonymous namespace)::wait_for_control(Async<int>&)", "", 0}};
  EXPECT_EQ(select_task_frame(application, true), &application[1]);
}
} // namespace
