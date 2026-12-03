#include <uni20/backend/blas/backend_blas.hpp>

#if UNI20_BACKEND_MKL
#include <mkl_service.h>
#elif UNI20_BACKEND_BLIS
#include <blis.h>
#endif

#include <algorithm>
#include <array>
#include <ctime>
#include <gtest/gtest.h>
#include <oneapi/tbb/task_arena.h>
#include <vector>

namespace
{
double cpu_seconds(clockid_t clock)
{
  timespec sample{};
  EXPECT_EQ(clock_gettime(clock, &sample), 0);
  return sample.tv_sec + sample.tv_nsec * 1e-9;
}

void check_serial_gemm()
{
  constexpr int n = 1024;
  std::vector<double> a(n * n, 1.0), b(n * n, 0.5), c(n * n);

  auto gemm = [&] { uni20::blas::gemm('N', 'N', n, n, n, 1.0, a.data(), n, b.data(), n, 0.0, c.data(), n); };
  gemm(); // Exclude provider initialization and page faults from the measurement.
  // Use the median of three intervals. Some pthreads builds spin down their
  // startup workers during the first interval even after a serial GEMM.
  std::array<double, 3> helper_ratios{};
  for (auto& ratio : helper_ratios)
  {
    auto const process_begin = cpu_seconds(CLOCK_PROCESS_CPUTIME_ID);
    auto const caller_begin = cpu_seconds(CLOCK_THREAD_CPUTIME_ID);
    for (int i = 0; i < 4; ++i)
      gemm();
    auto const caller = cpu_seconds(CLOCK_THREAD_CPUTIME_ID) - caller_begin;
    auto const process = cpu_seconds(CLOCK_PROCESS_CPUTIME_ID) - process_begin;
    ASSERT_GT(caller, 0.0);
    ratio = (process - caller) / caller;
  }
  std::ranges::sort(helper_ratios);
  EXPECT_LT(helper_ratios[1], 0.35);
  EXPECT_TRUE(std::ranges::all_of(c, [](double value) { return value == n * 0.5; }));
}

} // namespace

#if UNI20_BACKEND_MKL
TEST(MKLTbbThreading, DefaultGemmUsesOnlyCallingThreadAndRestoresLocalSetting)
{
  oneapi::tbb::task_arena arena(4);
  arena.execute([] {
    int const previous = mkl_set_num_threads_local(4);
    check_serial_gemm();
    EXPECT_EQ(mkl_get_max_threads(), 4);
    mkl_set_num_threads_local(previous);
  });
}
#elif UNI20_BACKEND_BLIS
TEST(BlisThreading, DefaultGemmUsesOnlyCallingThread)
{
  check_serial_gemm();
  EXPECT_EQ(bli_thread_get_num_threads(), 1);
}
#elif UNI20_BACKEND_OPENBLAS
TEST(OpenBLASThreading, PthreadsGemmUsesOnlyCallingThread)
{
  if (uni20::blas::openblas::parallel_mode() != uni20::blas::openblas::ParallelMode::thread)
    GTEST_SKIP() << "Measures the OpenBLAS pthreads pool";
  oneapi::tbb::task_arena arena(4);
  arena.execute(check_serial_gemm);
  EXPECT_EQ(uni20::blas::openblas::num_threads(), 1);
}
#endif
