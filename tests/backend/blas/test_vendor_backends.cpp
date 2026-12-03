#include <uni20/backend/blas/backend_blas.hpp>

#include <uni20/config.hpp>

#include <gtest/gtest.h>
#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/task_arena.h>

#if UNI20_BACKEND_BLIS
#include <blis.h>
#include <oneapi/tbb/parallel_for.h>
#include <thread>
#endif

#if UNI20_BACKEND_MKL
TEST(MKLBackend, ExposesVersionAndThreadControls)
{
  EXPECT_FALSE(uni20::blas::mkl::version_string().empty());
  EXPECT_GT(uni20::blas::mkl::max_threads(), 0);
  EXPECT_GT(uni20::blas::mkl::max_threads(uni20::blas::mkl::Domain::blas), 0);
  EXPECT_FALSE(uni20::blas::mkl::threading_layer().empty());
}
#endif

#if UNI20_BACKEND_OPENBLAS
TEST(OpenBLASBackend, ExposesConfigAndThreadControls)
{
  EXPECT_FALSE(uni20::blas::openblas::config().empty());
  EXPECT_FALSE(uni20::blas::openblas::core_name().empty());
  EXPECT_GT(uni20::blas::openblas::num_threads(), 0);
  EXPECT_GT(uni20::blas::openblas::num_procs(), 0);

  auto const mode = uni20::blas::openblas::parallel_mode();
  EXPECT_TRUE(mode == uni20::blas::openblas::ParallelMode::sequential ||
              mode == uni20::blas::openblas::ParallelMode::thread ||
              mode == uni20::blas::openblas::ParallelMode::openmp);
}
#endif

#if UNI20_BACKEND_BLIS

TEST(BLISBackend, NativeApiReportsConfiguredBlasWidth)
{
  EXPECT_EQ(bli_info_get_blas_int_type_size(), sizeof(uni20::blas_int) * 8);
  EXPECT_NE(bli_info_get_version_str(), nullptr);
}

TEST(BLISBackend, DefaultGemmInitializesEachCallingThread)
{
  auto call = [] {
    double const a = 2.0, b = 3.0;
    double c = 0.0;
    uni20::blas::gemm('N', 'N', 1, 1, 1, 1.0, &a, 1, &b, 1, 0.0, &c, 1);
    EXPECT_EQ(c, 6.0);
    EXPECT_EQ(bli_thread_get_num_threads(), 1);
  };
  call();
  std::thread([&] {
    bli_thread_set_num_threads(8);
    call();
  }).join();
  std::thread([&] {
    bli_thread_set_ways(1, 1, 4, 1, 1);
    call();
  }).join();
  oneapi::tbb::task_arena arena(4);
  arena.execute([&] { oneapi::tbb::parallel_for(0, 16, [&](int) { call(); }); });
}

TEST(BLISBackend, ExclusiveGemmLeavesCallingThreadDefaultAtOne)
{
  double const a = 2.0, b = 3.0;
  double c = 0.0;
  oneapi::tbb::task_arena arena(2);
  arena.execute([&] {
    uni20::blas::gemm('N', 'N', 1, 1, 1, 1.0, &a, 1, &b, 1, 0.0, &c, 1,
                      {.exclusive_arena = true, .parallel_threshold = 1});
  });
  EXPECT_EQ(c, 6.0);
  EXPECT_EQ(bli_thread_get_num_threads(), 1);
}
#endif

TEST(BlasThreading, UsesOnlyAnExplicitExclusiveArenaForLargeCalls)
{
  namespace tbb = oneapi::tbb;
  using uni20::blas::detail::call_threads;
  uni20::blas::CallOptions const exclusive{.exclusive_arena = true, .parallel_threshold = 1024};
  tbb::global_control limit(tbb::global_control::max_allowed_parallelism, 2);
  tbb::task_arena serial(1);
  serial.execute([&] { EXPECT_EQ(call_threads(exclusive, 32, 32), 1); });
  // oneTBB may keep the application thread attached to its implicit arena.
  // The completed execute grants no budget to subsequent default calls.
  EXPECT_EQ(call_threads({}, 1024, 1024, 1024), 1);

  tbb::task_arena arena(4);
  arena.execute([&] {
    EXPECT_EQ(call_threads({}, 1024, 1024, 1024), 1);
    EXPECT_EQ(call_threads(exclusive, 10, 10, 10), 1);
    EXPECT_EQ(call_threads(exclusive, 0, 1024, 1024), 1);
#if UNI20_BACKEND_BLIS || UNI20_BACKEND_MKL
    EXPECT_EQ(call_threads(exclusive, 32, 32), 2);
    serial.execute([&] { EXPECT_EQ(call_threads(exclusive, 32, 32), 1); });
#else
    EXPECT_EQ(call_threads(exclusive, 32, 32), 1);
#endif
  });
}
