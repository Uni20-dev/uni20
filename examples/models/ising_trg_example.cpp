// ising_trg_example.cpp -- the flow of a dense 2D TRG of the square-lattice Ising model.
//
// One flow at a temperature given as T/Tc: step by step, the free energy against Onsager's and
// the two lowest scaling dimensions read from the coarse tensor's transfer matrix, at every even
// step against the exactly solved strip of the same width.  The step itself is dense_trg.hpp;
// the options and destinations are ising_trg_cli.cpp; the checks behind --check are
// ising_trg_checks.cpp.
//
// One step halves the number of sites and turns the lattice by 45 degrees, so a coarse tensor
// stands for 2^k sites after k steps and for an upright 2^(k/2) x 2^(k/2) block when k is even.
// Only then is its transfer matrix that of a periodic strip, and only then is there an exact
// strip to compare with.
//
// --execution=cuda runs the same step on CUDA tensors (fp32 or fp64), in a build with the CUDA,
// cuBLAS and cuSOLVER backends: the option chooses where the model tensor is placed, and every
// operation of the flow then runs where its tensors live.
#include "clock_model.hpp"
#include "dense_trg.hpp"
#include "ising_hotrg_output.hpp"
#include "ising_trg_output.hpp"

#include <uni20/async/debug_scheduler.hpp>
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/core/scalar_io.hpp>

namespace uni20::examples::ising_trg
{
namespace
{
namespace p = presentation;
namespace trg = dense_trg;
namespace hotrg = dense_hotrg;
namespace reference = dense_hotrg::reference;
using p::data_column;

template <Real R> R read_real(std::string_view text, Precision precision)
{
  if constexpr (requires { parse_real<R>(text, precision); })
    return parse_real<R>(text, precision);
  else
    return parse_real<R>(text);
}

template <Real R, class Place = trg::host_place> int run_flow(options const& o, outputs& out, Precision precision)
{
  R const ratio = read_real<R>(o.temperature, precision);
  if (!isfinite(ratio) || ratio <= 0) throw std::invalid_argument("--temperature must be finite and positive");
  R const K = clock_model::critical_coupling<R>(2, precision) / ratio;
  R const exact = trg::onsager_lnz(K, o.onsager_points);
  auto const method = o.svd == "rsvd"     ? trg::split_method::rsvd
                      : o.svd == "dc-svd" ? trg::split_method::dc_svd
                                          : trg::split_method::svd;

  // Above the fixture's precision, exact decimal reference values are displayed with at most 100
  // significant digits, never extra binary-rounding digits.  The cut, the error against Onsager
  // and the imaginary part are error measures, shown to three significant digits; ln Z/N and the
  // scaling dimensions keep the working precision, which the columns declare so that a streaming
  // terminal lays them out for it from the first row.
  int const reference_digits = precision.bit_count() > 332 ? 100 : -1;
  auto flow = p::make_data_table("TRG flow", p::data_table_options{.retain = p::retention::none},
                                 data_column<int>("log2_sites").label("log2(sites)"),
                                 data_column<index_type>("bond").label("Bond"),
                                 data_column<R>("discarded").label("Cut").scientific(2),
                                 data_column<R>("lnz_per_site").label("ln Z/N").working_precision(precision),
                                 data_column<R>("onsager_relative_error").label("vs Onsager").scientific(2),
                                 data_column<std::optional<R>>("x1").label("X_1").working_precision(precision),
                                 data_column<std::optional<R>>("exact_x1")
                                     .label("Exact X_1")
                                     .general(reference_digits)
                                     .working_precision(precision),
                                 data_column<std::optional<R>>("x2").label("X_2").working_precision(precision),
                                 data_column<std::optional<R>>("exact_x2")
                                     .label("Exact X_2")
                                     .general(reference_digits)
                                     .working_precision(precision),
                                 data_column<R>("imaginary").label("Imaginary").scientific(2));
  out.session.attach(flow, "flow");
  auto const record = trg::flow<Place>(
      clock_model::charge_vertex(2, K), o.bond, o.steps,
      [&](auto const& r, auto const& t) {
        auto const i = r.log2_sites.size() - 1;
        int const exponent = r.log2_sites[i];
        auto const spectrum = trg::ring_levels(t);
        auto const X = trg::scaling_dimensions(spectrum.eigenvalues);
        // Only an upright block closes into a periodic strip.
        auto const* expected = exponent % 2 == 0 ? reference::find(exponent / 2, ratio) : nullptr;
        auto level = [&](std::size_t n) { return n < X.size() ? std::optional<R>(X[n]) : std::nullopt; };
        auto reference_level = [&](std::size_t n) {
          return expected ? std::optional<R>(hotrg::displayed_reference<R>(expected->scaling_dimensions[n], precision))
                          : std::nullopt;
        };
        flow.append(exponent, std::max(r.bond_y[i], r.bond_x[i]), r.discarded[i], r.lnz[i],
                    R((r.lnz[i] - exact) / exact), level(1), reference_level(1), level(2), reference_level(2),
                    spectrum.imaginary);
      },
      {.method = method, .seed = o.seed, .oversampling = o.oversampling, .power_iterations = o.power_iterations});
  flow.finish({{"unit_lnz", format_scalar(record.unit_lnz)}, {"onsager_lnz", format_scalar(exact)}});

  // What each cut kept and discarded, and the scale each step removed.
  auto cuts = p::make_data_table("Cuts", data_column<int>("log2_sites"), data_column<index_type>("bond_y"),
                                 data_column<index_type>("bond_x"), data_column<R>("discarded").scientific(3),
                                 data_column<R>("gap").scientific(3), data_column<R>("log_norm"));
  double all = 0, contractions = 0, regroup = 0, svd = 0;
  for (std::size_t i = 0; i < record.log2_sites.size(); ++i)
  {
    cuts.append(record.log2_sites[i], record.bond_y[i], record.bond_x[i], record.discarded[i], record.gap[i],
                record.log_norm[i]);
    all += record.seconds[i];
    contractions += record.seconds_contract[i];
    regroup += record.seconds_regroup[i];
    svd += record.seconds_cut[i];
  }
  out.additional(cuts, "cuts");
  cuts.finish();
  auto timing =
      p::make_data_table("Timing", data_column<std::string>("phase"), data_column<double>("seconds").fixed(3));
  timing.append("total", all);
  timing.append("contractions", contractions);
  timing.append("axis regroupings", regroup);
  timing.append("svd of the cuts", svd);
  out.additional(timing, "timing");
  timing.finish();
  return 0;
}

#if UNI20_EXAMPLE_DENSE_HOTRG_DEVICE
// A device in exclusive-process mode that another process holds is visible but not usable.
bool cuda_device_available(int device)
{
  int count = 0;
  if (cudaError_t const status = cudaGetDeviceCount(&count); status != cudaSuccess || device >= count)
  {
    display::failure("ising_trg_example: CUDA device {} is not available ({})", device,
                     status != cudaSuccess ? std::string(cudaGetErrorString(status))
                                           : std::to_string(count) + " devices");
    return false;
  }
  bool const usable = cudaSetDevice(device) == cudaSuccess && cudaFree(nullptr) == cudaSuccess;
  static_cast<void>(cudaGetLastError());
  if (!usable) display::failure("ising_trg_example: CUDA device {} is visible but not usable", device);
  return usable;
}
#endif
} // namespace

void validate(options const& o)
{
  if (o.bits && o.precision != "mpreal") throw std::invalid_argument("--bits requires --precision=mpreal");
  if (o.check && o.precision != "fp64") throw std::invalid_argument("--check runs in fp64");
  if (o.svd == "dc-svd" && (o.precision == "fp80" || o.precision == "mpreal"))
    throw std::invalid_argument("--svd=dc-svd takes --precision=fp32, fp64 or fp128");
  if (o.execution != "cuda") return;
#if UNI20_EXAMPLE_DENSE_HOTRG_DEVICE
  if (o.svd == "dc-svd") throw std::invalid_argument("--svd=dc-svd runs only with --execution=cpu");
  if (o.precision != "fp32" && o.precision != "fp64")
    throw std::invalid_argument("--execution=cuda takes --precision=fp32 or fp64");
#else
  throw std::invalid_argument("--execution=cuda needs a build with the CUDA, cuBLAS and cuSOLVER backends");
#endif
}

int with_execution(options const& o, std::function<int()> const& run)
{
  // Large host matrix products are split into tiles that run on this scheduler.
  async::TbbScheduler scheduler;
  async::ScopedScheduler const use_scheduler(&scheduler);
#if UNI20_EXAMPLE_DENSE_HOTRG_DEVICE
  if (o.execution == "cuda")
  {
    if (!cuda_device_available(o.cuda_device)) return no_cuda_device;
    auto runtime = cuda::initialize(
        {.device_ordinals = std::vector<int>{o.cuda_device}, .default_device = o.cuda_device, .streams_per_device = 4});
    cuda::ScopedDevice const selected(o.cuda_device);
    return run();
  }
#else
  static_cast<void>(o); // validate() has refused --execution=cuda in this build
#endif
  return run();
}

int calculate(options const& o, outputs& out)
{
#if UNI20_EXAMPLE_DENSE_HOTRG_DEVICE
  if (o.execution == "cuda")
    return o.precision == "fp32" ? run_flow<float, trg::device_place>(o, out, native_precision<float>())
                                 : run_flow<double, trg::device_place>(o, out, native_precision<double>());
#endif
  if (o.precision == "fp32") return run_flow<float>(o, out, native_precision<float>());
#if UNI20_HAS_MPLAPACK_FLOAT80
  if (o.precision == "fp80") return run_flow<float80>(o, out, native_precision<float80>());
#endif
#if UNI20_HAS_MPLAPACK_FLOAT128
  if (o.precision == "fp128") return run_flow<float128>(o, out, native_precision<float128>());
#endif
#if UNI20_HAS_MPLAPACK_MPREAL
  if (o.precision == "mpreal") return run_flow<mpreal>(o, out, Precision::bits(o.bits.value_or(128)));
#endif
  return run_flow<double>(o, out, native_precision<double>());
}
} // namespace uni20::examples::ising_trg
