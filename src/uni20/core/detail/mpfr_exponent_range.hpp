#pragma once

#include <uni20/config.hpp>

#if UNI20_HAS_MPREAL
#include <mpfr.h>

namespace uni20::detail
{
/// \brief Temporarily use the submitting thread's MPFR exponent range.
/// \pre Both bounds must come from the same valid MPFR context.
/// \warning This scope belongs to one thread and cannot span a scheduler wait.
class ScopedExponentRange {
  public:
    ScopedExponentRange(mpfr_exp_t emin, mpfr_exp_t emax) noexcept : emin_(mpfr_get_emin()), emax_(mpfr_get_emax())
    {
      set(emin, emax);
    }
    ~ScopedExponentRange() { set(emin_, emax_); }
    ScopedExponentRange(ScopedExponentRange const&) = delete;
    ScopedExponentRange& operator=(ScopedExponentRange const&) = delete;

  private:
    static void set(mpfr_exp_t emin, mpfr_exp_t emax) noexcept
    {
      // Expand first so even two disjoint ranges have a valid intermediate range.
      if (emax > mpfr_get_emax()) mpfr_set_emax(emax);
      mpfr_set_emin(emin);
      mpfr_set_emax(emax);
    }
    mpfr_exp_t emin_, emax_;
};
} // namespace uni20::detail
#endif // UNI20_HAS_MPREAL
