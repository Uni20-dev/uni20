#pragma once

#include "mpreal.hpp"
#if !UNI20_HAS_MPREAL
#error "uni20/core/mpcomplex.hpp requires UNI20_ENABLE_MPREAL=ON (GMP, MPFR and MPC)"
#endif
#include <mpc.h>

namespace uni20
{
namespace detail
{
struct mpcomplex_access;
struct exact_complex
{
    exact_rational re;
    exact_rational im;
};
struct mpc_value
{
    mpc_t value{};
    bool initialized = false;
    explicit mpc_value(Precision p)
    {
      require_mpfr_tls();
      mpc_init2(value, mpfr_precision(p));
      initialized = true;
      mpc_set_ui(value, 0, MPC_RNDNN);
    }
    mpc_value(mpc_value const& other) : mpc_value(Precision::bits(mpc_get_prec(other.value)))
    {
      mpc_set(value, other.value, MPC_RNDNN);
    }
    mpc_value(mpc_value&& other) noexcept
    {
      std::swap(value[0], other.value[0]);
      std::swap(initialized, other.initialized);
    }
    mpc_value& operator=(mpc_value other) noexcept
    {
      std::swap(value[0], other.value[0]);
      std::swap(initialized, other.initialized);
      return *this;
    }
    ~mpc_value()
    {
      if (initialized) mpc_clear(value);
    }
};
} // namespace detail

/// \brief Exact rational complex value or owning finite-precision MPC approximation.
/// \details Both components are exact, or both have the same finite precision.
///          An exact component combined with an approximate component converts at
///          that component's precision. Arithmetic is eager; finite operations
///          round to nearest, ties to even. Default construction is exact zero.
///          An element of a tensor keeps the precision its tensor declares; see
///          `operator=`.
class mpcomplex {
  public:
    using value_type = mpreal;
    /// \brief Construct exact complex zero.
    mpcomplex() : value_(std::in_place_type<detail::exact_complex>) {}
    /// \brief Construct an unset placeholder for overwrite storage.
    explicit mpcomplex(uninitialized_t) noexcept : value_(std::monostate{}) {}
    explicit mpcomplex(Precision p) : mpcomplex(uninitialized)
    {
      if (p.is_exact())
        value_.emplace<detail::exact_complex>();
      else
        value_.emplace<detail::mpc_value>(p);
    }
    /// \brief Construct components at explicit precision, or retain two exact components.
    mpcomplex(mpreal const& re, mpreal const& im, Precision p) : mpcomplex(p)
    {
      if (p.is_exact())
      {
        if (!re.precision().is_exact() || !im.precision().is_exact())
          throw std::invalid_argument("complex<mpreal>: an approximation cannot be reclassified as exact");
        value_ = detail::exact_complex{re.exact_value(), im.exact_value()};
      }
      else
      {
        re.copy_to(mpc_realref(this->approximate()));
        im.copy_to(mpc_imagref(this->approximate()));
      }
    }
    mpcomplex(mpreal const& re, mpreal const& im) : mpcomplex(re, im, common_precision(re.precision(), im.precision()))
    {}
    mpcomplex(mpreal const& re) : mpcomplex(re, mpreal{}, re.precision()) {}
    mpcomplex(mpreal const& re, Precision p) : mpcomplex(re, mpreal{}, p) {}
    template <std::integral I>
      requires(!std::same_as<I, bool>)
    explicit mpcomplex(I value) : mpcomplex(mpreal(value))
    {}
    explicit mpcomplex(exact_rational const& value) : mpcomplex(mpreal(value)) {}
    explicit mpcomplex(decimal_literal value) : mpcomplex(mpreal(value)) {}
    template <std::integral I>
      requires(!std::same_as<I, bool>)
    mpcomplex(I value, Precision p) : mpcomplex(mpreal(value, p))
    {}
    mpcomplex(exact_rational const& value, Precision p) : mpcomplex(mpreal(value, p)) {}
    mpcomplex(decimal_literal value, Precision p) : mpcomplex(mpreal(value, p)) {}
    mpcomplex(std::string_view re, std::string_view im, Precision p) : mpcomplex(mpreal(re, p), mpreal(im, p)) {}
    mpcomplex(mpcomplex const& other, Precision p) : mpcomplex(p)
    {
      other.require_value();
      if (p.is_exact())
      {
        if (!other.is_exact())
          throw std::invalid_argument("complex<mpreal>: an approximation cannot be reclassified as exact");
        value_ = std::get<detail::exact_complex>(other.value_);
      }
      else
        other.copy_to(this->approximate());
    }
    /// \brief Copy a valid borrowed MPC value at finite component precision.
    /// \pre value points to an initialized MPC object during this call.
    explicit mpcomplex(mpc_srcptr value, Precision p) : mpcomplex(p) { mpc_set(this->approximate(), value, MPC_RNDNN); }
    /// \brief Copy a value. The copy is an ordinary value, also when the source is a tensor element.
    mpcomplex(mpcomplex const& other) : value_(other.value_) {}
    /// \brief Transfer ownership, leaving the source unset.
    /// \details The new object is an ordinary value. A source that is a tensor element keeps the
    ///          precision declared by its tensor.
    mpcomplex(mpcomplex&& other) noexcept : value_(std::move(other.value_)) { other.value_.emplace<std::monostate>(); }
    /// \brief Assign a value.
    /// \details An ordinary value adopts the source state and precision. A tensor element keeps
    ///          the precision declared by its tensor: an exact value is rounded into it, to
    ///          nearest, and a value of that precision is stored. Assigning an unset value
    ///          leaves the destination unset.
    /// \throws std::invalid_argument If the destination is a tensor element and the source has
    ///         another finite precision, or is an approximation while the tensor is exact. The
    ///         destination is unchanged.
    mpcomplex& operator=(mpcomplex const& other)
    {
      if (declared_ == no_declared_precision)
      {
        auto copy = other.value_;
        value_.swap(copy);
      }
      else
        this->store(other);
      return *this;
    }
    /// \copydoc operator=(mpcomplex const&)
    /// \details The source is left unset. A source already at the declared precision hands over
    ///          its payload.
    mpcomplex& operator=(mpcomplex&& other)
    {
      if (this == &other) return *this;
      if (declared_ == no_declared_precision || this->has_declared_state(other))
        value_.swap(other.value_);
      else
        this->store(other);
      other.value_.emplace<std::monostate>();
      return *this;
    }
    /// \brief Exchange two values. A tensor element keeps the precision declared by its tensor.
    /// \throws std::invalid_argument If a value cannot be stored at the other's declared
    ///         precision. Neither value changes.
    void swap(mpcomplex& other)
    {
      if (declared_ == no_declared_precision && other.declared_ == no_declared_precision)
      {
        value_.swap(other.value_);
        return;
      }
      if (!this->accepts(other) || !other.accepts(*this))
        throw std::invalid_argument("complex<mpreal>: swap would change the precision of a tensor element");
      mpcomplex mine(std::move(*this));
      *this = std::move(other);
      other = std::move(mine);
    }
    /// \brief Exchange two values through the member `swap`, which checks before it changes anything.
    /// \details Found by argument-dependent lookup, so `std::ranges::swap`, `using std::swap; swap(a, b)`
    ///          and the standard algorithms use it. A qualified `std::swap(a, b)` does not: it moves
    ///          the first value out before it assigns, so if the assignment is rejected a tensor
    ///          element is left unset.
    friend void swap(mpcomplex& a, mpcomplex& b) { a.swap(b); }
    /// \brief Precision declared by the tensor that owns this element; empty for an ordinary value.
    std::optional<Precision> declared_precision() const noexcept
    {
      if (declared_ == no_declared_precision) return std::nullopt;
      return declared_ == 0 ? Precision::exact() : Precision::bits(declared_);
    }
    /// \brief Whether this object holds exact or approximate numerical components.
    bool initialized() const noexcept { return !std::holds_alternative<std::monostate>(value_); }
    /// \brief Whether both components are exact rationals.
    bool is_exact() const noexcept { return std::holds_alternative<detail::exact_complex>(value_); }
    Precision precision() const
    {
      this->require_value();
      return this->is_exact() ? Precision::exact() : Precision::bits(mpc_get_prec(this->native_handle()));
    }
    /// \brief Borrow an approximate MPC value; exact and unset states reject native access.
    mpc_srcptr native_handle() const
    {
      this->require_value();
      if (this->is_exact())
        throw std::logic_error("complex<mpreal>: exact value needs finite precision before MPC access");
      return std::get<detail::mpc_value>(value_).value;
    }
    /// \brief Round into an initialized MPC destination at its existing component precisions.
    void copy_to(mpc_ptr destination) const
    {
      this->require_value();
      if (this->is_exact())
      {
        auto const& q = std::get<detail::exact_complex>(value_);
        mpfr_set_q(mpc_realref(destination), q.re.native_handle(), MPFR_RNDN);
        mpfr_set_q(mpc_imagref(destination), q.im.native_handle(), MPFR_RNDN);
      }
      else
        mpc_set(destination, this->native_handle(), MPC_RNDNN);
    }
    mpcomplex at(Precision p) const { return mpcomplex(*this, p); }
    /// \brief Return an owning component with the same exact/approximate state.
    mpreal real() const
    {
      if (this->is_exact()) return mpreal(std::get<detail::exact_complex>(value_).re);
      return mpreal(mpc_realref(this->native_handle()), this->precision());
    }
    mpreal imag() const
    {
      if (this->is_exact()) return mpreal(std::get<detail::exact_complex>(value_).im);
      return mpreal(mpc_imagref(this->native_handle()), this->precision());
    }
    /// \brief Replace a component, preserving finite precision or adopting the first approximate component's precision.
    void real(mpreal const& re)
    {
      auto p = this->precision();
      if (p.is_exact())
        *this = mpcomplex(re, this->imag());
      else
        re.copy_to(mpc_realref(this->approximate()));
    }
    void imag(mpreal const& im)
    {
      auto p = this->precision();
      if (p.is_exact())
        *this = mpcomplex(this->real(), im);
      else
        im.copy_to(mpc_imagref(this->approximate()));
    }
    mpcomplex& operator+=(mpcomplex const& rhs);
    mpcomplex& operator-=(mpcomplex const& rhs);
    mpcomplex& operator*=(mpcomplex const& rhs);
    mpcomplex& operator/=(mpcomplex const& rhs);
    mpcomplex& operator+=(exact_rational const& rhs);
    mpcomplex& operator-=(exact_rational const& rhs);
    mpcomplex& operator*=(exact_rational const& rhs);
    mpcomplex& operator/=(exact_rational const& rhs);

  private:
    friend struct detail::mpcomplex_access;
    explicit mpcomplex(detail::exact_complex q) : value_(std::move(q)) {}
    void require_value() const
    {
      if (!this->initialized()) throw std::logic_error("complex<mpreal>: numerical use of an unset value");
    }
    mpc_ptr approximate()
    {
      (void)this->native_handle();
      return std::get<detail::mpc_value>(value_).value;
    }
    friend struct detail::element_precision_access;
    // Bit count declared by the owning tensor, 0 for an exact tensor, or no_declared_precision.
    static constexpr Precision::bit_count_type no_declared_precision = -1;
    // Whether v already has the state this element must hold.
    bool has_declared_state(mpcomplex const& v) const noexcept
    {
      if (!v.initialized()) return false;
      if (v.is_exact()) return declared_ == 0;
      return mpc_get_prec(std::get<detail::mpc_value>(v.value_).value) == declared_;
    }
    // Whether v can be assigned to this object.
    bool accepts(mpcomplex const& v) const noexcept
    {
      if (declared_ == no_declared_precision || !v.initialized() || v.is_exact()) return true;
      return declared_ != 0 && mpc_get_prec(std::get<detail::mpc_value>(v.value_).value) == declared_;
    }
    // Assign to a tensor element. An exact value is rounded once, to nearest, into a finite
    // declared precision. Every check precedes the first change.
    void store(mpcomplex const& v)
    {
      if (!v.initialized())
      {
        value_.emplace<std::monostate>();
        return;
      }
      if (declared_ == 0)
      {
        if (!v.is_exact())
          throw std::invalid_argument("complex<mpreal>: an element of an exact tensor cannot hold an approximation");
        auto copy = v.value_;
        value_.swap(copy);
        return;
      }
      if (!v.is_exact() && mpc_get_prec(std::get<detail::mpc_value>(v.value_).value) != declared_)
        throw std::invalid_argument(
            "complex<mpreal>: a tensor element keeps the precision of its tensor; convert the value with at(p) first");
      auto* current = std::get_if<detail::mpc_value>(&value_);
      if (current == nullptr)
      {
        value_.emplace<detail::mpc_value>(Precision::bits(declared_));
        current = &std::get<detail::mpc_value>(value_);
      }
      v.copy_to(current->value);
    }
    std::variant<std::monostate, detail::exact_complex, detail::mpc_value> value_;
    Precision::bit_count_type declared_ = no_declared_precision;
};

namespace detail
{
struct mpcomplex_access
{
    template <auto Operation> static mpcomplex unary(mpcomplex const& x, Precision p)
    {
      (void)p.bit_count();
      return unary<Operation>(x.at(p));
    }
    template <auto Operation> static mpcomplex binary(mpcomplex const& x, mpcomplex const& y, Precision p)
    {
      (void)p.bit_count();
      return binary<Operation>(x.at(p), y.at(p));
    }
    template <auto Operation> static mpreal real_result(mpcomplex const& x, Precision p)
    {
      (void)p.bit_count();
      return real_result<Operation>(x.at(p));
    }

    static mpcomplex exact_sqrt(mpcomplex const& x)
    {
      auto const& q = std::get<exact_complex>(x.value_);
      auto magnitude = uni20::sqrt(q.re * q.re + q.im * q.im);
      auto re = uni20::sqrt((magnitude + q.re) / 2);
      auto im = uni20::sqrt((magnitude - q.re) / 2);
      // Exact zero has no sign: the principal root uses the upper cut side.
      if (q.im < 0) im = -im;
      return mpcomplex(exact_complex{std::move(re), std::move(im)});
    }
    template <auto Operation> static mpcomplex unary(mpcomplex const& x)
    {
      auto p = x.precision();
      if (p.is_exact())
      {
        auto const& q = std::get<exact_complex>(x.value_);
        if constexpr (same_function_v<Operation, mpc_neg>)
          return mpcomplex(exact_complex{-q.re, -q.im});
        else if constexpr (same_function_v<Operation, mpc_conj>)
          return mpcomplex(exact_complex{q.re, -q.im});
        else if constexpr (same_function_v<Operation, mpc_sqrt>)
          return exact_sqrt(x);
        else
        {
          if constexpr (same_function_v<Operation, mpc_exp> || same_function_v<Operation, mpc_cos> ||
                        same_function_v<Operation, mpc_cosh>)
          {
            if (q.re == 0 && q.im == 0) return mpcomplex{1};
          }
          else if constexpr (same_function_v<Operation, mpc_log> || same_function_v<Operation, mpc_acosh>)
          {
            if (q.re == 1 && q.im == 0) return mpcomplex{};
          }
          else if constexpr (same_function_v<Operation, mpc_sin> || same_function_v<Operation, mpc_sinh>)
          {
            if (q.re == 0 && q.im == 0) return mpcomplex{};
          }
          throw std::logic_error("complex<mpreal>: elementary function requires finite working precision");
        }
      }
      mpcomplex out(p);
      Operation(out.approximate(), x.native_handle(), MPC_RNDNN);
      return out;
    }
    template <auto Operation> static mpcomplex mixed_finite(mpcomplex const& a, mpcomplex const& b, Precision p)
    {
      auto ar = a.real(), ai = a.imag(), br = b.real(), bi = b.imag();
      if constexpr (same_function_v<Operation, mpc_add>)
        return mpcomplex(ar + br, ai + bi, p);
      else if constexpr (same_function_v<Operation, mpc_sub>)
        return mpcomplex(ar - br, ai - bi, p);
      else
      {
        if (!mpreal_access::can_expand_rational(ar) || !mpreal_access::can_expand_rational(ai) ||
            !mpreal_access::can_expand_rational(br) || !mpreal_access::can_expand_rational(bi))
        {
          auto xr = mpreal_access::stored_scaled(ar), xi = mpreal_access::stored_scaled(ai);
          auto yr = mpreal_access::stored_scaled(br), yi = mpreal_access::stored_scaled(bi);
          auto rr = xr * yr, ii = xi * yi, ri = xr * yi, ir = xi * yr;
          mpcomplex result(p);
          if constexpr (same_function_v<Operation, mpc_mul>)
          {
            scaled_rational_ratio({rr, -ii, {exact_rational{1}, 0}, {}}).round_to(mpc_realref(result.approximate()));
            scaled_rational_ratio({ri, ir, {exact_rational{1}, 0}, {}}).round_to(mpc_imagref(result.approximate()));
          }
          else
          {
            auto dr = yr * yr, di = yi * yi;
            scaled_rational_ratio({rr, ii, dr, di}).round_to(mpc_realref(result.approximate()));
            scaled_rational_ratio({ir, -ri, dr, di}).round_to(mpc_imagref(result.approximate()));
          }
          // Cancellation produces +0. Two zero products preserve the same sign
          // rules as the ordinary rational path; underflow signs stay intact.
          bool const rr_negative = signbit(ar) != signbit(br), ii_negative = signbit(ai) != signbit(bi);
          bool const ri_negative = signbit(ar) != signbit(bi), ir_negative = signbit(ai) != signbit(br);
          if (rr.coefficient == 0 && ii.coefficient == 0)
            mpfr_set_zero(mpc_realref(result.approximate()),
                          (rr_negative && (same_function_v<Operation, mpc_mul> ? !ii_negative : ii_negative)) ? -1 : 1);
          if (ri.coefficient == 0 && ir.coefficient == 0)
            mpfr_set_zero(mpc_imagref(result.approximate()),
                          (ir_negative && (same_function_v<Operation, mpc_mul> ? ri_negative : !ri_negative)) ? -1 : 1);
          return result;
        }
        auto xr = mpreal_access::stored_rational(ar), xi = mpreal_access::stored_rational(ai);
        auto yr = mpreal_access::stored_rational(br), yi = mpreal_access::stored_rational(bi);
        // Form each component exactly before its single final rounding. Keep
        // signed-zero rules from the component products: rational zero alone
        // does not distinguish the two sides of a complex branch cut.
        auto rr = xr * yr, ii = xi * yi, ri = xr * yi, ir = xi * yr;
        bool const rr_negative = signbit(ar) != signbit(br);
        bool const ii_negative = signbit(ai) != signbit(bi);
        bool const ri_negative = signbit(ar) != signbit(bi);
        bool const ir_negative = signbit(ai) != signbit(br);
        exact_complex value;
        bool re_negative_zero, im_negative_zero;
        if constexpr (same_function_v<Operation, mpc_mul>)
        {
          value = {rr - ii, ri + ir};
          re_negative_zero = rr == 0 && ii == 0 && rr_negative && !ii_negative;
          im_negative_zero = ri == 0 && ir == 0 && ri_negative && ir_negative;
        }
        else
        {
          auto d = yr * yr + yi * yi;
          value = {(rr + ii) / d, (ir - ri) / d};
          re_negative_zero = rr == 0 && ii == 0 && rr_negative && ii_negative;
          im_negative_zero = ir == 0 && ri == 0 && ir_negative && !ri_negative;
        }
        mpcomplex result(value);
        result = result.at(p);
        if (value.re == 0) mpfr_set_zero(mpc_realref(result.approximate()), re_negative_zero ? -1 : 1);
        if (value.im == 0) mpfr_set_zero(mpc_imagref(result.approximate()), im_negative_zero ? -1 : 1);
        return result;
      }
    }

    template <auto Operation> static mpcomplex binary(mpcomplex const& a, mpcomplex const& b)
    {
      auto p = common_precision(a.precision(), b.precision());
      if (p.is_exact())
      {
        auto const& x = std::get<exact_complex>(a.value_);
        auto const& y = std::get<exact_complex>(b.value_);
        if constexpr (same_function_v<Operation, mpc_add>)
          return mpcomplex(exact_complex{x.re + y.re, x.im + y.im});
        else if constexpr (same_function_v<Operation, mpc_sub>)
          return mpcomplex(exact_complex{x.re - y.re, x.im - y.im});
        else if constexpr (same_function_v<Operation, mpc_mul>)
          return mpcomplex(exact_complex{x.re * y.re - x.im * y.im, x.re * y.im + x.im * y.re});
        else if constexpr (same_function_v<Operation, mpc_div>)
        {
          auto d = y.re * y.re + y.im * y.im;
          return mpcomplex(exact_complex{(x.re * y.re + x.im * y.im) / d, (x.im * y.re - x.re * y.im) / d});
        }
        else
        {
          if constexpr (same_function_v<Operation, mpc_pow>)
          {
            if (y.im == 0)
            {
              auto exponent = y.re.native_handle();
              if (mpz_cmp_ui(mpq_denref(exponent), 1) == 0) return integer_power(a, mpq_numref(exponent));
              if (mpz_cmp_ui(mpq_denref(exponent), 2) == 0) return integer_power(exact_sqrt(a), mpq_numref(exponent));
              if (x.im == 0 && x.re >= 0) return mpcomplex(uni20::pow(x.re, y.re));
            }
            if (x.re == 1 && x.im == 0) return mpcomplex{1};
          }
          throw std::logic_error("complex<mpreal>: elementary function requires finite working precision");
        }
      }
      if constexpr (same_function_v<Operation, mpc_add> || same_function_v<Operation, mpc_sub> ||
                    same_function_v<Operation, mpc_mul> || same_function_v<Operation, mpc_div>)
      {
        if (a.is_exact() != b.is_exact())
        {
          auto const& approximate = a.is_exact() ? b : a;
          auto native = approximate.native_handle();
          bool const finite = mpfr_number_p(mpc_realref(native)) && mpfr_number_p(mpc_imagref(native));
          if (finite && (!same_function_v<Operation, mpc_div> || b.real() != 0 || b.imag() != 0))
            return mixed_finite<Operation>(a, b, p);
        }
      }
      mpcomplex av(uninitialized), bv(uninitialized);
      if (a.is_exact()) av = a.at(p);
      if (b.is_exact()) bv = b.at(p);
      mpcomplex out(p);
      Operation(out.approximate(), a.is_exact() ? av.native_handle() : a.native_handle(),
                b.is_exact() ? bv.native_handle() : b.native_handle(), MPC_RNDNN);
      return out;
    }
    template <auto Operation> static mpcomplex& assign(mpcomplex& a, mpcomplex const& b)
    {
      if (!a.is_exact() && !b.is_exact())
      {
        (void)common_precision(a.precision(), b.precision());
        Operation(a.approximate(), a.native_handle(), b.native_handle(), MPC_RNDNN);
      }
      else
        a = binary<Operation>(a, b);
      return a;
    }
    template <auto Operation> static mpreal real_result(mpcomplex const& x)
    {
      auto p = x.precision();
      if (p.is_exact())
      {
        if constexpr (same_function_v<Operation, mpc_norm>)
        {
          auto const& q = std::get<exact_complex>(x.value_);
          return mpreal(q.re * q.re + q.im * q.im);
        }
        else
        {
          auto const& q = std::get<exact_complex>(x.value_);
          if constexpr (same_function_v<Operation, mpc_abs>)
            return mpreal(uni20::sqrt(q.re * q.re + q.im * q.im));
          else if constexpr (same_function_v<Operation, mpc_arg>)
            if (q.im == 0 && q.re > 0) return mpreal{};
          throw std::logic_error("complex<mpreal>: elementary function requires finite working precision");
        }
      }
      mpreal out(p);
      Operation(out.approximate(), x.native_handle(), MPFR_RNDN);
      return out;
    }
};
} // namespace detail

inline mpcomplex operator+(mpcomplex const& a, mpcomplex const& b)
{
  return detail::mpcomplex_access::binary<mpc_add>(a, b);
}
inline mpcomplex operator-(mpcomplex const& a, mpcomplex const& b)
{
  return detail::mpcomplex_access::binary<mpc_sub>(a, b);
}
inline mpcomplex operator*(mpcomplex const& a, mpcomplex const& b)
{
  return detail::mpcomplex_access::binary<mpc_mul>(a, b);
}
inline mpcomplex operator/(mpcomplex const& a, mpcomplex const& b)
{
  return detail::mpcomplex_access::binary<mpc_div>(a, b);
}
inline mpcomplex operator-(mpcomplex const& x) { return detail::mpcomplex_access::unary<mpc_neg>(x); }
inline mpcomplex operator+(mpcomplex const& x)
{
  (void)x.precision();
  return x;
}
inline mpcomplex& mpcomplex::operator+=(mpcomplex const& rhs)
{
  return detail::mpcomplex_access::assign<mpc_add>(*this, rhs);
}
inline mpcomplex& mpcomplex::operator-=(mpcomplex const& rhs)
{
  return detail::mpcomplex_access::assign<mpc_sub>(*this, rhs);
}
inline mpcomplex& mpcomplex::operator*=(mpcomplex const& rhs)
{
  return detail::mpcomplex_access::assign<mpc_mul>(*this, rhs);
}
inline mpcomplex& mpcomplex::operator/=(mpcomplex const& rhs)
{
  return detail::mpcomplex_access::assign<mpc_div>(*this, rhs);
}

inline mpcomplex operator+(mpcomplex const& a, exact_rational const& b) { return a + mpcomplex(b); }
inline mpcomplex operator-(mpcomplex const& a, exact_rational const& b) { return a - mpcomplex(b); }
inline mpcomplex operator*(mpcomplex const& a, exact_rational const& b) { return a * mpcomplex(b); }
inline mpcomplex operator/(mpcomplex const& a, exact_rational const& b) { return a / mpcomplex(b); }
inline mpcomplex operator+(exact_rational const& a, mpcomplex const& b) { return mpcomplex(a) + b; }
inline mpcomplex operator-(exact_rational const& a, mpcomplex const& b) { return mpcomplex(a) - b; }
inline mpcomplex operator*(exact_rational const& a, mpcomplex const& b) { return mpcomplex(a) * b; }
inline mpcomplex operator/(exact_rational const& a, mpcomplex const& b) { return mpcomplex(a) / b; }
inline mpcomplex& mpcomplex::operator+=(exact_rational const& rhs) { return *this += mpcomplex(rhs); }
inline mpcomplex& mpcomplex::operator-=(exact_rational const& rhs) { return *this -= mpcomplex(rhs); }
inline mpcomplex& mpcomplex::operator*=(exact_rational const& rhs) { return *this *= mpcomplex(rhs); }
inline mpcomplex& mpcomplex::operator/=(exact_rational const& rhs) { return *this /= mpcomplex(rhs); }

inline bool operator==(mpcomplex const& a, mpcomplex const& b) { return a.real() == b.real() && a.imag() == b.imag(); }
inline bool operator==(mpcomplex const& a, exact_rational const& b) { return a.real() == b && a.imag() == 0; }
inline mpcomplex conj(mpcomplex const& z) { return detail::mpcomplex_access::unary<mpc_conj>(z); }
inline mpreal abs(mpcomplex const& z) { return detail::mpcomplex_access::real_result<mpc_abs>(z); }
inline mpreal norm(mpcomplex const& z) { return detail::mpcomplex_access::real_result<mpc_norm>(z); }
inline mpreal arg(mpcomplex const& z) { return detail::mpcomplex_access::real_result<mpc_arg>(z); }
inline mpreal real(mpcomplex const& z) { return z.real(); }
inline mpreal imag(mpcomplex const& z) { return z.imag(); }
inline bool isfinite(mpcomplex const& z) { return isfinite(z.real()) && isfinite(z.imag()); }
inline bool isnan(mpcomplex const& z) { return isnan(z.real()) || isnan(z.imag()); }
inline bool isinf(mpcomplex const& z) { return isinf(z.real()) || isinf(z.imag()); }
/// \brief Principal square root, with the sign of imaginary zero selecting the cut side.
inline mpcomplex sqrt(mpcomplex const& z) { return detail::mpcomplex_access::unary<mpc_sqrt>(z); }
inline mpcomplex exp(mpcomplex const& z) { return detail::mpcomplex_access::unary<mpc_exp>(z); }
/// \brief Principal logarithm, with the sign of imaginary zero selecting the cut side.
inline mpcomplex log(mpcomplex const& z) { return detail::mpcomplex_access::unary<mpc_log>(z); }
inline mpcomplex sin(mpcomplex const& z) { return detail::mpcomplex_access::unary<mpc_sin>(z); }
inline mpcomplex cos(mpcomplex const& z) { return detail::mpcomplex_access::unary<mpc_cos>(z); }
/// \brief Principal inverse tangent; real signed zero selects the imaginary-axis cut side.
/// \details Exact zero remains exact; other exact inputs require finite operation precision.
inline mpcomplex atan(mpcomplex const& z)
{
  if (z.is_exact() && z == 0) return z;
  return detail::mpcomplex_access::unary<mpc_atan>(z);
}
/// \brief Hyperbolic sine at the input precision; exact zero remains exact.
inline mpcomplex sinh(mpcomplex const& z) { return detail::mpcomplex_access::unary<mpc_sinh>(z); }
/// \brief Hyperbolic cosine at the input precision; exact zero returns exact one.
inline mpcomplex cosh(mpcomplex const& z) { return detail::mpcomplex_access::unary<mpc_cosh>(z); }
/// \brief Principal inverse hyperbolic cosine, with imaginary signed zero selecting the cut side.
/// \details Exact one returns exact zero; other exact arguments require an explicit finite precision.
inline mpcomplex acosh(mpcomplex const& z) { return detail::mpcomplex_access::unary<mpc_acosh>(z); }
inline mpcomplex pow(mpcomplex const& a, mpcomplex const& b) { return detail::mpcomplex_access::binary<mpc_pow>(a, b); }
/// \brief Evaluate `sqrt(z.at(p))`, returning an approximation at finite precision p.
/// \details MPC's principal branches and signed-zero rules apply after input conversion.
/// \throws std::logic_error If p is exact or z is unset.
inline mpcomplex sqrt(mpcomplex const& z, Precision p) { return detail::mpcomplex_access::unary<mpc_sqrt>(z, p); }
/// \brief Evaluate `exp(z.at(p))`, returning an approximation at finite precision p.
/// \details MPC's principal branches and signed-zero rules apply after input conversion.
/// \throws std::logic_error If p is exact or z is unset.
inline mpcomplex exp(mpcomplex const& z, Precision p) { return detail::mpcomplex_access::unary<mpc_exp>(z, p); }
/// \brief Evaluate `log(z.at(p))`, returning an approximation at finite precision p.
/// \details MPC's principal branches and signed-zero rules apply after input conversion.
/// \throws std::logic_error If p is exact or z is unset.
inline mpcomplex log(mpcomplex const& z, Precision p) { return detail::mpcomplex_access::unary<mpc_log>(z, p); }
/// \brief Evaluate `sin(z.at(p))`, returning an approximation at finite precision p.
/// \details MPC's principal branches and signed-zero rules apply after input conversion.
/// \throws std::logic_error If p is exact or z is unset.
inline mpcomplex sin(mpcomplex const& z, Precision p) { return detail::mpcomplex_access::unary<mpc_sin>(z, p); }
/// \brief Evaluate `cos(z.at(p))`, returning an approximation at finite precision p.
/// \details MPC's principal branches and signed-zero rules apply after input conversion.
/// \throws std::logic_error If p is exact or z is unset.
inline mpcomplex cos(mpcomplex const& z, Precision p) { return detail::mpcomplex_access::unary<mpc_cos>(z, p); }
/// \brief Evaluate the principal inverse tangent of `z.at(p)` at finite precision p.
/// \details MPC's signed-zero branch rules apply after explicit input conversion.
/// \throws std::logic_error If p is exact or z is unset.
inline mpcomplex atan(mpcomplex const& z, Precision p) { return detail::mpcomplex_access::unary<mpc_atan>(z, p); }
/// \brief Evaluate `sinh(z.at(p))`, returning an approximation at finite precision p.
/// \details MPC's principal branches and signed-zero rules apply after input conversion.
/// \throws std::logic_error If p is exact or z is unset.
inline mpcomplex sinh(mpcomplex const& z, Precision p) { return detail::mpcomplex_access::unary<mpc_sinh>(z, p); }
/// \brief Evaluate `cosh(z.at(p))`, returning an approximation at finite precision p.
/// \details MPC's principal branches and signed-zero rules apply after input conversion.
/// \throws std::logic_error If p is exact or z is unset.
inline mpcomplex cosh(mpcomplex const& z, Precision p) { return detail::mpcomplex_access::unary<mpc_cosh>(z, p); }
/// \brief Evaluate `acosh(z.at(p))`, returning an approximation at finite precision p.
/// \details MPC's principal branches and signed-zero rules apply after input conversion.
/// \throws std::logic_error If p is exact or z is unset.
inline mpcomplex acosh(mpcomplex const& z, Precision p) { return detail::mpcomplex_access::unary<mpc_acosh>(z, p); }
/// \brief Evaluate `abs(z.at(p))`, returning an approximation at finite precision p.
/// \details MPC's principal branches and signed-zero rules apply after input conversion.
/// \throws std::logic_error If p is exact or z is unset.
inline mpreal abs(mpcomplex const& z, Precision p) { return detail::mpcomplex_access::real_result<mpc_abs>(z, p); }
/// \brief Evaluate `norm(z.at(p))`, returning an approximation at finite precision p.
/// \details MPC's principal branches and signed-zero rules apply after input conversion.
/// \throws std::logic_error If p is exact or z is unset.
inline mpreal norm(mpcomplex const& z, Precision p) { return detail::mpcomplex_access::real_result<mpc_norm>(z, p); }
/// \brief Evaluate `arg(z.at(p))`, returning an approximation at finite precision p.
/// \details MPC's principal branches and signed-zero rules apply after input conversion.
/// \throws std::logic_error If p is exact or z is unset.
inline mpreal arg(mpcomplex const& z, Precision p) { return detail::mpcomplex_access::real_result<mpc_arg>(z, p); }
/// \brief Evaluate the principal power `pow(a.at(p), b.at(p))` at finite precision p.
/// \throws std::logic_error If p is exact or either operand is unset.
inline mpcomplex pow(mpcomplex const& a, mpcomplex const& b, Precision p)
{
  return detail::mpcomplex_access::binary<mpc_pow>(a, b, p);
}

inline std::ostream& operator<<(std::ostream& out, mpcomplex const& z)
{
  return out << '(' << z.real() << ',' << z.imag() << ')';
}
} // namespace uni20
