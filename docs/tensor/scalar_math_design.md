# Shared scalar math dispatch

For the opt-in reusable complex special-function context, see
[complex log-Gamma and real-shift ratios](complex_log_gamma.md).

The host scalar-math interface lives in `<uni20/core/math.hpp>`, in namespace
`uni20::math`. It supplies one place for native overload selection and
class-specific argument-dependent lookup (ADL). Algorithms no longer need
Krylov-private math wrappers or their own copies of the lookup idiom.

```cpp
auto magnitude = uni20::math::abs(z);
auto root = uni20::math::sqrt(x);
auto tolerance = uni20::math::sqrt(uni20::numeric_limits<Real>::epsilon(x));

// Exact input, explicit approximation at finite working precision.
auto approximate_root = uni20::math::sqrt(uni20::mpreal{2}, p);
```

## Operations

Each operation below is a stateless callable object. Arguments are read through
const references. Availability depends on the selected scalar implementation;
providing a name does not synthesize a missing scalar operation.

| Operations | Contract |
| --- | --- |
| `abs`, `sqrt`, `cbrt`, `pow`, `hypot` | Magnitude, roots and powers with the scalar implementation's domain and precision rules |
| `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p` | Exponentials and logarithms; dedicated small-argument operations avoid cancellation |
| `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2` | Trigonometric functions in radians |
| `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` | Hyperbolic functions |
| `pown`, `rootn` | Signed 64-bit integer powers and real roots, accepting checked integer source types |
| `floor`, `ceil`, `trunc`, `round`, `round_even` | Integer rounding; ties away for `round`, ties to even for `round_even` |
| `fma`, `fdim`, `fmin`, `fmax`, `copysign` | Fused product/sum, positive difference, extrema, sign transfer |
| `fmod`, `remainder`, `remquo` | Truncating/nearest-even quotient rules; named remainder and signed low three quotient bits |
| `frexp`, `modf`, `ilogb`, `ldexp`, `scalbn` | Named decomposition results, exponent extraction and binary scaling |
| `sincos`, `sinhcosh` | Named owning pairs at one input precision |
| `nextafter`, `next_up`, `next_down` | Adjacent values on the first operand's grid |
| `isfinite`, `isnan`, `isinf`, `signbit` | Real classification with boolean results |
| `real`, `imag` | Read components by value, never expose mutable component references; real/integral values retain their type, and imaginary zero retains runtime precision |
| `conj` | Conjugate complex values; preserve the type of real and integral values |
| `tgamma`, `erf`, `erfc` | Native or MPFR provider evaluation |
| `lgamma`, `lgamma_sign`, `bessel_j`, `bessel_y` | MPFR or detected native providers; native log-Gamma is reentrant and native Bessel absolute order must fit `int` |
| `beta` | MPFR, advertised standard-library providers, or native Gamma-ratio fallback including binary128; native arguments must be positive and of the same type |
| `zeta` | Native Euler–Maclaurin evaluation and reflection at every configured precision, or MPFR |
| `expint` | Native series/continued-fraction/asymptotic implementation at every configured precision, or MPFR |
| `upper_gamma` | Native scaled series/fractions with guarded range evaluation, or MPFR |
| `bessel_i(n,x)`, `bessel_i_scaled(n,x)` | Integer-order modified Bessel I and its exponentially scaled value, with signed-64-bit orders |
| `bessel_i_scaled_sequence(N,x,out)` | Write scaled orders 0 through N into a writable span. All three modified Bessel operations accept a trailing finite `Precision` for MPFR arguments. |
| `airy_ai` | Native guarded series/asymptotics with original-input phase reduction, or MPFR |
| `dilog_real` | Native bounded series and real continuation, or MPFR; real part on x>1 |
| `exp10`, `exp2m1`, `exp10m1`, `log2p1`, `log10p1` | Native or MPFR base-ten and cancellation-safe extensions; typed libc providers for exponentials where available, always compensated portable native logarithms |
| `sincospi` | Owning `sincos_result<Real>` with `sin` and `cos` at π times the argument. Host scalars use their pi-scaled providers. CUDA `float` and `double` use the paired device intrinsic. |
| `sinpi`, `cospi`, `asinpi`, `acospi`, `atanpi`, `atan2pi` | MPFR or native pi-scaled functions; detected libc families or portable argument reduction at the original precision |
| `tanpi` | MPFR, or Uni20's portable native argument reduction, including exact quarter-integers and signed integer zeros; libc `tanpi` is not used |
| `digamma` | Native compensated recurrence/asymptotics/reflection or MPFR; negative nonintegers supported |
| `factorial(n,p)` | MPFR convenience; `uni20::factorial<Real>(n[,p])` explicitly selects native or MPFR result type |
| `agm` | Scaled native iteration or MPFR; native arguments retain the same real type |
| `sec`, `csc`, `cot`, `sech`, `csch`, `coth` | Native or MPFR reciprocal functions; native hyperbolic tails avoid intermediate range loss |
| `compound(x,n)` | Original-input integer power of 1+x; native guarded expansion, and MPFR |

`abs_squared(x)` is a composed function: compute `abs(x)` once and square it.
It adds neither overflow scaling nor extra precision. The root-level
`uni20::isfinite(x)` interface retains its existing complex rule; the new facade
classification entries cover real scalars.
Mutable component access through the existing root-level helpers is separate
from the value-reading `math::real` and `math::imag` interface.

See [MPFR special functions and extensions](mpreal_special_functions.md) for
argument order, named results, domains and exact/finite precision contracts.
See [native special functions](native_special_functions.md) for per-type
provider detection and native order limits.

The interface currently targets host execution. Scalar-math support does not
imply a BLAS/LAPACK provider, a projected Krylov solver, or CUDA support.

## Lookup boundary

For class scalars, the dispatcher calls an unqualified operation from an
isolated helper scope. It does not import standard floating-point overloads
there. Scalar overloads can be free functions in the associated namespace or
hidden friends, including declarations introduced after `math.hpp`.

A deleted variadic fallback matches arguments without conversion. It prevents
an unfamiliar class from acquiring support merely through `operator double()`,
even when a base class or template argument makes `std` an associated namespace.
More specific scalar overloads, including constrained templates, outrank the
fallback. Do not implement an extension solely as an equally generic variadic
catch-all: provide an overload specific to the scalar family.

Native arithmetic uses the corresponding standard overload set or a typed
adapter for Uni20 result shapes and nonstandard operations. For real
arguments, the result's significand and maximum exponent range must be at least
as wide as every real operand's; a missing extension overload cannot be filled
by narrowing. Integer promotions follow the selected standard operation.
Native float32/64/80/128 operations do not use MPFR adapters. A function without
a selected native implementation remains unavailable for those types even
when MPFR is enabled; adding its native implementation is separate work.
For example, `sqrt(4)` returns `double`, whereas `abs(-4)` returns `int`.
`real`, `imag` and `conj` follow their explicit type-preserving rules above.
`copysign` and `nextafter` deliberately retain the first operand's type; sign
and direction operands are not precision budgets. Classification returns `bool`,
exponent extraction returns `int64_t`, and named real result components preserve
the input type. These result categories have separate dispatch checks.

A compiler extension such as `float128` needs explicit native support:
a type alias does not give the underlying fundamental type an associated
namespace. The configured overload must preserve its precision. See the C++
[ADL rules](https://eel.is/c++draft/basic.lookup.argdep).

Unsupported calls are excluded by constraints, so `requires` and
`std::invocable` can check availability. ADL implementations control their own
result type; registering a scalar trait is not required just to supply an
operation. Overload availability does not prove the implementation is correct.

## Precision, exceptions and value semantics

Scalar overloads retain their [exactness and precision policy](scalar_policy.md).
An exact result stays exact when the operation supports it. An all-exact
operation requiring approximation needs explicit finite precision. Trailing
`Precision` arguments are forwarded to supported scalar overloads; the
dispatcher never invents precision, changes defaults or ignores an unsupported
precision argument.

For example, `math::sqrt(mpreal{4})` returns exact two;
`math::sqrt(mpreal{2})` throws; and `math::sqrt(mpreal{2}, p)` approximates at `p`.
`math::sqrt(2.0, p)` is not a supported call. MPFR rounding, fused arithmetic,
selection, remainders, decomposition, scaling and integer powers/roots with a
trailing precision round the result from the original operands. Real `sqrt`
and `cbrt` on exact inputs and `hypot` on two exact inputs also round once.
Other elementary and paired functions convert inputs first. Neighbor
operations first select a grid. See the [utility contracts](mpreal.md#arithmetic-and-numerical-utilities)
for these distinctions and exceptional values.

Native `pown` uses repeated squaring without converting the integer exponent to
a floating type. Its rounding error can accumulate with the exponent; it is not
a correctly rounded provider routine. Native `rootn` uses `sqrt`/`cbrt` for
orders of magnitude two/three, and `pow(abs(x), 1/n)` otherwise, with explicit
real-domain and odd-sign handling. The latter includes rounding of `1/n` in the
native type. Native paired functions call their components independently.
These algorithms retain float80/float128 precision but do not imply MPFR's
correct-rounding guarantees. They do not use an optional MPFR build to change
the behavior of native types.

Ordinary dispatch retains the implementation's applicable `constexpr` and
`noexcept` properties and propagates exceptions. Reading a component by value
can additionally copy it; its exception specification includes that copy.
The facade does not introduce expression templates or retain its arguments.

## Why a separate namespace

Existing `uni20::sqrt(mpreal)`, `uni20::sqrt(mpcomplex)` and exact-constant
operations remain the scalar implementations found through ADL. A generic
forwarding function also named `uni20::sqrt` can itself become an ADL candidate
for Uni20 types and produce recursive lookup or constraints. A callable object
cannot share its namespace and name with those free functions.

`uni20::math::sqrt` separates algorithm calls from scalar overloads without
requiring explicit per-type registration. Importing `std::sqrt` into `uni20`
would extend the known overload set, but qualified root-level calls would still
not discover external overloads through ADL. Explicit per-type registration is
a viable alternative, but would require adapters for external scalar families
that already supply suitable math functions.

## Validation and extension

The shared [numerical precision matrix](../development/numerical_testing.md)
covers real and complex scalar math at each configured precision, using values
that expose narrowing. Core tests cover late hidden friends, templated
overloads, unsupported and conversion-only classes, exception propagation,
component value semantics and exact/explicit-precision operations.

New operations should use the same lookup boundary, with their own result and
precision contract and an independent numerical check. Before using the facade
in device execution, add the applicable host/device annotations and an actual
CUDA compilation probe; annotation alone does not establish device-callability.
MPFR/MPC scalar implementations remain host-only.

The [scalar math coverage plan](scalar_math_coverage_plan.md) records availability
and contracts for arithmetic, decomposition, classification, constants and
special functions.
The elementary expansion covers real scalars; existing native complex and MPC
operations remain available only where those implementations provide overloads.

For MPC-backed `complex<mpreal>`, `sinh`, `cosh` and principal `acosh` are
available with either the input's finite precision or an explicit final
`Precision` argument. Explicit evaluation first converts the input to that
precision. Imaginary signed zero selects the side of the `acosh` cut along
the real axis below one. Exact `sinh(0)`, `cosh(0)` and `acosh(1)` return exact
zero, one and zero; other exact inputs require finite precision. These
operations use MPC directly and require no matrix provider.

MPC-backed `atan(z)` uses the principal inverse tangent. Real signed zero
selects the side of its imaginary-axis cuts beyond `+i` and `-i`; model-specific
quantum-number conventions must be applied by the caller. Exact `atan(0)` is
exact zero. Other exact inputs require `atan(z, p)`, which converts the input
to finite precision `p` before evaluation. Unset inputs remain errors, and
neither overload reads or changes ambient MPFR precision.
