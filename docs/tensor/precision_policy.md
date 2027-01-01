# Precision and Rounding

Uni20 calculates in `float`, `double`, 80-bit and 128-bit floating point, and
with `mpreal`, whose precision you choose at run time. This page says what
happens when a number has another precision than the calculation that uses it.
The rules are the same for all of these types.

For built-in types Uni20 assumes the processor's default round-to-nearest
mode and does not support changing it with `fesetround`. This does not affect
`mpreal` because MPFR takes the rounding direction as an argument.

## The rule

**Rounding to a lower precision is automatic. Raising to a higher precision
must be requested, and `assume_exact` is the only way to do it.**

| The value has | What happens |
|---|---|
| More bits than the operation uses | It is rounded once, to nearest. |
| The same number of bits | It is used unchanged. |
| Fewer bits than the operation uses | It is an error, including for zero, infinity and NaN. |
| No limit: integers, exact fractions, `0.1_mp`, `assume_exact(x)` | It fits every precision and is rounded once if necessary. |

"The operation uses" means the precision that you pass, or the precision of the
tensors if you pass none. For built-in types it is the scalar type. An error
for a built-in type appears when you compile. An error for a runtime precision
is a `std::invalid_argument`, thrown before any output changes.

The check uses the input precision regardless of the value. A 128-bit
operation rejects the `double` values `0.0`, `0.5` and `1.0` even though
each is exactly representable. Each complex component must have enough bits.
A tensor with a declared precision is checked once. Without a declaration,
each element is checked.

An infinity can come from overflow. For example, `std::exp(720.0)` overflows
in `double`. Accepting that result in `1 / mpreal(std::exp(720.0), p)` would
silently give zero. At 256 bits, `exp(mpreal(720, p))` is about
$4.92 \times 10^{312}$ and its reciprocal is positive.

The [precision example](../../examples/common/precision_policy_example.cpp)
shows rounding, rejected conversions and a residual computed from stored values.

## Why

Suppose that you compute π with 128 bits and later repeat the calculation with
256 bits:

```cpp
auto const low = Precision::bits(128), high = Precision::bits(256);
mpreal const angle = uni20::pi<mpreal>.at(low);
// angle.at(high) throws: 128 bits of π do not become 256.
```

If `angle` were raised silently, all later results would say that they have 256
bits, but only 128 bits would be correct. Nothing in the output shows the
mistake. In the other direction nothing is lost that the calculation could have
used.

The same happens with an ordinary constant. `0.1` in a C++ program is a
`double`. It differs from 1/10 by 5.6e-18, and it keeps this error in every
wider type.

## What to write

| You want | Write |
|---|---|
| A decimal number in any precision | `0.1_mp`, or text: `mpreal("0.1", p)` |
| A fraction | `1_mp / 3_mp`, or divide in the scalar type: `S(1) / S(3)` |
| π and other constants | `uni20::pi<Real>`, for `mpreal`: `uni20::pi<mpreal>.at(p)` |
| Zero, one, a small integer | The integer itself: `scale(x, 2)` |
| Infinity or a quiet NaN | `numeric_limits<S>::infinity(p)` or `numeric_limits<S>::quiet_NaN(p)` |
| A value with fewer bits | `x.at(p)` or `at_precision(tensor, p)` |
| A stored value, used as if it were exact | `assume_exact(x)` |

For `_mp`, include `<uni20/core/decimal_literal.hpp>` and use
`using namespace uni20::literals;`. Conversion to a built-in type
[rounds once](scalar_policy.md#fixed-precision-inputs-and-decimal-literals),
even in builds without MPFR. Arithmetic between two literals such as
`1_mp / 3_mp` requires [exact rational arithmetic](mpreal.md#exact-literal-arithmetic).

`at`, `at_precision`, `scalar_at_precision`, `scalar_like` and the constructors
`mpreal(x, p)` and `mpcomplex(x, p)` only round. Using them everywhere is safe:
they never add digits that do not exist.

## When an operation refuses a value

First find out where the digits were lost. In most cases the value should have
been computed with more bits:

```cpp
auto const p = Precision::bits(256);
// mpreal const coupling(0.1, p);   // Throws: 0.1 is a double with 53 bits.
mpreal const coupling("0.1", p);    // Correct to 256 bits.
```

Do not add `assume_exact` only to remove the error message. It makes the
program run and brings back the mistake that the rule prevents.

## When raising is right

Sometimes the stored digits are the number that you mean:

- **The residual of a linear system.** The question is how well the stored `x`
  solves the stored system. All three tensors are exact data for this question.
- **An iteration that corrects itself**, such as Newton's method. The next step
  starts from the stored iterate, and its error is removed by the iteration.
- **Extra digits inside a function.** The function evaluates its argument as it
  was given, with some guard digits, and rounds the result back.
- **A number that is stored without error**, such as 0.5 in a `double`.

Then say so with `assume_exact`:

```cpp
auto const p = Precision::bits(256);
auto r = at_precision(assume_exact(b), p);
linalg::gemm(r, -1, assume_exact(A), assume_exact(x), 1, p);  // r = b - A x
```

For a scalar, `assume_exact(x).at(p)` returns the raised value, and
`scalar_at_precision<S>(assume_exact(x), p)` also changes the type, for example
from `double` to `mpreal`. For a tensor, `assume_exact(A)` is a read-only view
that copies nothing. [Using stored digits](mpreal.md#using-stored-digits) lists
the operations that accept a marked tensor directly. For the others, convert it
first: `at_precision(assume_exact(A), p)`.

`assume_exact` changes no digits and checks nothing. It records a decision that
only you can make, and a search for this name finds all such decisions in a
program.

## Several tensors

On CUDA, `at_precision<S>(x)` converts dense tensors and packed blocks on
the same device. The supported types are `float`, `double`, `complex<float>`
and `complex<double>`. A complex input requires a complex result. The same
rules apply to widening, including a change of real component type.

For [block tensors](../symmetry/block_tensor_prototype.md#working-precision),
`contract(assume_exact(a), b)` uses the stored `float` digits of `a` at the
`double` precision of `b`, while `contract(a, at_precision<float>(b))` works
in `float`. This also holds for asynchronous host blocks. Conversion runs in
the read epoch of each source block.

If two tensors have different finite precisions and you pass none, you get an
error, although one of them could be rounded. Otherwise a whole calculation
could drop to the lower precision unnoticed. Choose one of these:

- pass the precision, if the lower one is meant;
- convert one tensor once, if you use it several times;
- mark the tensor with fewer bits, if its digits are meant exactly.

An output whose old value is used is an operand too. This is the case for
`gemm` and `gemv` with `beta != 0` and for a solve in place.

## Matrix products

Synchronous and asynchronous `gemm` and `gemv` take the same optional
trailing precision. Both check the matrix, the right-hand side, `alpha` and
`beta`. For a fixed output the precision must match its scalar type. For
runtime precision, the unmarked tensor operands supply the default. If
all inputs are marked, pass a finite precision or supply it through the
output with nonzero `beta`.

For a vector residual at twice the working precision, start with a copy
of the stored right-hand side. For ordinary `mpreal` and `complex<mpreal>`
arrays the CPU kernel reads the matrix and iterate in place.

```cpp
auto p = Precision::bits(256);
auto r = at_precision(assume_exact(b), p);
linalg::gemv(r, -1, assume_exact(A), assume_exact(x), 1, p);
```

The direct kernel rounds a wider operand before multiplication. It fuses
each real component product with the running sum, so the last bits can
differ from a product rounded separately before addition. At twice the
input precision the individual real products of finite binary inputs fit
exactly within the exponent range. The sum may still need rounding.

## Tolerances

Comparison tolerances in GMRES, LU, least squares and DMRG may have any
precision. This also applies to the [SVD truncation thresholds](operations.md#svd-truncation-and-degenerate-clusters)
and the relative tolerance for spectral clusters. The library uses the
stored value rounded to the working precision. For example, a 256-bit DMRG
sweep accepts a 53-bit maximum discarded weight.

Tanh-sinh quadrature requires its tolerances at the working precision.
A number that enters the result, such as the matrix norm in a condition
estimate, follows the usual input rule.

## What the rule does not do

- **It does not measure accuracy.** A result with 256 bits can have a large
  rounding error. The rule only guarantees that no input had fewer bits than
  the operation.
- **It does not cover plain C++ conversions.** The language itself converts in
  `double y = x;` for a `float`, in `long double(x)`, and in the assignment
  `a[i, j] = x` to a tensor of a built-in type. Uni20 does not see the original
  value.
- **It does not relax `mpreal` arithmetic and assignment.** `x + y` and `x = y`
  need equal finite precisions or an exact operand, in both directions. See
  [a value keeps its precision](mpreal.md#a-value-keeps-its-precision).

A lower operation precision is not a way to save time. A product of operands
with twice the bits costs about the same whether the result is rounded or not.
Convert the operands once and use the converted copies.

## Other systems

| System | Comparison |
|---|---|
| Mathematica | The same division into two functions. `N[x, n]` does not raise the precision of an approximate number, and [`SetPrecision`](https://reference.wolfram.com/language/ref/SetPrecision.html) does, by adding zeros in base 2. `N[Gamma[3.3], 50]` gives machine precision and `N[Gamma[33/10], 50]` gives 50 digits, like `0.1` and `0.1_mp` here ([`N`](https://reference.wolfram.com/language/ref/N.html)). One difference: a calculation that contains a machine number is [done in machine precision](https://reference.wolfram.com/language/tutorial/Numbers.html) without a message. Uni20 reports an error. |
| SageMath | `n(RR(13/10), 120)` is a `TypeError`: "cannot approximate to a precision of 120 bits, use at most 53 bits". The explicit conversion `RealField(120)(x)` raises ([documentation](https://doc.sagemath.org/html/en/reference/rings_numerical/sage/rings/real_mpfr.html)). |
| MPFR | Inputs "are regarded as exact", so every operation can raise them. The manual leaves the accuracy "to the user or to a higher layer" ([manual](https://www.mpfr.org/mpfr-current/mpfr.html)). Uni20 is such a layer. |

Take care when you move code from MPFR, mpmath or Julia: they convert to a
higher precision without a message.

## Writing library code

- Compare the precision of each operand with the precision of the operation
  before you prepare the output. Use `detail::require_rounding` for scalar
  precisions, `detail::require_tensor_precision` for tensors and
  `linalg/detail/operand_precision.hpp` for product coefficients. One comparison
  of its precision is enough, unless it was built without one.
- A function that works with guard digits marks its argument once at the start:
  `assume_exact(x).at(work)`. It rounds the result back at the end.
- Mark tolerances inside the library. A caller should not have to do it.
- Mark deliberate raises only. If the reason is not visible from the code, add
  a comment.
- Test that a value with fewer bits is refused and the output is unchanged,
  that a value with more bits is rounded, and that a marked value is accepted.

See also the [scalar policy](scalar_policy.md#generic-precision), the
[`mpreal` guide](mpreal.md) and
[numerical testing](../development/numerical_testing.md).
