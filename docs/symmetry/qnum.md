# Quantum Numbers and Symmetry

This document describes the currently implemented `uni20` quantum-number API in
`src/uni20/symmetry/`, together with the near-term extension points that will
matter for tensor-network and DMRG work.

The implemented layer contains:

- `Symmetry` is a canonicalized runtime handle for a direct-product symmetry
  specification such as `N:U(1),Sz:U(1)`.
- `QNum` is a packed irrep label together with the `Symmetry` needed to
  interpret it.
- `QNumList` is a mutable ordered quantum-number container used while building
  or regularizing spaces.
- `FusionChannelList` gives one output sector and index per fusion vertex.
- `BlockSpace` is an immutable coalesced `(QNum, dim)` tensor space.
- `IrregularSpace` is an immutable ordered sequence of `(QNum, dim)` blocks
  whose quantum numbers may repeat.
- `LocalSpace` is an immutable ordered local-state space whose charges may
  repeat.
- `QNumSpace` is an immutable one-irrep space.
- `DenseSpace` is an immutable symmetry-neutral dense extent.
- `Space` and `SymmetrySpace` describe their common contracts.
- `Domain<...>` and `Codomain<...>` are ordered morphism-boundary values.
- `U1` is the value-level quantum-number type of a U(1) factor.
- `Parity` represents the even and odd characters of ordinary bosonic parity.
- `FermionParity` adds signs for odd exchanges and twists.
- `SU2` labels spin sectors in builds with MPFR.
- `ZN` represents integer and half-integer charges modulo N for a cyclic
  factor `Z(N)` with order from 1 through 2^62.

The relevant headers are:

- `src/uni20/symmetry/block_space.hpp`
- `src/uni20/symmetry/block_sector.hpp`
- `src/uni20/symmetry/category.hpp`
- `src/uni20/symmetry/charge_packing.hpp`
- `src/uni20/symmetry/dense_space.hpp`
- `src/uni20/symmetry/exact_symbol.hpp`
- `src/uni20/symmetry/su2.hpp`
- `src/uni20/symmetry/irregular_space.hpp`
- `src/uni20/symmetry/local_space.hpp`
- `src/uni20/symmetry/morphism_boundary.hpp`
- `src/uni20/symmetry/parity.hpp`
- `src/uni20/symmetry/qnum_space.hpp`
- `src/uni20/symmetry/space.hpp`
- `src/uni20/symmetry/symmetry.hpp`
- `src/uni20/symmetry/qnum.hpp`
- `src/uni20/symmetry/u1.hpp`
- `src/uni20/symmetry/zn.hpp`

## Implemented API

### Namespace

The symmetry vocabulary lives in `uni20::symmetry`: `Symmetry`, `QNum`,
`QNumList`, `FusionChannel`, `FusionChannelList`, the factor types `U1`, `Z`,
`ZN`, `Parity`, `FermionParity` and `SU2`, and the functions
that build or inspect a charge, such as `make_qnum`, `zn_component` and
`parity_component`. Functions that take a charge, such as `dual`, `degree` and
`to_string`, are found by argument-dependent lookup. The spaces (`BlockSpace`,
`LocalSpace`, `QNumSpace` and the rest), `BlockTensor`, `Codomain` and `Domain`
stay in `uni20`.

The short names are convenient in symmetry code, so bring them into scope where
they are used. Keeping them out of `uni20` means a program that writes
`using namespace uni20;` does not also get a one-letter `Z`:

```cpp
using namespace uni20;
using namespace uni20::symmetry; // Symmetry, QNum, U1, Z, ...
```

The examples below assume both directives.

### Symmetry

`Symmetry` is constructed primarily from a string specification:

```cpp
auto trivial = Symmetry::trivial();
Symmetry particle{"N:U(1)"};
Symmetry full{"N:U(1),Sz:U(1)"};
Symmetry clock{"Q:Z(3)"};
Symmetry mixed{"N:U(1),P:Parity"};
```

For a `Symmetry`, `fmt::format("{}", sym)`, `std::format("{:types}", sym)`,
and `to_string(sym)` all return the canonical specification, for example
`N:U(1),Q:Z(3)`. Use `{:labels}` to print only the factor labels, `N,Q`, in
declaration order. String alignment applies to the whole specification or label list.

Current properties:

- Parsing is whitespace-tolerant and canonicalizes to a shared internal
  representation.
- Equality compares canonical identity.
- Component names such as `N` and `Sz` are semantic, not decorative.
- The intern registry and its canonical symmetry instances are retained for
  process lifetime, including during static destruction. Storage grows with
  distinct canonical symmetry definitions, not with repeated use of one
  definition; there is no reference-counting or shutdown cleanup.
- The factor registries, the canonical factors, and the mutexes on the lookup
  path have the same lifetime, so a specification still parses in an exit
  handler.

`Symmetry` also exposes:

- `valid()`
- `factor_count()`
- `fusion_style()`, `braiding_style()` and `has_trivial_associator()` for
  [category admission](categories.md#admission)
- `is_finite()` and `charge_count()` for the cardinality of the charge set
- `factors()`
- `to_string()`
- `Symmetry::parse(...)`

A finite symmetry has a finite number of distinct charge labels. The empty
product has one, parity has two, and `Z(N)` has `2N`, including half-integer
charges. Direct products multiply these counts. Any product containing U(1)
or SU(2) has infinitely many charges.

```cpp
Symmetry sym{"Q:Z(3),P:Parity"};
if (auto n = sym.charge_count()) {
  for (std::uint64_t i = 0; i < *n; ++i) {
    auto q = QNum(sym, i);  // visits the twelve distinct charges in canonical order
  }
}
```

`charge_count()` returns an optional `std::uint64_t`. An infinite symmetry
returns `std::nullopt`. A finite count above `UINT64_MAX` throws
`std::overflow_error` on that query. `is_finite()` and representable charges
remain available. Enumeration of an entire product through `QNum(sym, i)`
requires its largest rank to fit the 63-bit inline representation.
For one charge, `degree(q)` gives the exact integer degree. Use
`sym.symbols<T>().dimension(q)` for its quantum dimension at a fixed real
type's precision, or `sym.symbols<mpreal>(p).dimension(q)` at precision `p`.

The canonical spelling `trivial` denotes the empty direct product.
`Symmetry::parse("trivial")` and `Symmetry::trivial()` return the same valid
handle. A default-constructed `Symmetry{}` is uninitialized.

A trivial symmetry has zero factors and one quantum number, the empty tuple
`()`, with packed code zero, degree one, and quantum dimension one. It is its
own dual and fuses with itself to give the same charge. A local space with
three states carrying `()` coalesces into one sector of dimension three. An
empty local space has zero sectors and retains its symmetry.

### U1

`U1` is the value-level irrep type for one U(1) factor:

```cpp
U1 q0;
U1 q1{1};
U1 q2{half_int{2.5}};
```

Implemented operations:

- `dual(U1)`
- `degree(U1)` returning `1`
- `operator+` and `operator-`
- `to_string(U1)` using decimal half-integer form such as `2.5`
- `to_string_fraction(U1)` using fractional form such as `5/2`
- stream output, `std::format`, and `std::hash`

U(1) values are stored as `half_int`, so both integer and half-integer charges
are supported. Addition, subtraction and dualization check the doubled result
before narrowing it to the storage type. An unrepresentable result throws
`std::overflow_error`. Packing a charge into a `QNum` has a separate 63-bit
limit.

`half_int` is `basic_half_int<std::int64_t>`; `from_twice(n)` deduces its signed
storage type from `n`. Conversions between `basic_half_int` storage types
preserve the exact doubled value. Widening (including equal-range storage types)
is implicit, `constexpr`, and non-throwing:

```cpp
half_int spin = from_twice(1);  // basic_half_int<int> -> half_int, value 1/2
```

Narrowing is explicit and `constexpr` for representable values. It throws
`std::overflow_error` when the doubled value is outside the destination's range,
rather than truncating or rounding:

```cpp
basic_half_int<std::int16_t> small{spin};
```

These constructors do not introduce mixed-storage binary arithmetic overloads;
convert operands to a common storage type before using such operations.

### Z(N)

`Z(N)` is the cyclic group of order N, for any N from 1 to 2^62. It is written
as a factor type in a symmetry specification, with N in decimal and no sign,
space or leading zero:

```cpp
Symmetry clock{"Q:Z(3)"};
Symmetry twofold{"Q:Z(2)"};
```

`ZN` is the value-level irrep type for one `Z(N)` factor. A value carries the
order of its group, and `Z(N)(n)` writes the charge `n` of `Z(N)`:

```cpp
ZN a = Z(3)(1);
ZN b = Z(3)(5);                // the same charge as Z(3)(2)
ZN c = Z(3)(half_int{0.5});    // the half-integer charge 1/2
ZN d{3, -1};                   // order first: the same charge as Z(3)(2)
```

A charge is an integer or a half-integer taken modulo N, so a factor of order N
has the 2N charges `0, 1/2, 1, ..., N-1/2`. The half-integer charges label
projective representations, for example when a larger group such as a dihedral
group is restricted to its rotation subgroup. A space that holds only integer
charges never meets them.

Implemented operations:

- `order()` and `value()`, the residue in `0, ..., N-1/2` as a `half_int`
- `dual(ZN)`, the charge `N - q` modulo N
- `operator+` and `operator-`, modulo N; values of different orders throw
  `std::invalid_argument`
- `to_string(ZN)`, the residue in decimal half-integer form such as `2.5`
- stream output, `std::format`, and `std::hash`

A `Z(N)` component of a quantum number is written with a `ZN` value of the same
order and read back with `zn_component`:

```cpp
Symmetry sym{"N:U(1),Q:Z(3)"};
auto const q = make_qnum(sym, {{"N", 1}, {"Q", Z(3)(2)}});
auto const r = zn_component(q + q, "Q");  // Z(3)(1)
```

Because the value carries its order, adding the extracted values gives the same
charge as adding the quantum numbers: `zn_component(q, "Q") + zn_component(q, "Q")`
is also `Z(3)(1)`. `make_qnum` throws `std::invalid_argument` for a `U1` value,
an integer, or a `ZN` value of another order on a `Z(N)` component, and
`u1_component` throws for a `Z(N)` component.

- Fusion is addition modulo N, the dual of `q` is `N - q` modulo N, and the
  quantum dimension and degree are 1.
- A charge prints as its residue.

There is no value type or traits specialization per order. One runtime factor
(`detail::ZnFactor`) exists per order, created the first time a specification
names it and kept for the lifetime of the process. `Z(0)` and names such as
`Z(03)` or `Z(-3)` are refused. `Z(1)` is allowed: its integer charges are all
the identity, and it has the one further charge `1/2`.

Restricting a U(1) charge to a cyclic subgroup is not part of `coerce`; see
"Coercion by Named Components".

### Parity

`Parity{+1}` is the even charge and `Parity{-1}` is the odd charge.
`Parity{}` is even. Both charges are self-dual and have degree and quantum
dimension one. Fusion multiplies their characters, so two odd charges fuse to
even. Exchanging two odd tensor legs preserves their amplitude. The local
codes are 0 for even and 1 for odd, so even sorts first in a single-factor space.

```cpp
Symmetry sym{"N:U(1),P:Parity"};
auto q = make_qnum(sym, {{"N", U1{0.5}}, {"P", Parity{-1}}});
auto p = parity_component(q, "P");    // Parity{-1}
auto square = p + p;                  // Parity{+1}
```

`fmt::format` and `std::format` accept these spellings for a parity charge.

| Format | Even | Odd |
| --- | --- | --- |
| `{}` or `{:r}` | `1` | `-1` |
| `{:+}` | `+1` | `-1` |
| `{:p}` | `+` | `-` |

For a whole quantum number, `fmt::format("{:p}", q)` gives `N=½,P=-`.
For a numeric parity column with an explicit positive sign, format the
individual charge, for example `fmt::format("{:+}", parity_component(q, "P"))`.

### Fermion parity

`FermionParity{+1}` and `FermionParity{-1}` use the same labels, formatting,
duals and fusion as ordinary parity. They are a separate factor. Exchanging
two odd sectors gives −1, and the odd sector has twist −1. Both dimensions
and Frobenius–Schur indicators are one. Every allowed associator entry is one.

```cpp
Symmetry fermions{"P:FermionParity,N:U(1)"};
auto odd = make_qnum(fermions, {{"P", FermionParity{-1}}, {"N", 1}});
auto even = odd + odd;
auto exchange = fermions.symbols<double>().R(odd, odd, even); // -1
auto parity = fermion_parity_component(even, "P");  // FermionParity{+1}
```

The two charges in this product are independent. Applications that require
parity to agree with particle number modulo two must choose those sectors.

### SU(2)

SU(2) requires a build with MPFR (`UNI20_HAS_MPREAL`). Request it at configure
time with `-DUNI20_ENABLE_MPREAL=ON`. A build without that support rejects
`"S:SU(2)"` with an explicit diagnostic. The Abelian factors work in both builds.

`SU2` stores a nonnegative `half_int` spin. The local code is twice the spin.
Every sector is self-dual, with degree and dimension $2j+1$. Fusion gives
each spin from $|a-b|$ through $a+b$ in unit steps, with multiplicity one.
Use `su2_component(q, "S")` to read the value. The packed label limits apply.
The Racah sum and its factorials use exact `mpreal` arithmetic. Factorial
orders must fit `int64_t`. There is no separate spin cutoff, though time
and memory increase with spin. `degree(q)` throws on overflow of its `int`
result. Use `sym.symbols<T>().dimension(q)` to obtain a real result at a
chosen native precision.

```cpp
Symmetry s{"S:SU(2)"};
auto h = make_qnum(s, {{"S", SU2{uni20::half_int{0.5}}}});
auto channels = s.fuse(h, h); // spin 0, then spin 1, both with index 0
auto zero = channels[0].sector;
auto one = channels[1].sector;
auto n = multiplicity(h, h, one); // 1
auto absent = multiplicity(h, h, h); // 0
auto table = s.symbols<double>();
auto m = table.F_matrix(h, h, h, h);
auto x = m[0, 1];                         // sqrt(3)/2 rounded to fp64
auto y = table.F(h, h, h, h, zero, one);  // same stored coefficient
auto high = s.symbols<uni20::mpreal>(uni20::Precision::bits(192));
auto const& z = high.F(h, h, h, h, zero, one);
```

### Fusion and symbols

All inputs to a fusion or symbol query must belong to the same symmetry
as the handle or table. Use `coerce` explicitly for a compatible change of
specification. The shortcut
`a + b` requires `FusionStyle::unique`, even when a particular pair admits
just one result.

#### Fusion vertices

`s.fuse(a, b)` returns a `FusionChannelList` in increasing packed sector order,
then increasing vertex index. The free function `multiplicity(a, b, c)` returns
the number $N_{ab}^c$ of vertices with output `c`, or zero if `c` is absent.
A symmetry mismatch throws `std::invalid_argument`.

There are two ways to list the outputs of a fusion.

- **One entry per sector with its count** stores a sector only once even when
  its multiplicity is large. To form block keys, a caller must expand each
  count into a separate range of vertex indices.
- **One entry per vertex with its index** repeats a sector when its multiplicity
  exceeds one. Each entry directly identifies a block, so the list length is
  the number of blocks for this pair of inputs. Nested loops over the lists
  enumerate successive vertices of a fusion tree.

Uni20 uses **one entry per vertex**. A `FusionChannel` has a `QNum sector` and
a `std::size_t index` running from zero through $N_{ab}^c-1$ within that sector.
In the [$A_4$ example](../latex/block-tensor-mathematics.tex), the triplet
appears twice in its own square. The two vertices have indices 0 and 1 in C++.
All built-in factors currently give index 0 for every allowed sector.

A `FusionChannelList` is a small value that callers can copy and keep.
For unique fusion it stores the sum inline and the vertex index is zero.
Otherwise it borrows the immutable vector of packed codes and indices for
the ordered pair `(a, b)` from the symmetry. Swapping the inputs selects a
separate entry. Copies stay valid across table growth. Keep the list itself
alive while using its iterators. Indexing and iteration return independent
`FusionChannel` values, each a `BasicFusionChannel<QNum>`.

Factor adapters return `BasicFusionChannel<std::uint64_t>` values in local
code order with consecutive indices starting at zero for each code.
On a product miss, each unique factor supplies its sum. The other factors
reuse local lists keyed by factor position and the two local codes, so
changing a spectator charge can reuse the same vertices. Fusion reserves
space for the product of the local list lengths and throws
`std::length_error` if the result cannot fit in the vector.

`multiplicity(a, b, c)` has its own table keyed by the three codes. Zero is
a stored answer. On a miss it computes the product $N = \prod_i N_i$ of the
factor counts directly and throws `std::overflow_error` if the product
exceeds `std::size_t`. A count for a given output can therefore succeed
even when another output of the same pair would exceed the inline limit.
In particular, an SU(2) count only needs the triangle and parity tests.

All three tables belong to the symmetry. Interned symmetries retain their
entries for the life of the process without eviction. A hit needs no
allocation. Concurrent misses may compute the same result, and only a
successful calculation publishes an entry.

To combine local indices, start with $k = 0$ and
visit the factors in declaration order, replacing $k$ by $k N_i + \mu_i$.
The last factor varies fastest. For counts 2 and 3, the index pairs
$(0,0), (0,1), (0,2), (1,0), (1,1), (1,2)$ give indices 0 through 5.

#### Symbol tables

Obtain a table once for each real type and precision. A tensor with complex
elements uses its real component type. `s.symbols<T>()` selects the native
precision of a fixed type. `s.symbols<T>(p)` checks a fixed type against its
native precision. For `mpreal` it requires an explicit finite `Precision`.
Both tables in the example use the same sectors. A symmetry itself has no
working precision.

The symbols follow [The Mathematics of BlockTensor](../latex/block-tensor-mathematics.tex),
“The data of a symmetry” and the worked examples. Scalar requests for
forbidden channels or mismatched symmetries throw `std::invalid_argument`.

| Call | Meaning |
| --- | --- |
| `table.F(a,b,c,d,e,f)` | Recouple $((a b)_e c)_d$ to $(a (b c)_f)_d$ |
| `table.F_matrix(a,b,c,d)` | Intermediate sectors `left` ($e$) and `right` ($f$) in canonical order, with row-major `values` and `[row,column]` access |
| `table.R(a,b,c)` | Exchange $a,b$ in the channel $c$ |
| `table.kappa(a)` | Frobenius–Schur indicator in the reference convention |
| `table.twist(a)` | Twist of $a$ |
| `table.dimension(a)` | Quantum dimension of $a$ |

The matrix has no rows or columns for an impossible outer tuple. Its axes
carry only sector labels, so an admissible path with more than one choice
of vertex for the same sectors raises `std::logic_error`. Fusion
determines its axes, so an admissible zero stays in the matrix. In SU(2)
the exchange is $(-1)^{a+b-c}$, the indicator is $(-1)^{2a}$, and every
twist is +1. The associator multiplies the [Wigner 6j symbol](https://dlmf.nist.gov/34.4.E2)
with rows $(a,b,e)$ and $(c,d,f)$ by
$(-1)^{a+b+c+d}\sqrt{(2e+1)(2f+1)}$. Three spins one half coupled to one
half have rows $(-1/2,\sqrt{3}/2)$ and $(\sqrt{3}/2,1/2)$.

Each interned symmetry owns the exact coefficients and a converted store
for each requested type and precision. Both use separate tables keyed by
the six labels of `F`, the three of `R` or the single label of `kappa`, `twist`
and `dimension`. A matrix uses its four outer labels and shares the scalar
`F` table when filling its entries. On a miss, the symmetry computes the exact
factor symbols, multiplies them for a product symmetry and rounds the result
to nearest with ties to even. A change in a spectator charge reuses the local
SU(2) coefficient. The square root is evaluated directly from the exact
rational.

A table is a copyable handle. Native scalar queries return values. An
`mpreal` query returns a const reference, so use `auto const&` to avoid a
copy. `F_matrix` returns a view of the stored matrix. Its three spans and
all scalar references remain valid for the lifetime of the interned
symmetry, including across insertions.

Each converted store uses [insert-only tables](../architecture/insert_only_table.md).
A lookup on a bound table first checks the symmetry of every label. It hashes
the packed codes in argument order with `OrderedCodeHash` and compares the
complete code array. The owning symmetry supplies the context. A hit takes
no lock, writes no shared state and needs no allocation or conversion.

Binding a table and obtaining an exact coefficient on a miss still use the
symmetry mutex. Concurrent misses may independently convert the same exact
coefficient or build the same matrix. The first insertion wins. Matrix
construction also looks up its individual entries in the scalar table, so a
published matrix and a direct scalar query share the same rounded coefficients.

These queries provide data
for [fusion trees](fusion_trees_and_storage.md). They do not add
[block tensor operations](categories.md#capabilities).

### QNum

`std::hash<QNum>` uses `OrderedCodeHash` on the packed code alone. Two
charges with the same code in different symmetry contexts therefore hash
alike. Equality compares both the context and code. The hash includes all
64 bits of the code, including the bit reserved for a future representation.
A default-constructed invalid charge hashes like code zero and remains
unequal to a valid identity charge.

`QNum` is the packed irrep label used by the tensor code:

```cpp
Symmetry sym{"N:U(1),Sz:U(1)"};
QNum q = make_qnum(sym, {{"N", U1{1}}, {"Sz", U1{half_int{0.5}}}});
```

Each named component takes a value of its own factor type: a `U1` value, or an
integer that converts to one, for a U(1) component, a `ZN` value of the same
order for a `Z(N)` component, or an explicit `Parity`, `FermionParity` or
`SU2` of the matching factor type.

Implemented operations:

- `QNum::identity(sym)`
- `valid()`
- `symmetry()`
- `raw_code()`
- `operator==` for equality of both symmetry and charge
- `operator<=>` returning `std::strong_ordering` in [canonical order](#encoding-and-ordering)
- `dual(q)`
- `is_identity(q)`
- `multiplicity(a, b, c)` for the number of [fusion vertices](#fusion-vertices) from `a` and `b` to `c`
- `degree(q)` for the integer degree
- `table.dimension(q)` for the quantum dimension at the [symbol table’s precision](#fusion-and-symbols)
- `to_string(q)` producing comma-separated named components such as
  `N=1,Sz=0.5`
- `u1_component(q, "N")`, `zn_component(q, "Q")`, and `parity_component(q, "P")`
  to read a named charge of the corresponding factor
- `coerce(q, target_symmetry)` for named-component coercion
- `operator+` for unique fusion and [the symbol interface](#fusion-and-symbols)
  for all implemented factors

Missing component assignments in `make_qnum(...)` default to the identity.

Ordering comparisons require two initialized charges of the same symmetry.
Only Debug builds check this precondition. Keep every key and lookup in a
`std::map<QNum, T>` within one symmetry. Equality still returns `false` for
charges of different symmetries.

`operator+` requires two initialized charges of the same symmetry with
unique fusion. `dual(q)` requires an initialized charge. These checks precede
any lookup. Both operations check overflow when packing a new result. The
public `QNum(sym, code)` constructor validates an incoming code against the
symmetry's charge set and the 63-bit inline limit.

The trivial symmetry always returns the identity. A single factor operates
directly on its local codes. A product with unique fusion keeps two
`InsertOnlyTable` instances per interned symmetry. One maps an ordered pair
of codes to their sum and the other maps a code to its dual. On a miss the
calculation unpacks up to eight factors per operand into local storage and
uses a vector for wider products. Concurrent misses may compute the same
result. Only a successfully packed result enters the table. Products with
non-unique fusion still compute duals directly.

Interned symmetries retain these entries for the life of the process, with
no size limit or eviction. A sum slot takes 32 bytes and a dual slot takes
24 bytes on a 64-bit build, including the 8-byte tag. Each table starts
with 16 slots on first insertion, doubles at half occupancy and retains
the old arrays for readers. At 65,536 distinct keys that costs about 8 MiB
for sums or 6 MiB for duals, excluding table and allocator overhead.

#### Formatting charge labels

`fmt::format` and `std::format` accept the same narrow-character format
strings for a U(1) charge, a cyclic charge, and a `half_int`. For example,
a `Z(3)` residue of five halves prints as `2.5` with `{}`, `5/2` with
`{:r}`, and `2½` with `{:p}`. The decimal form is convenient for plotting.
See [scalar formatting](../tensor/scalar_policy.md#scalar-formatting) for
alignment examples.

For a whole sector, choose which identifiers to display for every factor.
For the specification `N:U(1),Q:Z(3)`, these formats produce the following
labels for the same pair of charges.

| Format | Output |
| --- | --- |
| `{}` or `{:labels}` | `N=-1.5,Q=0.5` |
| `{:types}` | `N:U(1)=-1.5,Q:Z(3)=0.5` |
| `{:values}` | `-1.5,0.5` |
| `{:types:r}` | `N:U(1)=-3/2,Q:Z(3)=1/2` |
| `{:values:p}` | `−1½,½` |

The heading choice, notation (`r` or `p`), and ordinary string field options
are optional and appear in that order, separated by colons. Each factor renders
its complete label using the shared notation. A typed factor can customize
`format_label(value, notation)` or supply a fixed spelling through `to_string(value)`.
A compound spelling such as `1;2` stays together in either case.
Width and alignment apply once to the complete sector. For example,
`fmt::format("{:values:p:>16}", q)` right-aligns both charges in one field
of 16 display columns. With libstdc++ 13, `std::format` measures narrow strings
in bytes. Use `fmt::format` for column-aligned Unicode output on that library.

Inside a range or tuple, individual charges print as numbers, for example
`[-0.5, 2]`. Complete `QNum` and `Symmetry` entries are quoted so that commas
within each entry remain distinguishable from commas between entries.
An explicit range element format gives the compact spelling. For example,
`fmt::format("{::}", sectors)` produces `[N=0,Q=0, N=1,Q=2]`.

#### Charge labels in presentation tables

`report_table::row(q)` writes the default decimal label. Use
`presentation::pretty_charge(q)` for a cell that selects its spelling when
the report is rendered. For a charge of minus three halves, UTF-8 output
shows `Sz=−1½` and either strict ASCII mode shows `Sz=-3/2`.

```cpp
#include <uni20/symmetry/qnum_presentation.hpp>

namespace p = uni20::presentation;
p::report_builder report;
auto q = uni20::symmetry::make_qnum(uni20::symmetry::Symmetry{"Sz:U(1)"}, {{"Sz", uni20::symmetry::U1{-1.5}}});
report.table("Sectors").column("Sz", p::table_alignment::right)
    .row(p::pretty_charge(q, uni20::symmetry::factor_heading::values));
```

The heading choices are `labels` (default), `types`, and `values`.
The cell owns both unpadded spellings. Each destination selects one before
it measures column widths, so the same report can be rendered more than once.

### QNumList

`QNumList` stores one `Symmetry` and an ordered vector of 64-bit packed
codes. The list keeps duplicate labels and retains its symmetry even when
empty. Indexing and random-access iteration return independent `QNum`
values with that symmetry.

```cpp
Symmetry const sym{"N:U(1)"};
auto const a = make_qnum(sym, {{"N", 1}});
QNumList list(sym, {a, QNum::identity(sym), a});
QNumList copy(list.symmetry(), list.codes());
```

`codes()` borrows a contiguous `std::span<std::uint64_t const>`. The
list must outlive the span. Reacquire the span after mutating the list.
Packed codes are an internal representation for uses such as I/O and MPI.
The range constructor trusts the supplied codes and copies them in order
without validation. The caller must supply codes for the given symmetry.
The public `QNum(sym, code)` constructor still checks individual codes.

`reserve(n)` reserves room for codes without changing the list size.
`push_back(q)` and `contains(q)` require a matching symmetry. Equality
compares the symmetry and ordered codes. `sort()` puts the codes in
ascending order and `normalize()` also removes duplicates. `clear()`
removes all entries while preserving the symmetry.

The initializer list has the same requirement as `push_back(q)`. Passing
an uninitialized charge or one from another symmetry violates a C++
precondition. Only Debug builds check for a symmetry mismatch. Python
bindings must validate user input at the Python boundary.

Use the list while building sparse physical legs or MPO bonds.
`LocalSpace(list)` preserves state order and repetitions. `regularize(list)`
groups equal labels into a `BlockSpace` and records the block index and
offset of each original entry. `to_block_space(list)` returns just that
space.

### Space concepts

`Space` is a concept satisfied directly by concrete space values. It requires
copyable value semantics, exact equality, and a mutable `std::string` label:

```cpp
static_assert(Space<BlockSpace>);
static_assert(Space<IrregularSpace>);
static_assert(Space<LocalSpace>);
static_assert(Space<QNumSpace>);
static_assert(Space<DenseSpace>);
```

`SymmetrySpace` additionally requires an explicit `Symmetry`:

```cpp
static_assert(SymmetrySpace<BlockSpace>);
static_assert(SymmetrySpace<IrregularSpace>);
static_assert(SymmetrySpace<LocalSpace>);
static_assert(SymmetrySpace<QNumSpace>);
static_assert(!SymmetrySpace<DenseSpace>);
```

The structural portion of a space is immutable. `set_label(...)` is the only
mutation supplied by these values. Exact equality includes the label.

`BlockSpace`, `IrregularSpace` and `LocalSpace` require a valid symmetry,
even for an empty space. Charges supplied to constructors or `contains(q)`
must be valid and belong to that symmetry. Debug builds check these C++
preconditions. Python bindings must validate user input at the Python
boundary before constructing or querying a space.

### BlockSpace

`BlockSpace` owns a `QNumList`, a vector of positive degeneracy dimensions
and a semantic leg label. Each charge occurs once. Construction accepts a
valid `Symmetry` and an optional initializer list or input range of
`BlockSector` values. It sorts the sectors by packed code before separating
the charges and dimensions, and rejects repeated charges.

`qnums()` returns the owned list by const reference. `dims()` returns a
`std::span<std::size_t const>` in the same order. These views borrow from
the space. `sectors()` returns a random-access view of the blocks. Indexing
or iterating over either the view or the space itself combines each charge
and dimension into a `BlockSector` value. The contiguous data are the
packed codes in `qnums().codes()` and the dimensions in `dims()`.

```cpp
auto sector = space.sectors()[i];
assert(sector == space[i]);
assert(sector.q == space.qnums()[i]);
assert(sector.dim == space.dims()[i]);
```

`size()` counts the blocks and `total_dim()` sums their dimensions.
`contains(q)` checks the symmetry and uses binary search on the packed codes.
An empty space retains its symmetry. The structure is immutable. The
label can be changed with `set_label()` and participates in equality.

### IrregularSpace

`IrregularSpace` has the same `qnums()`, `dims()` and `sectors()` access
as `BlockSpace`. It keeps each input block as a separate occurrence.
`contains(q)` scans the codes in their original order.

- construction order is preserved
- repeated `QNum` sectors are preserved
- every dimension remains positive
- every block belongs to the explicit `Symmetry`
- an empty space retains its symmetry
- `label()` and `set_label(...)` manage its semantic leg label

It is useful when projecting out or forgetting part of a symmetry. Sectors
which were distinct under the original symmetry may acquire the same projected
`QNum`, while their existing block segmentation and order remain useful.
Representing that result as an `IrregularSpace` avoids immediate data movement.
[BlockTensor operations](block_tensor_prototype.md#irregular-legs) use the
block index to distinguish equal charges, including on dual legs. Contraction,
trace, linear algebra and sector decompositions preserve the segmentation
of each surviving leg. A join that includes an irregular leg keeps every
pair separate. To merge blocks explicitly, apply
[`regularize_leg(space)`](block_tensor.md#regularizing-one-leg) to a tensor.
The space operation `regularize(space)` alone only computes the mapping.

### LocalSpace

`LocalSpace` owns a `QNumList` and a semantic label. Construct it from
a list, or from an explicit symmetry and an optional initializer list
or input range of charges. It preserves state order, repeated charges
and the symmetry of an empty space.

`qnums()` returns the owned list by const reference. Indexing and
random-access iteration return `QNum` values. Only the label can change,
through `set_label()`.

It is suitable for physical legs where different basis states may carry the
same charge.

### QNumSpace

`QNumSpace` contains one valid `QNum`, with the symmetry obtained from that
irrep. It is useful for fixed-charge boundaries and one-irrep legs. Its only
mutable field is the string label.

### DenseSpace

`DenseSpace` contains a dense extent and string label. It deliberately has no
`Symmetry`: a dense leg may batch or bundle symmetric tensors without
contributing a charge to their selection rules. Zero extent is permitted.

### Regularization Helpers

Three explicit regularization helpers are implemented:

- `regularize(QNumList)` coalesces the sparse space into a `BlockSpace` and
  records, for each original entry, the destination block and offset inside that
  block
- `regularize(LocalSpace)` performs the same coalescing for an immutable local
  space and preserves its label
- `regularize(IrregularSpace)` coalesces repeated blocks and records the
  destination canonical block plus half-open degeneracy range for every
  original block

Convenience conversions are:

- `to_block_space(QNumList)`
- `to_block_space(LocalSpace)`
- `to_block_space(IrregularSpace)`

These helpers are intended to support explicit sparse-to-coalesced transitions
without making coalescing automatic. `BlockSpace` itself is always regular, so
there is no `regularize(BlockSpace)` operation.

## Displaying quantum numbers

Use `to_string(q)` to print a whole sector, for example `N=2,Sz=-0.5` or `()`.

For a table with one column per symmetry factor, take the column names from
`sym.factors()` and write rows with `for_each_formatted_factor(q, visitor)`.
Each visit supplies the factor name and its complete label. A U(1) column such
as `Sz` contains bare numbers such as `-0.5` that gnuplot can read directly.
A compound label such as `1;2` occupies one cell. A reader can split the cell
when a plot needs an individual component. The trivial symmetry contributes
zero factor columns, so an energy table can consist of just the energy. The
[block-SVD example](../../examples/symmetry/block_tensor_svd_truncation_example.cpp)
shows how to write a spectrum with numeric charge columns.

## Encoding and Ordering

The canonical order is part of the `QNum` interface. Use it for display,
sorting, canonical forms and ordered maps. `QNumList::sort()` and
`BlockSpace` use this same order. The identity comes first, followed by
charges of increasing size as defined below for each factor and product.
The order has no mathematical significance for the symmetry.

Today `operator<=>` compares packed codes. Each factor has a local
`uint64_t` code, and `QNum` packs these codes into the low 63 bits of one
`uint64_t`. Construction throws `std::overflow_error` if the combined code
does not fit. Bit 63 is reserved for a future process-local, interned
representation of large charges. That representation must preserve the
canonical order. Comparing IDs assigned in the order each process encounters
charges would give different orders on different processes.

For U(1), positive charges precede their negative duals at the same
magnitude. The `QNum` for +1 therefore sorts before the one for −1, even
though the factor type `U1` compares by value and `U1{1} > U1{-1}`.
The sequence begins with

- `0`
- `+1/2`
- `-1/2`
- `+1`
- `-1`
- `+3/2`
- `-3/2`
- `...`

For `Z(N)`, the codes `0, ..., 2N-1` are ordered by the cyclic distance from
the identity, so that a small charge and its dual sort next to the identity for
any N. At one distance the residue `q <= N/2` comes first, then its dual `N - q`,
and the charge `N/2`, which is its own dual, appears once and last. Written as
residues, `Z(3)` is ordered

- `0`
- `1/2`
- `5/2`
- `1`
- `2`
- `3/2`

and its integer charges alone are ordered `0, 1, 2`. For `Z(4)` the integer
charges are ordered `0, 1, 3, 2`.

### Direct products

The identity has code zero. Each subsequent integer names one more distinct
sector, so a finite product of `M` charges uses exactly the ranks `0, ..., M-1`.
Single-factor codes retain the local encoding. Every result, including
`dual(q)`, must fit the inline range of `2^63` ranks.

Uni20 encodes product charges in **scaled max-norm (box) shells**. Changing
from recursive Cantor pairing changes the raw codes of multi-factor charges,
including products containing only U(1) factors.

#### Scaled box shells

Each factor type supplies a positive integer scale denominator `d`. A local
magnitude of `m` steps represents a radius of `m/d` in charge units. The
radius of a tuple is the largest of its component radii. Within a shell,
compare the local codes starting with the **last declared factor** and working
back to the first.

| Factor | Magnitudes in local-code order | Scale denominator |
| --- | --- | ---: |
| U(1) | 0, 1, 1, 2, 2, … | 2 |
| Z(N) | 0, 1, 1, …, N−1, N−1, N | 2 |
| Parity and fermion parity | 0 (even), 1 (odd) | 1 |
| SU(2) | 0, 1, 2, 3, … | 2 |

For `Q:Z(3),P:Parity`, the twelve ranks have the following order. Cyclic
charges use their signed representatives. The positive antipode occurs once
for each parity.

| Radius | Charges in code order | Codes |
| ---: | --- | --- |
| 0 | `(0,+)` | 0 |
| ½ | `(+½,+), (−½,+)` | 1–2 |
| 1 | `(+1,+), (−1,+), (0,−), (+½,−), (−½,−), (+1,−), (−1,−)` | 3–9 |
| 3/2 | `(+3/2,+), (+3/2,−)` | 10–11 |

The product of the axis widths counts all tuples through a given radius.
A U(1) axis contributes `2 floor(2R) + 1` labels and a cyclic axis caps that
width at `2N`. Encoding counts the strictly smaller box, then the tuples that
precede the charge within its shell. Decoding finds the enclosing shell and
recovers the local codes from the last factor back to the first. On two to
four signed axes of equal scale, an integer-corrected root gives the shell
directly until a finite bound clips the box. For two axes, once a shell has
exhausted one axis, dividing each subsequent rank by that axis's full
width gives a local code on the other axis at the required radius. For
U(1) × Parity this applies from rank 10 onward. The general case searches
box counts on each distinct scale. Packing and unpacking use immutable
per-symmetry metadata.

For four half-integer U(1) factors, a box of half-width `R` contains
`(4R + 1)⁴` tuples when `R` is a multiple of ½. The largest complete box
that fits in 63 bits extends to **±13,776.5 on every axis**. It contains
every charge in the Euclidean ball of that radius, so it covers about 75%
of the radius available with exact Euclidean ordering.

#### Scaled Euclidean shells

Euclidean shells order tuples by squared radius `Σ (n_i / d_i)²`. This
minimizes the mean squared charge among all choices of a given number of
sectors. The distinction matters even for small charges. Box order visits
`(2, 2, 2, 2)` before `(3, 0, 0, 0)`. Their Euclidean radii are 4 and 3,
so Euclidean order visits the single charge of 3 first.

For four half-integer U(1) factors, Euclidean ordering fits a complete
ball of radius **18,487.36** in 63 bits. The prototype counts the tuples at
each squared radius in integer half-step units. At that radius, even one
64-bit cumulative count per squared radius would take about 10.2 GiB.
Growing the table on demand would reduce the cost for small charges and
require coordinating updates on the shared symmetry. Bounded Cantor covers
every direction through radius **76.013**. For the particular tuple
`(−250, −250, −250, −250)`, the box, Euclidean, and Cantor ranks require
40, 43, and 81 bits respectively.

#### Bounded Cantor pairing

The source retains bounded Cantor pairing as a tested reference encoding.
To combine two local codes `x` and `y`, visit diagonals in increasing order of
`x+y`. Within a diagonal visit smaller `y` first. Skip coordinates outside
either factor’s charge count. For three or more factors, pair the rank of the
prefix with the next local code, in declaration order. This gives a stable
sort order and requires only the local codes and the factor counts. Each
factor chooses its own local encoding. For example, total-spin labels could
simply use `2j` for `j = 0, ½, 1, …`.

Under this alternative, products of unbounded factors retain the original recursive Cantor codes
exactly. Bounded factors close gaps in that enumeration. The lengths of
successive diagonals in a rectangle increase, plateau, and decrease. This
gives a direct formula for each pairing and its inverse, with fixed work per
additional factor and no radius-dependent table.

#### Measured encoding costs

The encoders processed the same 20,000 four-U(1) tuples with local codes
from 0 through 100. The table gives median times on one Intel Alder Lake core
with GCC 13 at `-O2`. Decode includes allocating the result vector. The Euclidean prototype starts with its count table populated.

| Encoding | Encode | Decode |
| --- | ---: | ---: |
| Bounded Cantor | 6 ns | 27 ns |
| Scaled box shells (current encoder) | 26 ns | 44 ns |
| Scaled Euclidean shells | 65 ns | 163 ns |

## Coercion by Named Components

Component names are used to align related symmetries.

Examples:

- coercing `N:U(1)` into `N:U(1),Sz:U(1)` fills the missing `Sz` component with
  the identity
- coercing `N:U(1),Sz:U(1)` into `N:U(1)` is allowed only when `Sz` is the
  identity

This is intended to make block bookkeeping practical when related spaces carry
slightly different direct-product labels.

Components of the same name must be the same factor. Coercing a `Z(3)` component
onto a `Z(4)` component, or a `U(1)` component onto a `Z(N)` component, throws
`std::invalid_argument`; reducing a U(1) charge modulo N is not done implicitly.

## Near-Term Extension Points

The built-in Abelian factors are `U(1)`, `Z(N)`, `Parity` and `FermionParity`.

### Additional factor types

New symmetry factors should be addable without editing `Symmetry` itself. The
current internal adapter layer already points in that direction:

- value-level factor type, analogous to `U1` and `ZN`
- internal `SymmetryFactor<T>` adapter
- string construction through the factor registry

`SymmetryFactorTraits<T>` declares `fusion_style`, `braiding_style` and
`has_trivial_associator`. A factor with its own `SymmetryFactorBase` adapter
supplies the same information through the three virtual queries.
`Symmetry` combines these declarations across factors independently of how
sector labels are normalized. See [BlockTensor categories](categories.md)
for the product rule and admission at tensor construction.

A parametrized factor such as `Z(N)` has no single type name to register.
It registers a family instead (`register_symmetry_factor_family`): a function
that the registry asks about a type name it does not know, and that returns the
factor for a name of its own form.

### Further coupling data

The implemented symbols cover unique and multiplicity-free fusion.
Fusion already labels individual vertices. Outer multiplicity in the symbol
tables will also need vertex indices in the table keys and matrix-valued symbols.
The current scalar interface does not represent general anyonic phases.
Building [fusion trees and transforms](fusion_trees_and_storage.md) from
the symbols is a separate layer.

## Morphism Boundaries

The implemented `Domain<Spaces...>` and `Codomain<Spaces...>` value templates
and generic `Dual<S>` adaptor provide the two independent orientation axes:

- a concrete space versus `Dual<S>`;
- membership in an ordered `Domain<...>` versus `Codomain<...>`.

Both axes are represented explicitly. Each boundary retains concrete or dual
space types and ordered values. Space structure is exposed read-only, while
`set_label<I>(...)` changes one leg label without replacing its space.

The [BlockTensor convention](conventions.md) orders output occurrences
before input occurrences in a key. The encoding of an individual quantum
number is independent of its leg position.
`Domain<>` and `Codomain<>` represent the tensor unit.

The earlier `conjugate<T>` / `co<T>` direction-wrapper proposal conflated these
axes and is no longer the intended design. Moving a leg between domain and
codomain is an explicit wire-bending operation that toggles object duality.
See [Spaces, Duals, and Tensor Morphisms](spaces_duals_and_morphisms.md).

A U(1) MPS site has the following morphism boundary.

```text
(left_bond, local_space) <- (right_bond)
```

This does not require direction variants of `BlockSpace` or `QNumList`.

## Space and Morphism Status

The [finite U(1) DMRG path](../tensor_network/two_site_dmrg_sweeps.md)
uses the dual-space adaptor and compares connected spaces including their labels.

### Deferred space-level helpers

Likely next convenience helpers on spaces:

- `find_block(q)` / `index_of(q)` on `BlockSpace`
- `dim(q)` on `BlockSpace`
- space-level coercion for `QNumList` and `BlockSpace`
- space-level shift helpers in the old `delta_shift` spirit

### Implemented space dualization

The morphism layer defines generic `Dual<S>` using the symmetry's value-level
`dual(QNum)` operation. It does not require parallel concrete families such as
`DualBlockSpace` and `DualLocalSpace`. Dualization is a categorical adaptor of
the space and preserves the occurrence order of the underlying basis.
`qnums()` lazily dualizes the charges in that order. For block spaces,
`dims()` borrows the underlying dimensions unchanged and `sectors()`
yields dualized `BlockSector` values.

### Deferred inverse regularization metadata

The current regularization helpers provide the forward block/index mapping
needed to coalesce sparse spaces explicitly. Later work may also want:

- explicit inverse mapping helpers
- tensor-reshape metadata derived from the regularization
- eventually actual transform operators where needed

The first U(1) DMRG path does not require those operators yet.

## Keeping Code and Docs in Sync

The symmetry headers reference this document directly so that API changes are
more likely to prompt a doc update in the same patch. If you change the public
surface of `Symmetry`, `QNum`, `QNumList`, `BlockSpace`,
`IrregularSpace`, `LocalSpace`, `QNumSpace`, `DenseSpace`, `Domain`,
`Codomain`, `U1`, `Z(N)`, `Parity`, `FermionParity`, `SU2` or `SymbolTable`, update both of the following.

- this file
- the relevant header comments in `src/uni20/symmetry/`
