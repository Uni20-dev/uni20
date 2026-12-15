# BlockTensor boundary and index conventions

These are the conventions that `BlockTensor` implements. They were adopted in
[the codomain-first migration](https://github.com/Uni20-dev/uni20/issues/382);
earlier code took the domain first. Dense `Tensor` has no morphism boundary.
[The Mathematics of BlockTensor](https://github.com/Uni20-dev/uni20/blob/main/docs/latex/block-tensor-mathematics.pdf) is the
long-form reference, with definitions, diagrams and the rules each operation
obeys.

## Type, indices, and matrix view

A map from inputs `W₁ ⊗ … ⊗ Wₙ` to outputs `V₁ ⊗ … ⊗ Vₘ` has type
`BlockTensor<T, Codomain<V…>, Domain<W…>, Storage>`. The optional fifth
argument is the [category](categories.md), which defaults to
`symmetry::BosonicAbelian`. Write its coefficient as
`t[v₁,…,vₘ, w₁,…,wₙ]`. In equations below a semicolon marks the split.
Each side retains its own left-to-right order. In bra-ket notation the coefficient
multiplies `|v₁…vₘ⟩⟨w₁…wₙ|`.

Printed boundaries use `(V…) <- (W…)`, with the outputs on the left and the
inputs on the right. For example, a map from `W1 ⊗ W2` to `V` prints its
boundary as `(V) <- (W1, W2)`.

The sector matrix has output rows and input columns. For a single-sector map
from three input states to two output states, the matrix is 2 × 3. With
zero-based indices, `t[1,2]` is the amplitude from the third input state to
the second output state. Dense blocks use column-major order with the first
dense axis fastest. Block keys traverse the same ordered legs, recording only
legs that contribute a key coordinate. A leg can contribute a key coordinate
without contributing a dense axis. [Space representations](block_tensor_prototype.md)

TensorKit writes `TensorMap(codomain ← domain)` and numbers the codomain legs
first starting at 1. Uni20 uses the same order with zero-based positions.
[TensorKit tensor maps](https://github.com/QuantumKitHub/TensorKit.jl/blob/main/docs/src/man/tensors.md)

## Composition and partial contraction

`contract(L, R)` composes the maps as `L ∘ R`, applying `R` first. `L * R` is the same call. The domain of `L` matches
the codomain of `R` leg by leg in the same order, including space labels.
The coefficient of the result is `Σₓ L[v…; x…] R[x…; w…]`.

`contract_adjacent<N>(L, R)` joins the last N inputs of `L` to the first N
outputs of `R`, in order. For example, if `L : (a,x,y) → (b,c)` and
`R : (d,e) → (x,y,f)`, the two-leg contraction has boundary
`(b,c,f) ← (a,d,e)` and coefficient `Σₓᵧ L[b,c; a,x,y] R[x,y,f; d,e]`.
In general the outputs are `L.codomain + R.codomain[N:]` and the inputs are
`L.domain[:n−N] + R.domain`, where `n` is the number of inputs of `L`.
Drawing `R` above and to the right of `L` exposes this seam without a crossing.
Partial composition is a Uni20 extension to TensorKit's full matrix product.

`contract_adjacent<N, BoundaryEnd::Left>(L, R)` is the pairing of the other
hand. It joins the first N inputs of `L` to the last N outputs of `R`, in
order. For example, if `L : (x,y,a) → (b,c)` and `R : (d,e) → (f,x,y)`, the
result has boundary `(f,b,c) ← (d,e,a)` and coefficient
`Σₓᵧ L[b,c; x,y,a] R[f,x,y; d,e]`. In general the outputs are
`R.codomain[:m−N] + L.codomain` and the inputs are `R.domain + L.domain[N:]`,
where `m` is the number of outputs of `R`. Drawing `R` above and to the left of
`L` exposes this seam without a crossing. The second template argument names
the end of the inputs of `L` that is joined, and `BoundaryEnd::Right` is
`contract_adjacent<N>`. On a square lattice with the vertex
`T : (l,d) ← (u,r)`, a vertical bond joins the first input of the lower vertex
to the last output of the upper one, which is this pairing with N = 1:
`contract_adjacent<1, BoundaryEnd::Left>(lower, upper)`.

The operands of the other-hand pairing are read through bends, and the result
is written through one, so no tensor is copied. The joined legs lie in the
middle of each stored block, so the dense backend may need to pack blocks
before multiplication.

`tensor_product(L, R)` places `L` to the left of `R` and joins nothing. For
`L : W → V` and `R : W′ → V′` the result is `(V,V′) ← (W,W′)` with coefficient
`L[v; w] R[v′; w′]`. It is `contract_adjacent<0>(L, R)`.

## Planar trace

`trace<BoundaryEnd::Right>(t)` joins the last output of `t` to its last input
and sums over them. For `t : (w₁,…,wₙ,x) → (v₁,…,vₘ,x)` the result is
`(v₁,…,vₘ) ← (w₁,…,wₙ)` with coefficient `Σₓ t[v₁,…,vₘ,x; w₁,…,wₙ,x]`.
`trace<BoundaryEnd::Left>(t)` joins the first output to the first input in the
same way. The two joined spaces must be equal. They are neighbours in the
cyclic order of the legs, so no leg is crossed. Repeating either trace gives
the full trace of a map from a list of spaces to itself.

The joined spaces may be empty. The sum then has no terms and the result is
zero: a sparse result stores no block, and a complete result stores zeros at
the operation precision.

A trace that joins legs that are not neighbours crosses the legs between them.
Closing a strip into a torus is an example. For bosonic Abelian tensors,
[the positional operations](block_tensor.md#positional-contraction-and-partial-trace)
supply the permutations. For `T : (l,d) ← (u,r)` with equal left and right
spaces, `partial_trace<AxisPair{0,3}>(T)` gives `M[d,u] = Σₓ T[x,d;u,x]`.
`contract_pairs<AxisPair{i,j}, ...>(L, R)` uses the same zero-based,
codomain-first numbering independently on each operand. On both sides the
surviving legs of `L` precede those of `R`.

## MPS sites, centers, and environments

Uni20 uses the MPSKit orientation for a site, `(left, physical) ← right`.
At fixed physical state its block has left-bond rows and right-bond columns.
The right input of one site matches the first output of its right neighbor, so
`contract_adjacent<1>(site_i, site_i_plus_1)` gives the center directly.

```text
C[l,p,q; r] = Σₘ A[l,p; m] B[m,q; r]
```

An MPO site follows MPSKit's `W ⊗ S ← N ⊗ E`: it has boundary
`(left auxiliary, physical out) ← (physical in, right auxiliary)` and key
`(left auxiliary, bra, ket, right auxiliary)`. Its auxiliary legs run right to
left, like the MPS bonds, and for U(1) it obeys
`q_left_aux + q_out = q_in + q_right_aux`. A two-site local operator has key
`(out₁, out₂, in₁, in₂)`.

An environment has boundary `(bra bond, dual(MPO auxiliary)) ← ket bond`, the
same for the left and right environments, and obeys `q_bra = q_ket + q_aux`.
Its block at fixed auxiliary state has bra rows and ket columns. MPS sites,
two-site centers and environments have the same flat key order as before the
migration. MPO sites do not: their key changed from
`(left auxiliary, ket, right auxiliary, bra)` to
`(left auxiliary, bra, ket, right auxiliary)`.

The left boundary of an MPS or MPO is the vacuum. The right boundary carries
the irrep of the state (`ψ : R → P₁ ⊗ … ⊗ P_N`) or of the operator
(`O : P^⊗N ⊗ R → P^⊗N`, an irreducible tensor operator). Neither needs a dual.
Today's environment cache supports the vacuum at both MPO boundaries.
[Orientation decision](https://github.com/Uni20-dev/uni20/issues/382#issuecomment-7491349873) · [MPO and boundary conventions](https://github.com/Uni20-dev/uni20/issues/388) · [MPSKit site tensors](https://github.com/QuantumKitHub/MPSKit.jl/blob/main/src/states/abstractmps.jl)

## Drawing, cyclic order, and bends

Read a diagram from top to bottom. Inputs run across the top from left to
right and outputs across the bottom from left to right. Arrows on primal wires
point down and arrows on dual wires point up.

```text
            w₁ ↓    w₂ ↓
           ┌───┴───────┴───┐
           │       t       │
           └───┬───┬───┬───┘
            v₁ ↓ v₂ ↓ v₃ ↓
```

A diagram may instead run diagonally, from top right to bottom left. Inputs
then sit on the top or right of a box and outputs on the bottom or left, as in
the matrix reading `y = M x`. Inputs read along the top edge from left to
right and then down the right edge; outputs read down the left edge and then
along the bottom edge from left to right. The first legs of both sides meet at
the top-left corner and the last legs at the bottom-right corner. Here
`t : (v₁, v₂, v₃, v₄) ← (w₁, w₂, w₃, w₄)`:

```text
                w₁ ↓   w₂ ↓
              ┌────┴──────┴────┐
       v₁ ←───┤                ├───← w₃
              │       t        │
       v₂ ←───┤                ├───← w₄
              └────┬──────┬────┘
                v₃ ↓   v₄ ↓
```

Both layouts number the legs the same way and give the same cyclic order, so
a diagram generator can offer either. In the diagonal layout the adjoint is
the reflection across the top-left to bottom-right diagonal.

Starting at the bottom left and walking counter-clockwise gives the all-out
cyclic list `(v₁,…,vₘ, w̄ₙ,…,w̄₁)`. The reversal occurs in this walk.
The stored input indices still run from `w₁` to `wₙ`. For U(1) the all-out
charge sum vanishes, equivalently the total output and input charges agree.

A planar bend moves a leg between the two lists at their common left or right
end. It flips the space's duality automatically (`S ↔ Dual<S>`), preserving the
physical wire arrow. The caller selects the side to move *from* and the end.
Here a bar denotes the dual of the moved space.

| Source and end | New codomain, in index order | New domain, in index order |
|---|---|---|
| First input at left | w̄₁, v₁,…,vₘ | w₂,…,wₙ |
| First output at left | v₂,…,vₘ | v̄₁, w₁,…,wₙ |
| Last output at right | v₁,…,vₘ₋₁ | w₁,…,wₙ, v̄ₘ |
| Last input at right | v₁,…,vₘ, w̄ₙ | w₁,…,wₙ₋₁ |

`repartition<Side, End, Count>(t)` bends `Count` legs one after another, as a
single view. They arrive on the other side in reverse order. For
`t : (a,b,c) ← (d,e)`:

| Call | Result |
|---|---|
| `repartition<MorphismSide::Codomain, BoundaryEnd::Right, 2>(t)` | `(a) ← (d,e,c̄,b̄)` |
| `repartition<MorphismSide::Codomain, BoundaryEnd::Left, 2>(t)` | `(c) ← (b̄,ā,d,e)` |
| `repartition<MorphismSide::Domain, BoundaryEnd::Left, 1>(t)` | `(d̄,a,b,c) ← (e)` |
| `repartition<2>(t)` | `(a,b) ← (d,e,c̄)` |
| `repartition<4>(t)` | `(a,b,c,ē) ← (d)` |
| `transpose(t)` | `(ē,d̄) ← (c̄,b̄,ā)` |

`repartition<N>(t)` bends legs at the right end, in whichever direction is
needed, until there are N outputs. It is TensorKit's `repartition(t, N)`.
`transpose(t)` bends every leg: the inputs go around one end and the outputs
around the other, and both ways of turning give the same tensor.

Each row and its inverse preserve the cyclic list up to rotation. To move an
interior leg, first bring it to an end with a permutation. For ordinary
bosonic exchange the coefficient is one. A braided category needs the actual
crossing. Right-end bends correspond to TensorKit's `repartition` with one
fewer or one more output. TensorKit's `transpose(t, (p₁, p₂))` can specify
a cyclic rearrangement such as a left-end bend, while plain `transpose(t)`
rotates the diagram by 180°. The background to issue #348 uses “transpose” for the more general cyclic rearrangement.
Left and right bends can have different pivotal, Frobenius–Schur or twist
factors in other categories. [TensorKit index manipulations](https://github.com/QuantumKitHub/TensorKit.jl/blob/main/docs/src/man/indexmanipulations.md) · [Categorical bends](https://github.com/Uni20-dev/uni20/issues/348)

## Adjoint, transpose, and SVD

The adjoint reflects the diagram across a horizontal line and reverses the
arrows. It exchanges the input and output groups, preserves order within each
group, and conjugates the coefficients. In particular,
`t†[w₁,…,wₙ; v₁,…,vₘ] = conj(t[v₁,…,vₘ; w₁,…,wₙ])`.
The planar transpose, `transpose(t)`, rotates the diagram by 180 degrees. This reverses the
order along each edge and exchanges sides with duality bends. Rotation alone
does not complex-conjugate a coefficient. Numerical `conj(t)` leaves the
boundary in place.

For `t : W → V`, a sector SVD gives `t = U S V†` with bond space `B`.
The left singular vectors are `U : B → V`, the diagonal is `S : B → B`,
and the adjoint of the right singular-vector matrix is `V† : W → B`. The
matrix passed to the dense factorization already has the operator's row and
column order.
[Block SVD](block_tensor.md#9-block-svd-decomposition-selection-and-materialization)
