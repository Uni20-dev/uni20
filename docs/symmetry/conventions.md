# BlockTensor boundary and index conventions

These are the target conventions for [the codomain-first migration](https://github.com/Uni20-dev/uni20/issues/382).
The implementation at the start of the migration takes the domain first. Code
examples on this page describe the target API. Dense `Tensor` has no morphism boundary.

## Type, indices, and matrix view

A map from inputs `W₁ ⊗ … ⊗ Wₙ` to outputs `V₁ ⊗ … ⊗ Vₘ` has type
`BlockTensor<T, Codomain<V…>, Domain<W…>, Storage>`. Write its coefficient as
`t[v₁,…,vₘ, w₁,…,wₙ]`. In equations below a semicolon marks the split.
Each side retains its own left-to-right order. In bra-ket notation the coefficient
multiplies `|v₁…vₘ⟩⟨w₁…wₙ|`.

Printed boundaries use `(V…) <- (W…)`, with the outputs on the left and the
inputs on the right. For example, a map from `W1 ⊗ W2` to `V` prints its
boundary as `(V) <- (W1, W2)`.

The sector matrix has output rows and input columns. For a single-sector map
from three input states to two output states, the matrix is 2 × 3. Entry
`t[1,2]` is the amplitude for input state 2 to give output state 1. Dense blocks use column-major order with the first
dense axis fastest. Block keys traverse the same ordered legs, recording only
legs that contribute a key coordinate. A leg can contribute a key coordinate
without contributing a dense axis. [Space representations](block_tensor_prototype.md)

TensorKit writes `TensorMap(codomain ← domain)` and numbers the codomain legs
first starting at 1. Uni20 uses the same order with zero-based positions.
[TensorKit tensor maps](https://github.com/QuantumKitHub/TensorKit.jl/blob/main/docs/src/man/tensors.md)

## Composition and partial contraction

`contract(L, R) = L * R = L ∘ R` applies `R` first. The domain of `L` matches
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

## Drawing, cyclic order, and bends

Read a diagram from top to bottom. Inputs run across the top from left to
right and outputs across the bottom from left to right. Arrows on primal wires
point down and arrows on dual wires point up.

```text
            w₁ ↓       w₂ ↓
           ┌───┴───────┴───┐
           │       t       │
           └───┬───┬───┬───┘
            v₁ ↓ v₂ ↓ v₃ ↓
```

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

Each row and its inverse preserve the cyclic list up to rotation. To move an
interior leg, first bring it to an end with a permutation. For ordinary
bosonic exchange the coefficient is one. A braided category needs the actual
crossing. Right-end bends correspond to TensorKit's `repartition` with one
fewer or one more output. Left-end bends correspond to a cyclic `transpose`.
Left and right bends can have different pivotal, Frobenius–Schur or twist
factors in other categories. [TensorKit index manipulations](https://github.com/QuantumKitHub/TensorKit.jl/blob/main/docs/src/man/indexmanipulations.md) · [Categorical bends](https://github.com/Uni20-dev/uni20/issues/348)

## Adjoint, transpose, and SVD

The adjoint reflects the diagram across a horizontal line and reverses the
arrows. It exchanges the input and output groups, preserves order within each
group, and conjugates the coefficients. In particular,
`t†[w₁,…,wₙ; v₁,…,vₘ] = conj(t[v₁,…,vₘ; w₁,…,wₙ])`.
The planar transpose rotates the diagram by 180 degrees. This reverses the
order along each edge and exchanges sides with duality bends. Rotation alone
does not complex-conjugate a coefficient. Numerical `conj(t)` leaves the
boundary in place.

For `t : W → V`, a sector SVD gives `t = U S V†` with bond space `B`.
The left singular vectors are `U : B → V`, the diagonal is `S : B → B`,
and the adjoint of the right singular-vector matrix is `V† : W → B`. The
matrix passed to the dense factorization already has the operator's row and
column order.
[Block SVD](block_tensor.md#9-block-svd-decomposition-selection-and-materialization)
