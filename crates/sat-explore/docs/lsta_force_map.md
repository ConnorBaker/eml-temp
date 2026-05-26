# LSTA force-map onto `R_K` — feasibility study

Source: Abdulla, Y.-G. Chen, Y.-F. Chen, Holík, Lengál, Lin, Lo, Tsai.
*Verifying Quantum Circuits with Level-Synchronized Tree Automata.*
POPL 2025 / arXiv:2410.18540. Prototype: [`fmlab-iis/AutoQ`](https://github.com/fmlab-iis/AutoQ)
(C++, ~45 kLoC total ex parser; LSTA core is ~1.3 kLoC across
`aut_description.hh` + `reduce.cc` + `inclusion/*`).

## 1. LSTA definition (Def. 5, §3.1)

`A = ⟨Q, Σ, Δ, R⟩` where:

- `Q` finite states, `R ⊆ Q` root states, `Σ` a **ranked** alphabet with
  ranks in `{0, 2}` (leaves and binary internals only).
- `Δ` is a set of transitions of the shape `q —C→ f(q₁, q₂)` (internal)
  or `q —C→ f` (leaf), with `C ⊆ ℕ₀` a finite **choice set**.
- Determinism-ish well-formedness: `top(δ₁) = top(δ₂) ⇒ ℓ(δ₁) ∩ ℓ(δ₂) = ∅`.
- Run `ρ : dom(T) → Δ` is accepting iff `top(ρ(ε)) ∈ R` **and**
  `∀d ∈ ℕ : ⋂_{δ ∈ level(ρ,d)} ℓ(δ) ≠ ∅` — every level shares a common
  choice. `L(A)` is the set of **perfect** binary trees with an accepting run.

## 2. Properties (Thms 12–15)

| Operation       | Closed? | Complexity                                  |
|-----------------|---------|---------------------------------------------|
| Union           | Yes     | `O(|A₁| + |A₂|)`, disjoint sum              |
| Intersection    | Yes     | `O(|A₁|·|A₂|)`, product + choice-pair fresh-numbering |
| Complement      | **No**  | Counterexample in §6.1                      |
| Emptiness       | Yes     | **PSPACE-complete**                         |
| Inclusion       | Yes     | **PSPACE-hard, in EXPSPACE**                |
| Single-qubit op | Yes     | Quadratic in `|A|`                          |

The intersection construction (key force-map operator) is standard product
plus `N(C₁ × C₂)`: every choice-pair gets a **fresh natural** to keep the
disjointness invariant. This is local; no fixpoint.

## 3. Force-map onto R_K

**Encoding.** EML trees use `Σ = {EML : 2, x : 0, 1 : 0}` — rank ∈ {0,2}. Match.
But our trees are **not perfect**: `R_K` mixes shapes, e.g., a K=7 form
might be `EML(EML(x,1), EML(x,EML(x,1)))` — leaves at depths 2, 2, 2, 3, 3.
LSTAs accept **only perfect binary trees** (§3.1: domain is `{0,1}*`,
all leaf nodes at the same height). This is the first hard wall.

**Workaround (encoding via padding).** Lift `Σ → Σ ∪ {pad : 0}` and pad
every short branch with `pad` leaves so all branches have height
`max_depth(K) = K − 1` (≈ ⌈log₂(K+1)⌉ to K-1 depending on shape). For K=17
worst case, max depth is 8 — `pad`-fillers can still represent every shape
as a perfect height-8 tree. But this destroys "size = K" as a structural
invariant: many distinct K trees encode to the same perfect height-8 tree
unless we *also* tag depth at every internal node, which doubles `|Σ|·K`.

**Composition.** We need `R_{K+2} = ⋃_{a+b=K−1} canonical_eml(R_{2a+1}, R_{2b+1})`.
This is **substitution** `EML(t_L, t_R)` for `t_L ∈ R_a`, `t_R ∈ R_b`.

- LSTA **union** trivially handles "any tree from `R_a ∪ R_b`": disjoint
  sum, `O(|A_a|+|A_b|)`. Good.
- LSTA **substitution at the root** (`EML(t_L, t_R)` from two LSTAs) is
  **NOT** one of the listed closure operators. The standard TA "tree
  product/concat" trick — add a fresh root state `q_root —{1}→ EML(q_L, q_R)`
  joining the root states of `A_L` and `A_R` — does work in principle, but
  LSTAs need a globally-consistent choice at every level. Combining
  `A_L`'s level-`d` choices with `A_R`'s level-`d` choices (after the new
  root adds a level) requires either (a) renaming choices so they are
  **shared** between the two automata, or (b) accepting that there is no
  required cross-side synchronization, in which case the level-`d`
  intersection condition would force `C_L ∩ C_R ≠ ∅` and we lose runs.
- After substitution we must apply `canonical_eml`, i.e., a **rewrite
  system** on trees. LSTAs are recognizers, not transducers. There is no
  built-in operator equivalent to "image of the rewrite-closure of `R_a × R_b`
  under `EML`". We would need to interleave LSTA construction with an
  external rewriting layer.

**`canonical_eml` is K-preserving by definition** (it picks a canonical
representative of the equivalence class at *the same K*). So if we have
`R_a`, `R_b` as LSTAs we can in principle build `LSTA(EML(A_L, A_R))` then
**reduce modulo `canonical_eml`** by inclusion-checking each candidate
against an LSTA of "non-canonical forms" — but the only known way to
*construct* the canonical-form LSTA is to enumerate, canonicalize, and
re-insert. That defeats the purpose: the FST already does this.

## 4. Gaps

1. **Perfect-tree restriction.** Our `R_K` is shape-heterogeneous. Padding
   is workable but loses the K-as-size invariant. LSTA inclusion blows up
   on the padded representation.
2. **No tree concatenation closure operator.** Even with padding, gluing
   two LSTAs at a fresh `EML`-root requires unifying choice-spaces. Doable
   ad-hoc but unproven; not in the paper's theorem list.
3. **`canonical_eml` is a rewrite, not an automaton operation.** LSTAs
   recognize languages; they don't apply rewrite rules. The composition
   closure we want is `canonical_eml ∘ (EML : R_a × R_b → R_{a+b+1})` —
   a tree transducer, not a recognizer.
4. **Sub** (non-commutative `Sub` operator in extended EML drafts) is fine
   for LSTAs (rank-2 ranked symbol) — no closure violation. But it brings
   no new help either.
5. **Inclusion is EXPSPACE.** Even if we got `R_K` as an LSTA, deciding
   "does the K-minimal target appear?" is decision-procedure-heavy
   compared to the current FST hash-lookup (constant-time).

## 5. Implementation skeleton (if pursued)

```rust
pub struct Lsta<Sym, State, Choice = u32> {
    states: Vec<State>,
    roots: SmallBitSet,
    leaf_trans:     Vec<(State, ChoiceSet<Choice>, Sym)>,
    internal_trans: Vec<(State, ChoiceSet<Choice>, Sym, State, State)>,
}

impl<S, Q> Lsta<S, Q> {
    pub fn union(&self, other: &Self) -> Self;        // disjoint sum
    pub fn intersection(&self, other: &Self) -> Self; // product, fresh-N(C×C)
    pub fn is_empty(&self) -> bool;                   // PSPACE
    pub fn is_included_in(&self, other: &Self) -> bool; // EXPSPACE
    pub fn reduce_bisim(&mut self);                   // Alg 5
    // not in the paper, would need invention:
    pub fn substitute_at_root(&self, op: S, l: &Self, r: &Self) -> Self;
}
```

Effort estimate: **3–4 person-weeks** to port the LSTA core (Defs 5,
Algs 1–5 from §3 and §6 — `aut_description.hh` + `reduce.cc` +
`inclusion/*` ≈ 1.3 kLoC C++ → ~1.5–2 kLoC idiomatic Rust). Add **2–3
weeks** for the rewrite/transducer layer that isn't in the paper. Total
**5–7 person-weeks** with material design risk on the transducer layer.

## 6. Alternatives

| Model                         | Composition closure? | Notes                                        |
|-------------------------------|----------------------|----------------------------------------------|
| Symbolic TAs (D'Antoni-Veanes)| No (recognizer)      | Same gap as LSTAs                            |
| Weighted TAs                  | Partial              | Can encode `K = size` as weight; still recognizers |
| **Top-down det. tree transducers (TDTT)** | **Yes (closed under composition)** | But: equivalence undecidable; canonical-form rewrite likely not deterministic top-down |
| Macro tree transducers (MTTs) | Yes (under restrictions) | Closer to what we want; decidable equivalence in special cases |

TDTT/MTTs are the structurally-correct fit; LSTAs are not.

## 7. Verdict: **DROP**

The §13.11.15 force-map claim ("LSTAs are uniquely composition-closed on
trees, FSTs structurally cannot do this") is incorrect. The LSTA paper
proves closure under **union, intersection, emptiness, inclusion** — not
under tree composition / substitution / rewriting. LSTAs' headline
advance is *succinctness* (`2^(n−1) → linear` for GHZ states via
level-shared choices) and *decidable inclusion*, neither of which
addresses our `canonical_eml`-closure problem.

Concretely:

1. **Perfect-tree restriction** rules out our shape-heterogeneous `R_K`
   without lossy padding.
2. **No closure operator corresponds to `canonical_eml(R_a, R_b)`** —
   the paper lists union/intersect/empty/incl; tree-substitution is
   absent.
3. **EXPSPACE inclusion** is worse than the current FST O(1) lookup.
4. **5–7 person-weeks** with material design-risk on a layer (rewrite-
   closure as automaton transformation) that the paper does not solve.

If we wanted "automaton-theoretic composition closure on trees", the
right pointer is **macro tree transducers** (Engelfriet–Vogler; closure
under composition under restrictions), not LSTAs. Worth a separate
investigation slot (~2-day lit review). **For Item 40 specifically:
drop; the dismissal in §13.11.15's force-map was overstated, but the
correct answer is still that LSTAs do not give us R_K composition
closure.** Current status belongs in `docs/research/README.md`,
`docs/research/ONBOARDING.md`, and `docs/research/not_pursued.md`;
`STATUS.md` is reserved for streaming/frontier engineering.
