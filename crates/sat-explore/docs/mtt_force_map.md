# MTT force-map onto `canonical_eml` — feasibility study

Followup to `lsta_force_map.md` (LSTAs DROPPED). Item 40's pointer was
**macro tree transducers** (Engelfriet & Vogler 1985; Engelfriet & Maneth
1999, 2002, 2005; Maneth survey 2015). Question: can we express
`canonical_eml : R_a × R_b → R_{a+b+1}` as an MTT and use MTT composition
to build `R_K → R_{K+2}` symbolically?

## 1. MTT definition (Engelfriet-Vogler 1985)

`M = (Q, Σ, Δ, q₀, R)` where:

- `Q` ranked alphabet of **states with rank ≥ 1**. State of rank `k+1`
  is a function taking one input subtree and `k` **context parameters**
  `y₁..y_k` (output trees).
- `Σ, Δ` ranked alphabets of input/output symbols.
- `q₀ ∈ Q` initial state of rank 1.
- `R` rules of the form `q(σ(x₁,…,x_n), y₁,…,y_k) → t` where `t` is built
  from `Δ`-symbols, the `y_j` (context parameters), and recursive calls
  `q'(x_i, t₁,…,t_{k'})`. **Input variables `x_i` may appear only inside
  recursive calls** — they are not output symbols.

Two derivation modes: **outside-in (OI)** — never reduce inside a
`y_j` until the surrounding `q`-call resolves; **inside-out (IO)** —
substitute trees for parameters before further reduction. For
deterministic MTTs the two agree.

## 2. Class identification for `canonical_eml`

Single MTT `M_eml` over input `Σ = {Pair:2, One:0, Var0:0, NegInf:0,
Exp:1, Ln:1, Sub:2, Recip:1, Zero:0, Undef:0}` and output `Δ = Σ \
{Pair}`. The entry state `q₀` is rank 1 (no parameters): `q₀(Pair(x_L,
x_R)) → q_sub(x_L, q_lnpar(x_R))` where:

- `q_exp(σ(...)) → ...` realises `canonical_exp` (one input, no
  parameters; rank 1).
- `q_ln(σ(...)) → ...` realises `canonical_ln` (rank 1).
- `q_sub(x_L, y) → ...` realises `canonical_sub` with the rewritten
  right operand stored in **context parameter `y`** (rank 2).
- `q_lnpar(x_R) → y_R-as-output` builds the lhs to pass as `y`.

Classification:

- **Deterministic.** First-match ordering on RHS gives a single rule per
  state per input top-symbol (after exhaustive case-splitting on the
  `Sub` LHS — see §3 for the explosion).
- **Linear.** Each input variable `x_i` appears at most once on the RHS
  of every rule (output is bounded by input subtree).
- **Non-deleting?** Not on the surface: e.g. `Sub(x,x) → 0` deletes both
  occurrences. The MTT encoding has to be linear by routing the duplicate
  through context parameters and an equality test, which an MTT cannot
  do directly (MTTs match on the input top symbol, not on tree
  equality).
- **Bounded copying.** `SubSubXYSubXZ : Sub(Sub(x,y), Sub(x,z)) → Sub(z,y)`
  needs to see the same `x` in two positions. MTTs handle this through
  rules that recurse only down the *outer* `Sub` and consult a finite
  state on the inner trees — but kernel-faithful pattern matching is
  defined modulo `Eq`, which is a non-regular predicate on arbitrary
  trees. Maneth's bounded-copying result (Maneth 2002) covers the
  shape side but not the equality test.

**Net:** `canonical_eml` is *not* directly a linear non-deleting MTT.
It is expressible as a **deterministic MTT with regular look-ahead**
(MTT^R) provided every "equality of subtrees" precondition is replaced
by "structural shape predicate decidable by a bottom-up tree automaton"
(BU-DTA running alongside the MTT). At each `Sub`-rewrite, the BU-DTA
state at the children encodes "is this canonically `Zero`?", "is this
`Undef`?", "is this `Ln(_)`?", "is this `Sub(0, _)`?", etc. Equality
of two arbitrary trees is **not** BU-decidable, so `SubSelf` (`Sub(x,x)
→ 0`) and `SubSubXYSubXZ` cannot be encoded faithfully; the MTT
**conservatively skips them** and leaves the unreduced `Sub(x,x)` /
`Sub(Sub(x,y),Sub(x,z))` form. This is a *kernel-incomplete* MTT
in the §13 sense.

## 3. Composition closure — what the literature actually says

| Class | Composition closed? | Equivalence decidable? | Source |
|---|---|---|---|
| Top-down det. tree transducer (TDTT) | **No**; hierarchy collapses for specific cases only | **Yes** (Ésik 1980) | Engelfriet 1975 |
| Linear non-deleting TDTT | **No** (Fülöp-Maletti 2013) | Yes | arXiv:1301.1514 |
| **Det. MTT (full class)** | **No.** `MTT^n ⊊ MTT^{n+1}` for all n (Engelfriet-Maneth 2002) | **OPEN problem since 1985** | Maneth 2015 survey |
| Det. MTT, **linear size increase** (= MSO-tree-translations) | **Yes** (collapses to one MTT) | **Yes** (Engelfriet-Maneth 2006) | LICS 2006 |
| Det. MTT, **monadic input/output** | (no general result) | **Yes** | Maneth 2015 |
| Det. MTT with **single-use restriction** + reg. lookahead | **Yes** (= MSO-defined) | Yes | Engelfriet-Maneth 1999 |
| **Linear multi bottom-up tree transducer (l-MBOT)** | **Yes** | Yes (with linearity) | Engelfriet-Lilin-Maletti 2009 |

The critical theorem for us: **composition of det. MTTs of linear size
increase (LSI) is again a det. MTT of LSI**, and LSI is exactly the
class of **MSO-definable tree translations**. `canonical_eml` *is*
of linear size increase: `|canonical_eml(L,R)| ≤ |L| + |R| + 1` because
every kernel-faithful rule is size-non-increasing. So the closure
theorem applies — *if we can squeeze `canonical_eml` into the LSI/MSO
class*, composition is closed, equivalence is decidable, and the
hierarchy `R_K → R_{K+2} → R_{K+4} → …` collapses to a single MTT.

## 4. Explicit MTT for K=3 (R_1 = {One, Var0, NegInf}; 3 atoms)

Note: the task brief hypothesised "4 atoms / 16 input pairs / 13
outputs". The repo's `LeafKind::ALL` is **3 atoms** through K=9; `Var1`
joins only at K ≥ 11. So K=3 has **9 input pairs**, collapsing to **7
distinct canonical outputs** (computed below).

Encode `Pair(L,R)` as a binary input symbol. States:

- `q₀` rank 1 — entry.
- `q_e` rank 1 — `canonical_exp`-image.
- `q_l` rank 1 — `canonical_ln`-image.

Rules (RHS uses `Δ = {Sub:2, Ln:1, Recip:1, Exp:1, Zero:0, Undef:0, One:0, Var0:0, NegInf:0}`):

```
q₀(Pair(x_L, x_R)) → sub_combine(q_e(x_L), q_l(x_R))   ;; via inlined Sub rules

q_e(One)    → Exp(One)
q_e(Var0)   → Exp(Var0)
q_e(NegInf) → Zero          ;; ExpNegInf

q_l(One)    → Zero          ;; LnOne
q_l(Var0)   → Ln(Var0)
q_l(NegInf) → Undef         ;; LnNegInf
```

`sub_combine(a, b)` is **inlined as 9 specialised rules** indexed by
`(top(a), top(b))` because MTTs match only the top input symbol. Each
case applies kernel-faithful `Sub`-rules at most once:

| L | R | q_e(L) | q_l(R) | output |
|---|---|---|---|---|
| One    | One    | Exp(One)  | Zero      | Exp(One)             |
| One    | Var0   | Exp(One)  | Ln(Var0)  | Sub(Exp(One),Ln(Var0)) |
| One    | NegInf | Exp(One)  | Undef     | Undef                |
| Var0   | One    | Exp(Var0) | Zero      | Exp(Var0)            |
| Var0   | Var0   | Exp(Var0) | Ln(Var0)  | Sub(Exp(Var0),Ln(Var0)) |
| Var0   | NegInf | Exp(Var0) | Undef     | Undef                |
| NegInf | One    | Zero      | Zero      | Zero                 |  ;; SubSelf
| NegInf | Var0   | Zero      | Ln(Var0)  | Ln(Recip(Var0))      |  ;; SubZeroLn
| NegInf | NegInf | Zero      | Undef     | Undef                |

7 distinct outputs. **Note** `SubSelf` fires on a *concrete* equality
of two `Zero`-typed sub-results, not on a generic `x=x` test — so it
fits the BU-look-ahead encoding. For larger K the equality test
becomes non-regular and the MTT must skip it (§2 above).

The whole K=3 MTT is **3 states + 12 rules**, ~50 LoC in Bahr's
`compdata-automata` Haskell DSL, or ~150 LoC in plain Rust (enum +
match table).

## 5. Composition: does `M_eml ∘ M_eml` close?

`M_eml` over `Σ_3 = R_1 ∪ {Pair}` produces output over `Δ_3 = R_3`. To
iterate, we need to apply `M_eml` to a tree whose leaves are *trees in
R_3* — i.e. take the output alphabet of one stage as the input alphabet
of the next. Standard MTT composition does this exactly: given
`M_1 : Σ → Δ` and `M_2 : Δ → Γ`, the composition `M_2 ∘ M_1 : Σ → Γ`
is the standard pipelined tree translation, and **for LSI det. MTTs
the composition is again realised by a single MTT** (Engelfriet-Maneth
2006). The construction is roughly quadratic in `|M_1|·|M_2|` states
and rule-set.

**Three real obstacles for our `canonical_eml` use case:**

1. **`canonical_eml` operates on `Pair(L, R)`** — its input alphabet is
   `Σ` with the `Pair` constructor. To iterate at K+2, we need to feed
   it pairs of K-trees. The natural composition `R_{K+2} = ⋃_{a+b=K-1}
   Pair(R_{2a+1}, R_{2b+1}) → canonical_eml` is not `f ∘ f` but rather
   `canonical_eml ∘ Pair_K`, where `Pair_K` is a non-deterministic
   pairing transducer. Non-determinism breaks the determinism premise
   of the LSI-composition theorem.
2. **Kernel-incompleteness compounds.** Every level of composition
   adds another layer of `Sub(x,x)` / `Sub(Sub(x,y),Sub(x,z))` cases
   the MTT will leave unreduced (no BU-DTA can decide equality). After
   K iterations we accumulate (K choose 2) potentially-unreduced
   patterns. The literature has nothing to say about this; it's a
   fundamental gap between MTT pattern matching and rewrite-modulo-eq.
3. **Universe of canonical forms is non-regular.** `R_K` (the set of
   canonical forms at size K) is **not** a regular tree language for
   any K ≥ 11 (cf. AC-hash audit in `tests/ac_hash_eval.rs`). The
   target language of our MTT cannot be exactly characterised by a
   tree automaton, so we cannot use MSO/LSI tightness to constrain
   the output. The MTT produces a *superset* of `R_K` and we still
   need a separate canonicalisation pass on the output — defeating
   the closure-as-replacement-for-enumeration goal.

## 6. Implementation effort

- **Stage A — K=3 / K=5 / K=7 MTT prototype** (3 atoms, 9 pairs, finite
  case-split): ~400 LoC Rust, 2 person-weeks. Uses `compdata-automata`
  semantics translated to a plain enum-based MTT runner. Worth doing
  *if* we want a third audit channel against `egglog` and `canonical_eml`.

- **Stage B — generic LSI det. MTT engine** with BU regular-look-ahead,
  compose-and-minimise, equivalence-check via MSO-translation: ~3000
  LoC Rust + a port of Bahr's Haskell `compdata-automata` (1500 LoC
  Haskell to translate). 4–6 person-weeks. **Limited by** the
  non-LSI nature of canonical_eml at K ≥ 5 (because `SubSelf` would
  need non-regular look-ahead).

- **Stage C — full det. MTT runner (no LSI restriction)**: gives us
  composition syntactically but **no decidable equivalence** and
  **provably infinite composition hierarchy** (Engelfriet-Maneth 2002).
  We would still need an out-of-band canonicalisation step, so no win
  over the current FST hash-cons pipeline.

Total realistic upper bound: **6–8 person-weeks for Stage A+B**, with
material design risk concentrated in the BU-look-ahead encoding of
kernel-incomplete rules (`SubSelf`, `SubSubXYSubXZ`, etc.).

## 7. Verdict: **TRACK** (do not DROP, do not PROMOTE yet)

MTTs are the structurally-correct framework — *unlike* LSTAs they are
**transducers, not recognisers**, and **the deterministic LSI subclass
IS closed under composition with decidable equivalence**
(Engelfriet-Maneth 2006). That's exactly the property §13.11.15
wanted from LSTAs. The Haskell `compdata-automata` (Bahr 2013) gives
us a working reference implementation to port.

Three things stop us from PROMOTING right now:

1. **`SubSelf`-style rules require equality on arbitrary subtrees**,
   which is non-regular. We'd ship a kernel-incomplete MTT. Need to
   measure: at K=7/9/11, what fraction of pairs hits one of these
   non-regular rules? If <5%, kernel-incompleteness is acceptable.
2. **Pairing is non-deterministic.** The composition closure theorem
   requires determinism. Either restrict to a deterministic pairing
   (e.g. lexicographic merge of two streams) or drop into the
   non-deterministic LSI MTT class, where composition closure is
   known but equivalence becomes harder.
3. **Output is a superset of `R_K`.** Closure is composition-of-
   transducers, not closure-modulo-canonical-form. Until we have a
   measurement of how much canonicalisation work remains after MTT
   composition, the LoC trade-off vs. the FST hash-cons pipeline is
   unknown.

**Action item:** record the MTT status in `docs/research/README.md`,
`docs/research/ONBOARDING.md`, or `docs/research/not_pursued.md`
rather than `STATUS.md`, which is now reserved for streaming/frontier
work. Gate a Stage-A K=3/K=5 prototype on completing the §6 fraction
measurement (Step 1) first. The measurement is ~50 LoC against the
existing `canonical_eml` Rust function — count how many K=7 / K=9 /
K=11 canonical-form outputs would be missed by an MTT that skips
`SubSelf` and `SubSubXYSubXZ`. If the miss rate is ≥ 25% at K=11,
**downgrade to DROP** with a one-line pointer to MBOT (linear multi
bottom-up tree transducer, Engelfriet-Lilin-Maletti 2009) as the next
candidate — MBOTs are also composition-closed and can handle some
non-linear copying.

## 8. References

- Engelfriet, Vogler. *Macro tree transducers.* J. Comp. Syst. Sci.
  31(1):71-146, 1985. https://research.utwente.nl/en/publications/macro-tree-transducers
- Engelfriet, Maneth. *Macro tree transducers, attribute grammars,
  and MSO definable tree translations.* Inf. & Comp. 154(1):34-91, 1999.
- Engelfriet, Maneth. *Output string languages of compositions of
  deterministic macro tree transducers.* JCSS 64(2):350-395, 2002.
- Engelfriet, Maneth. *The equivalence problem for deterministic MSO
  tree transducers is decidable.* IPL 100(5):206-212, 2006. arXiv:cs/0506014
- Maneth. *A survey on decidable equivalence problems for tree
  transducers.* IJFCS 26(8):1069-1100, 2015. arXiv:1405.5597
- Fülöp, Maletti. *Composition closure of ε-free linear extended top-down
  tree transducers.* DLT 2013. arXiv:1301.1514
- Bahr. *Programming macro tree transducers.* WGP 2013. Hackage:
  `compdata-automata` v0.9.2, module `Data.Comp.MacroAutomata`.
