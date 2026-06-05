# Not-pursued register

> **Fresh agent? Start at `docs/research/ONBOARDING.md`** for the
> reading order. This file is the "before you propose anything new,
> grep here first" reference.

Documented decisions to NOT pursue specific approaches in the K-minimal
EML synthesis project, with structural reasons. Complementary to
`literature_index.md` (which catalogs references) — this doc captures
the REASONING for the negative decisions, so future agents don't waste
cycles re-relitigating settled questions.

## Companion documents

- `docs/research/literature_index.md` — paper-level references with
  WebFetch-verified citations
- `docs/research/k_minimal_synthesis_strategies.md` — rolling research
  log; §13.11.* sections have the measurement details these entries
  reference
- `docs/research/dfinite_guess_results.md` — D-finite measurement
  detail (referenced from G.0 below)

## What's LANDED (the surviving positive results)

For context: this register documents NEGATIVES. The surviving POSITIVES are:

1. **Narrowing class-change for `sat-explore` representable-subset K-feasible targets**
   - LANDED §13.11.19-22 — current post-fix release scale is ~7,298×
     on K=15 Add, ~12,533× on K=11 Sub, and ~456× on K=11 Ln;
     adversarially validated against 169 probes
   - Code: `crates/sat-explore/src/narrowing.rs`
   - Tests: `narrowing_k15_add`, `narrowing_k11_sub`,
     `narrowing_k11_ln`, `narrowing_adversarial`

2. **Items 8+31 SAT prune** (constant factor, not class change)
   - LANDED §13.11.18 — 96.77% body-clause reduction, 23.5× K=15
     add wall-clock
   - Code: `crates/sat-explore/src/k15.rs::encode_k15_for_shape_pruned`

3. **canon_size_class** through K=15 / K=17 (infrastructure)
   - LANDED §13.11.20 / §13.11.22 — supports narrowing memoization
   - Code: `crates/sat-explore/src/k15.rs::canon_size_class*`

4. **FST registry** at K=11/13/15 (engineering primitive)
   - LANDED §13.11.13 / §13.11.18 — 894×/2425× compression at K=13/K=15
   - Code: `crates/sat-explore/tests/fst_registry_prototype.rs`

5. **`Canon::ac_hash()`** collision-free dedup (engineering primitive)
   - LANDED §13.11.16 — zero collisions on R_1..R_13
   - Code: `crates/sat-explore/src/k5.rs::Canon::ac_hash`

6. **Proof-producing SAT replay and semantic transition audit**
   - LANDED §13.11.23.11 — reduced `target-hash-blocking-v1`
     DRAT/LRAT replay plus K<11 Canon-vs-kernel transition audit
   - Remaining work: record the semantic sidecar and hash-collision evidence
     with the proof bundle; compare PB/OPB and assumption-mode variants

Each entry: name, what was tested, structural obstacle (concrete, not
vague), references to measurement, and a "revisit-when" condition that
identifies what new information would warrant re-opening.

---

## A. Algebraic / set-theoretic enumeration frameworks

### A.1 Symmetric operads + Wedderburn-Etherington orbits

- **What was tested** (§13.11.14 Item 20→27): use Wedderburn-Etherington
  orbits to aggregate Catalan shapes up to reflection-at-each-internal-
  node, then restrict SAT enumeration to one orbit representative.
- **Measured**: K=15 add returned UNSAT in 20 s.
- **Structural obstacle**: EML's `Sub`/`Div` are **non-commutative**.
  Reflection-equivalence breaks positional rules like `SubXSubZeroY:
  Sub(x, Sub(0, y)) → Add(x, y)`. Specifically, shape 210's orbit
  representative shape 202 cannot produce `Add(Var0, Var1)` under
  any leaf assignment because the reflection that maps 210 → 202
  also reflects each internal Sub's children, breaking the
  positional pattern.
- **Revisit when**: a commutative-only sub-basis is the target.
  EML's kernel does AC-normalize `Add`/`Mul` but Sub-rooted positional
  rules force non-commutativity at search time. Until those rules
  are reformulated commutatively, orbit-restriction is unsound.
- **Reference**: §13.11.14 Lever-4-Part-A NEGATIVE block; module
  `crates/sat-explore/src/catalan_orbits.rs` retained for future use.

### A.1b Tree-automaton-with-constraints + D-finite census GF (G4 RETRACTED)

- **What was claimed** (§13.11.20 G4): combining Bogaert-Tison TA-with-
  brother-equality + Verma 2003 AC tree automata + "Frasca-Caccia 2024
  holonomic TA" would give a D-finite census GF for non-linear + AC
  TRSs, computable in O(K) per term.
- **A2 adversarial verification (2026-05-24)**: G4's claim is REFUTED:
  - "Frasca-Caccia 2024" — author name FABRICATED. Real paper
    arXiv:2407.08218 is by Ait El Manssour, Cheval, Shirmohammadi,
    Worrell, titled "Differential Tree Automata".
  - Actual paper proves D-ALGEBRAIC, not D-finite. D-algebraic
    satisfies a NONLINEAR polynomial ODE → no O(K) per-term
    recurrence guaranteed.
  - The Differential TA paper does NOT handle constraints OR AC.
  - NO published paper combines equational/AC TA with D-finite or
    D-algebraic census GF analysis.
- **Structural obstacle**: closing the D-finite-census-GF gap for
  non-linear+AC TRSs is a genuine open mathematical problem,
  likely PhD-thesis scale.
- **Revisit when**: the math literature publishes a result combining
  equational TA with D-finite census GFs. None currently known.
- **Lesson learned**: agent-reported citations MUST be independently
  WebFetch-verified before adding to literature_index.md. The
  "convergence across fields" pattern that excited me earlier was
  partially based on this hallucinated citation; the underlying
  convergence (operational frameworks beat algebraic ones) survives
  the retraction because Bogaert-Tison + Verma 2003 are real, but
  the algebraic-OGF resurrection does not.
- **Reference**: §13.11.20 A2 adversarial output; literature_index.md
  §3 "RETRACTION" block.

### A.2 Symmetric and colored operads (Spike B)

- **What was tested** (§13.11.19 Spike B): Khoroshkin-Piontkovski
  arXiv:1202.5170 / Kharitonov-Khoroshkin arXiv:2008.05295 for an
  algebraic OGF of |R_K| via finite operadic Gröbner basis.
- **Measured**:
  - Singular letterplace shadow GB on linear-binary subset (13 rules)
    terminates at 18 polynomials in <30 s.
  - Adding 26 non-linear instantiations: GB grows to 38 polynomials
    BUT fails to reduce `Sub(Add(Var0, Var1), Add(Var0, Var1))` to
    `Zero` — the witness family is unbounded.
  - Empirical Δ²α[17] = −0.539 (3 orders of magnitude larger than
    Δ²α[13] = +0.037).
- **Structural obstacle**:
  - 6 of 56 rules are non-linear (`SubSelf`, `SubXSubXY`,
    `SubSubXYSubXZ`, `SubSubXYX`, `MulInverseCancel`, `AddInverse`).
    Set-theoretic colored operads have **no diagonal map** for
    variable duplication.
  - AC-normalization for `Add`/`Mul` generates infinitely many
    shuffle-operadic relations. Witness
    `Ψ_n = Sub(Add(x_1,…,x_n), Add(x_1,…,x_n))` requires `n!`
    distinct critical pairs.
- **Adversarial verification of motivation (2026-05-24)**: even if
  Spike B's GB had been FINITE, Khoroshkin-Piontkovski 2015 actually
  only proves D-ALGEBRAIC (not D-finite) generating functions under
  finite GB + moderate-growth assumptions. D-algebraic does NOT
  imply O(K) per term — it's strictly weaker than D-finite. The
  original "O(K) closed-form" framing for this Spike was overstated.
  See literature_index.md "CORRECTED via direct WebFetch" block.
- **Revisit when**: a framework lifting non-linearity into the
  enumeration substrate is found AND that framework provides
  D-FINITE (not just D-algebraic) census GFs. G4's candidate
  (TA-with-constraints + holonomic census) was REFUTED by A2
  adversarial verification (see §A.1b above).
- **References**: §13.11.19 Spike B, `crates/eqsat-synth-spike/docs/
  operadic_ogf_spike.md` (574 lines), `tools/operadic_probe.sing`,
  `tools/k_ratio_robustness.mac`.

### A.3 Polynomial functors (Niu-Spivak 2024) — scalar α fit

- **What was tested** (§13.11.17 Item 42): predict |R_K| via the
  Niu-Spivak polynomial-functor framework with a single SCALAR
  α-survival-ratio between the raw Catalan-style count and measured
  |R_K|.
- **Measured**: α monotonic K=5-13 then drops to 0.78 at K=17.
  K=17 prediction off by 50%.
- **Structural obstacle**: the polynomial-functor framework was
  applied with the wrong granularity. The kernel rules cause
  STRUCTURED inclusion-exclusion (Khoroshkin-Piontkovski Lemma 3.1),
  not uniform thinning. The scalar α COLLAPSED a vector system
  `(T_c(x))_c` indexed by operator-colour.
- **Revisit when**: someone implements the VECTOR inclusion-exclusion
  with one polynomial equation per kernel-rule obstruction pattern.
  This was attempted as Spike B (Khoroshkin-Piontkovski) and hit
  the non-linear + AC obstacle (see A.2).
- **Reference**: §13.11.17 Item 42 + §13.11.19 Spike B.

### A.4 Bisimulation minimization on R_K

- **What was tested** (§13.11.16 Item 30): Hopcroft-Paige-Tarjan
  bisimulation on the canonical-form algebra to find a smaller
  quotient.
- **Measured**: 9103 classes at K=9 — exactly |R_9| (no
  additional collapse).
- **Structural obstacle**: bisim on the GIVEN algebra produces the
  syntactic-equality quotient by construction. To get a smaller
  quotient, you'd need a different equivalence (probabilistic bisim,
  weighted bisim, branching bisim). None apply to canonical-form
  synthesis structurally.
- **Revisit when**: a different equivalence relation is proposed
  with a structural argument for why it's sound (preserves
  semantics) AND coarser than syntactic equality.
- **Reference**: §13.11.16 Item 30.

### A.5 Minimal-FTA quotient (Zucker EGRAPHS 2024)

- **What was tested** (§13.11.17 Item 38): construct a minimal
  finite tree automaton recognizing |R_K|.
- **Measured**: K=9 |S|=9,103 = Item 30 bisim count exactly. K=11
  storage is 174× LARGER than FST baseline.
- **Structural obstacle**: minimal FTA = Myhill-Nerode quotient =
  bisim quotient = |R_K|. Same thing, different name. The
  Wang-Dillig FTA-intersection synthesis pattern IS the
  frontier-DP at `crates/gpu-search/src/launch_frontier.rs:1873-2155`
  (Spike C confirmation).
- **Revisit when**: an FTA-related operation OTHER than storage or
  reachability surfaces. The abstraction-refinement angle of
  Wang-Dillig POPL'18 is one such; see Open Leads in
  `literature_index.md`.
- **Reference**: §13.11.16 Item 30 + §13.11.17 Item 38 + §13.11.19
  Spike C + `crates/sat-explore/docs/fta_intersection_spike.md`.

### A.6 LSTAs (POPL 2025)

- **What was tested** (§13.11.16 Item 40): linear semi-tree automata.
- **Structural obstacle**: LSTAs assume PERFECT TREES (all internal
  nodes same arity). EML's signature has mixed-arity (unary `Exp`,
  `Ln`, `Recip`; binary `EML`, `Sub`, `Add`, `Mul`).
- **Revisit when**: a mixed-arity extension of LSTAs is published.
- **Replacement direction**: Macro Tree Transducers (Engelfriet-Vogler
  1985+), tracked separately as MTTs Stage A.
- **Reference**: §13.11.15-16, `crates/sat-explore/docs/
  lsta_force_map.md`.

### A.7 Modular Catalan numbers (Hein-Huang 2015)

- **What was tested** (§13.11.19 G3 dead-ends): quotient by
  k-associativity of a single binary operator.
- **Structural obstacle**: single operator, single relation family.
  Cannot encode EML's unary operators (`Exp`/`Log`/`Recip`) or
  non-linear rules (`SubSelf`).
- **Revisit when**: never (the framework is structurally too narrow).
- **Reference**: arXiv:1508.01688, §13.11.19 G3 dead-end list.

### A.8 Wilf classes / Rowland pattern-avoiding trees

- **What was tested** (§13.11.19 G3 dead-ends): apply Rowland's
  pattern-avoidance formalism.
- **Structural obstacle**: non-linear rules (`SubSelf`) require
  equality of arbitrary subtrees, which is non-regular as a
  tree-automaton property. Pattern-avoidance formalism cannot
  encode them.
- **Revisit when**: a new, non-retracted constrained-tree-automata
  framework reaches the K=15+ regime — at that point, a
  pattern-avoiding sub-class is a worth-comparing baseline.

### A.9 Species + plethystic substitution (Joyal)

- **What was tested** (§13.11.19 G3 dead-ends): combinatorial species
  with quotient species for free actions.
- **Structural obstacle**: `SubSelf` requires equality of subterm
  positions, not a free permutation-group action. Joyal species
  require equivalence from positional permutation only.
- **Revisit when**: an extension of species theory to non-free
  actions is published (none known to date).

---

## B. Compression / storage substrates

### B.1 Hashcons + FST (Item 17)

- **What was tested** (§13.11.14 Item 17): combined hashcons
  interning + FST byte storage.
- **Measured**: REGRESS — combined was strictly worse than FST alone
  in byte storage.
- **Structural obstacle**: hashcons uid bytes defeat FST's suffix
  sharing. The uid space is dense and high-entropy, breaking the
  DAWG-style compression that FST exploits.
- **Revisit when**: never for byte-storage; never if the right
  yardstick is OPERATIONS (G3 showed compressed substrates fail
  the operations yardstick too — see B.4 below).
- **Reference**: §13.11.14, `crates/sat-explore/tests/
  hashcons_fst_pipeline.rs`.

### B.2 PTHash (Item 18)

- **What was tested** (§13.11.14 Item 18): minimal perfect hash
  function over R_K canons.
- **Measured**: FST is 2200× smaller.
- **Structural obstacle**: MPHFs need a separate key store to
  recover canonical forms from hashes. The FST IS that key store,
  so PTHash is strictly additional overhead. PtrHash SEA 2025 at
  2.4 bits/key doesn't change this conclusion.
- **Revisit when**: an O(1)-recovery PMHF without external key store
  is published (none known; this is a fundamental information-
  theoretic limit).
- **Reference**: §13.11.14 Item 18.

### B.3 Top-DAG / STG byte storage (Items 19, 35)

- **What was tested** (§13.11.14 Item 19 d=2; §13.11.18 Item 35
  d=3,4,5): top-DAG / higher-d top-tree compression.
- **Measured**: K=13 d=2 5.3×; d≥3 reference accounting BREAKS
  (overcounts to ∞); honest greedy non-overlap shows compression
  DECREASING with d (2.12× → 1.71× at d=2..5). Bille-Lohrey
  theoretical bound (705× at K=13) is BELOW FST's 894×.
- **Structural obstacle**: top-DAG shares interior subtrees and
  contexts. R_K's entropy is concentrated in post-order suffix
  repetition along byte streams. FST's DAWG minimization captures
  this; top-DAG can't.
- **Revisit when**: never as byte storage. G3 closed the
  operations yardstick too (see B.4).
- **References**: §13.11.18 Item 35, `crates/sat-explore/tests/
  top_dag_higher_d.rs`.

### B.4 STG as rewriting substrate (G3 round-3)

- **What was tested** (§13.11.20 G3): Lohrey-Maneth-Reh STG with
  O(1) subtree equality after O(m) preprocessing. Hypothesis:
  total canonicalization O(|R_K|·K) → O(|R_K|·log K).
- **Measured**: subtree-equality is 12% of canonicalization wall-clock,
  FLAT in K. Hashcons-id (O(1) equality via interning) gives 1.75×
  at K=11 → 1.73× at K=13 — slightly DECREASING. Re-Pair on the
  hashcons DAG GROWS grammar by 1.17×.
- **Structural obstacle**: subtree-equality is not the bottleneck.
  `Canon::PartialEq` short-circuits on first differing constructor
  at ~1.02 visits/call. Cost decomposition: 50% allocation, 25% sort-key
  hashing, 12% equality, 13% rule probing. STG optimizes the wrong
  fraction.
- **Revisit when**: the cost profile changes substantially (e.g.,
  if a new canonicalization path makes subtree-equality dominate).
- **Reference**: §13.11.20 G3, `crates/sat-explore/tests/
  stg_canonicalization_bench.rs`.

### B.5 Babble library learning (Item 29)

- **What was tested** (§13.11.16 Item 29): anti-unification +
  library-learning to discover new abstractions on R_K.
- **Measured**: hashcons compression floor at K=11 is 13.12×, well
  below FST's 187.8×. Compression doesn't beat FST.
- **Structural obstacle for COMPRESSION**: hashcons + FST already
  exploit subtree sharing maximally.
- **NOT tested**: the babble RULE DISCOVERY angle. Anti-unification
  outputs new abstractions that could AUGMENT the kernel-faithful
  rule set, potentially shrinking |R_K| via newly-discovered
  equivalences.
- **Revisit when**: someone evaluates babble's rule-discovery output
  on R_11/13 to see if any non-trivial new rules are surfaced.
  Independent of compression.
- **Reference**: §13.11.16 Item 29 + arXiv:2212.04596.

---

## C. Backend / engine alternatives

### C.1 cvc5 SyGuS reconstruction (Item 22)

- **What was tested** (§13.11.19 G-r-3 Item 22 followup): cvc5
  `--sygus-rcons` for K=11 sub synthesis.
- **Measured**: 0.87 s vs 5.7 s CaDiCaL = 6.6× faster, BUT returned
  a (1,3)-split tree with a 31-bit polynomial-hash collision —
  same hash as reference, different canonical form.
- **Structural caveat**: any cvc5 result requires a structural
  post-verifier (re-canonicalize the synthesized tree, compare to
  target Canon). The SAT path has the same issue but masks it via
  the 31-bit hash being the only equality signal.
- **Revisit when**: a higher-bit hash (e.g. `Canon::ac_hash` u64,
  LANDED §13.11.16) is integrated into the cvc5 grammar. Then
  retest without the collision risk.
- **Reference**: §13.11.19 Item 22, `crates/cvc5-spike/tests/
  k11_sub_spike.rs`.

### C.2 Pumpkin (revisited)

- **What was tested** (§13.11.13): Pumpkin lazy clause generation +
  table propagation.
- **Measured**: K=11 0.898 s = 4.93× vs CaDiCaL::Default.
- **Status**: PROMOTE for K=11 (use Pumpkin in benchmark set).
  Not class-changing — same exponential growth in K.
- **NOT PURSUED FURTHER**: Pumpkin K=15 measurement (the §13.11.18
  pruning made this less pressing). Could still run for completeness.

### C.3 Dreal4

- **What was tested** (§13.11.13): dReal4 for K-minimal synthesis.
- **Structural obstacle**: dReal4 v4.21.06.2 ships only an amd64
  .deb; IBEX (mandatory build dep) not in nixpkgs aarch64-linux.
  `dreal4-sys` does NOT exist on crates.io.
- **Revisit when**: amd64 Linux host available, OR IBEX lands in
  nixpkgs aarch64-linux.
- **Reference**: §13.11.13, `crates/dreal4-spike/src/lib.rs` chain.

### C.4 Soufflé Datalog

- **What was tested** (§13.11.13 Item 4): Soufflé Day-1 microbench
  for the canonical-form functor.
- **Measured**: 7.194 µs/call p99 7.283 — exceeds round-10 §10.7
  kill condition (>5 µs) by 1.4×.
- **Structural obstacle**: the per-call functor cost is dominated
  by the Rust-side intern + canonicalization, which is already
  O(N) in DAG size. Soufflé adds FFI overhead without removing the
  intern cost.
- **Revisit when**: a C++ implementation of `canonical_eml` is
  written, dropping the per-call cost below 5 µs. Note that
  re-implementing the canonicalizer in C++ duplicates work
  unnecessarily.
- **Reference**: §13.11.13 Item 4.

### C.5 e-boost

- **What was tested** (§13.11.9 / round-8): e-boost for equivalence
  saturation.
- **Measured**: no difference vs `(extract)` on 5 audit graphs.
- **Revisit when**: never, unless the audit-graph distribution
  changes substantially.

### C.6 GPU SAT

- **What was tested** (§13.11.12 Stream C): GPU-accelerated CDCL.
- **Structural obstacle**: CDCL is irreducibly sequential per
  branch (each conflict depends on the previous). Clause-uniformity
  gives only 1.3-1.8× constant — doesn't reach 10× threshold for
  GPU porting effort.
- **Revisit when**: a structurally-parallel SAT algorithm (e.g.
  parallel CEGAR variants, ParaCDCL with frequent restarts) becomes
  available.
- **Reference**: §13.11.12 Stream C.

### C.7 OR-Tools CP

- **What was tested** (§13.11.12 Stream E): Google OR-Tools CP-SAT.
- **Status**: TRACK (not class-changing); same exponential growth.
- **Revisit when**: a comparison with Pumpkin at K=15 is warranted.

### C.8 ASP / clingo

- **What was tested** (§13.11 round-11 Stream C): Answer Set
  Programming via clingo.
- **Structural obstacle**: grounding cost equals CNF cost (30.4M
  facts at K≤15); 172k/2.16M structure is a hash circuit opaque
  to any solver paradigm. `clingo-rs` 0.7.0 targets clingo 5.6.2,
  4 years stale.
- **Revisit when**: never (the grounding cost is unavoidable for
  arithmetic-circuit-style problems).

### C.9 ILP / MIP / MaxSAT / QBF

- **What was tested** (§13.11 round-11 Stream D): 10-item audit of
  related backends.
- **Outcome**: 1 PROMOTE (SLS preprocessing flag), 3 TRACK (QBF
  post-verification, CEGAR adaptive hash refinement, GP warm-start),
  6 DROP (ILP/MIP, Prolog, MaxSAT, rejection sampling,
  differentiable AST, cvc5-Trans).
- **DROP rationale**: each of the 6 fails a different test
  (objective mismatch, no probabilistic model, etc.) — see round-11
  §11.7 for the per-item reasoning.

---

## D. Heuristic / approximation / neural approaches

### D.1 AlphaEvolve over basis-explore

- **What was tested** (§13.11.12 Stream E): apply Google's AlphaEvolve
  to discover new EML basis candidates.
- **Status**: PROMOTE (could discover shorter trees) but
  INCOMPLETE — finds *a* short tree, not provably K-minimal.
- **Decision NOT to pursue**: K-minimality verification still requires
  exhaustive enumeration up to K-1. AlphaEvolve doesn't change this
  cost.
- **Revisit when**: the K-minimal verification overhead becomes the
  dominant cost (currently it's the enumeration that dominates).

### D.2 Pure GP / PySR / OperonGP / DEAP

- **What was tested** (§13.11.12 Stream E + round-7 §7.4):
  symbolic-regression GP tools.
- **Structural obstacle**: stochastic, no completeness guarantee.
  Korns-Worm 2021 tries to make GP complete via SymPy
  canonical-form deduplication but only reaches expression sizes
  ~12-15 before search-space explosion. `simplify()` is unsound
  for transcendentals (the same Log(Exp(x)) = x trap as our brief).
- **Revisit when**: a complete symbolic-regression method publishes;
  none known.

### D.3 RL pair-prioritization / RL frontier pruning

- **What was tested** (§13.11.12 Stream E): RL-guided choices during
  search.
- **DROP rationale**: frontier-DP's pair-prioritization is already
  optimal under the bottom-up DP framing (each layer's R_k is fully
  determined). RL can't beat the DP.

### D.4 Differentiable canonicalization

- **What was tested** (§13.11.12 Stream E): differentiable canonical-
  form computation for gradient-based search.
- **Structural obstacle**: canonicalization is structural pattern
  matching on tree shape, not differentiable. SubXSubZeroY fires
  IF AND ONLY IF the pattern matches — no gradient.
- **Revisit when**: never (the canonicalization is intrinsically
  combinatorial).

### D.5 Quantum Grover

- **What was tested** (§13.11.11 Stream D): quantum unstructured
  search.
- **Status**: √N speedup, but quantum hardware doesn't exist at
  EML's scale (need ~10⁸ qubits coherent for K=17).
- **Revisit when**: fault-tolerant quantum hardware at scale.

### D.6 SmoothE differentiable extraction

- **What was tested** (§13.11.17 followup): ASPLOS 2025 SmoothE.
- **Status**: TRACK — 10× over ILP on GPU but incomplete.

---

## E. Architectural / engineering alternatives

### E.1 Streaming/external-memory (briefs §1-4)

- **What was tested**: streaming-frontier, smaller-fingerprints,
  radix-partitioning, witness-arena-streaming research briefs.
- **Status**: NOT class-changing per user correction — they're
  RAM/IO engineering trades, not algorithmic class improvements.
- **Decision NOT to pursue further for class-change**: streaming
  changes Θ(N) RAM to Θ(N/B) RAM + Θ(IO), but the underlying
  algorithm is still Θ(N).
- **Decision TO PURSUE for engineering**: the briefs remain the right
  path for K=19+ practical RAM headroom. See `docs/research/STATUS.md`
  §3 for pending experiments.
- **Reference**: user's correction post-§13.11.18; conversation
  pivot to algorithmic class-change.

### E.2 GPU pipeline for SAT

- See C.6 above.

### E.3 Soufflé as analytic backend

- See C.4 above. Microbench killed at 7 µs/call.

---

## F. Adversarial / open-ended approaches

### F.1 Reverse eqsat / MITM-by-narrowing for Sub-rooted (round-13)

- **What was tested**: outer-Sub-collapse rate measurement on raw
  tuples in M_K.
- **Measured**: 61-73% Sub-collapse at K=5/7/9/11.
- **Round-13 verdict**: MITM-by-narrowing PERMANENTLY DEAD.
- **§13.11.20 G1 REVERSAL**: round-13 measured the WRONG axis.
  Target-directed narrowing on `Sub(Var0, Var1)` has effective
  branching factor 1 (irreducibility predicate prunes 10 of 11
  rules). Class-change CONFIRMED at K=11; current post-fix release scale is
  ~12,533×.
- **Status**: REVISED to LANDED.

### F.2 Reverse eqsat — backward saturation in egglog

- **What was tested**: backward saturation in egglog for target
  reachability.
- **Measured**: K≤7 works, K=11 fails (round-9 §9.6.3).
- **Structural obstacle**: egglog scheduling explodes when running
  backward — too many candidate predecessors.
- **Revisit when**: a rule extension breaks per-operator narrowing's
  current coverage. State-compatible automaton completion has now been
  implemented as a TRACK prototype; it is faster on K-min `Sub`-like
  extraction but did not extend coverage over narrowing.

### F.3 Massive solver portfolio (Mallob, distributed CDCL)

- **What was tested** (§13.11.12 Stream E): Mallob distributed SAT.
- **Status**: PROMOTE but uses 1000+ cores; ROI unclear at single-host
  scale.
- **Revisit when**: cluster compute becomes available AND single-host
  is exhausted.

---

## G.0 D-finite recurrence guess at low order — replay-only DROP through N=10 terms

- **What was tested** (§13.11.21 O2 + §13.11.22 NL1):
  Yurkevich-style algorithmic guessing across (r, d) ∈ [1, 3] × [0, 3]
  for a P-recursive recurrence on `|R_K|`.
- **2026-05-25 audit caveat**: the replay input's low-K prefix
  `6,18,70,671,6400,...` is stale relative to the current F4-verified
  `sat-explore` exact-with-Undef sequence `4,13,85,722,7010,...`.
  The rejection below is valid for the historical NL3 replay input, not a
  watertight theorem about the current count context.
- **Measured at N=8** (O2 2026-05-24,
  `crates/eqsat-synth-spike/tools/dfinite_guess.py`,
  `docs/research/dfinite_guess_results.md`):
  - 6 honestly-testable (r, d) pairs all RULED OUT (full rank)
  - (1, 3) zero-slack: solution found but forward iteration produces
    non-integer rationals (denominators 10¹⁷ at K=17). Curve-fit
    artifact suspected.
  - 5 pairs underdetermined at N=8.
- **Measured at N=9** (NL1 2026-05-24, with O1's
  kernel-faithful |R_17| = 103,019,380):
  - 7 (r, d) pairs ruled out (negative space EXPANDED).
  - **(1, 3) now OVERDETERMINED (7 unk vs 8 eq, nullspace = {0})
    → O2's curve-fit suspicion CONFIRMED. Decisively REFUTED.**
  - (2, 2) and (3, 1) still 1-slack underdetermined.
- **Measured at N=10** (NL3 2026-05-24, with SFC1's K=19 = 1,065,066,195
  kernel-faithful):
  - **9 (r, d) pairs ruled out** at N=10 (up from 7 at N=9).
  - **(2, 2) becomes 0-slack honest** — unique null vector found
    but predicts K=21 = 9.81×10⁹ with **33-digit denominator**
    (~8.5×10³²). Catastrophic curve-fit signature; **REJECTED**.
  - **(3, 1) becomes 0-slack honest** — predicts K=21 = 1.16×10¹⁰
    with **28-digit denominator** (~2.37×10²⁷); **REJECTED**.
  - Same failure mode as N=8 (1,3): 10 clean integer divisions
    followed by catastrophic rational blow-up on the 11th.
- **Structural obstacle in the replay input**: three successive 0-slack curve-fit
  rejections + the consistent `c·μⁿ·n^{-3/2}` algebraic-OGF
  asymptotic + the operadic-OGF DROP all converge on
  **D-ALGEBRAIC-NOT-LOW-ORDER-D-FINITE**. The prior probability of
  a real low-order D-finite recurrence (r ≤ 3, d ≤ 2) is now
  effectively zero.
- **Verdict**: **DROP for the historical replay input at r ≤ 3, d ≤ 2**.
- **Revisit when**: regenerate the sequence from the current F4 count context,
  or land K=21+ and rerun the rigid tests with explicit provenance.
- **Reference**: §13.11.21 O2, §13.11.22 NL1 + NL1b, §13.11.23.8;
  reproducer at `crates/eqsat-synth-spike/tools/dfinite_guess.py`.

## G. Lower-bound / pruning primitives

### G.1 Smallest Grammar Problem (Charikar et al. 2005) — DROP

- **What was tested** (§13.11.20 A4): Re-Pair (Larsson-Moffat 2000) +
  LZ77 lower bound (Charikar et al. 2005 Theorem 4.2) on canonical-
  form serializations as a polynomial-time LOWER BOUND on K_min.
- **Measured** (`crates/sat-explore/src/smallest_grammar.rs` + `tests/
  smallest_grammar_lower_bound.rs`):
  - Bound mathematically sound: `lz77_lower ≤ K_min` on every target.
  - 0 TIGHT / 3 INTERMEDIATE / 5 LOOSE classifications. Mean ratio
    m\*/K_min = 0.34. Loose by 3-7×.
  - `Add(Var0,Var1)`: raw_size=3, K_min=15 → ratio 0.20.
  - `Ln(Ln(Var0))`: raw_size=3, K_min=13 → ratio 0.15.
  - `Mul(Var0,Var1)`: raw_size=3, K_min=21 (kernel-faithful) → ratio 0.14.
- **Structural obstacle**: K_min is determined by INTRODUCTION-RULE
  CHAIN LENGTH (e.g., `Add` is unreachable except through a 15-node
  `SubXSubZeroY`-mediated tree), NOT by syntactic compressibility of
  the canonical-form output. SGP captures only the latter.
- **Why no integration win**: every target IN `canon_size_class` is
  O(1) lookup; targets OUT of class all have raw_size ≤ 3 (because
  the rewrite system's introduction rules make canonical forms
  small), so SGP can never short-circuit narrowing at K_max > 3.
- **Revisit when**: a canonicalization regime is introduced where
  canonical forms are LARGE relative to their K_min (e.g.,
  un-canonicalized syntactic forms; bottom-up unfolding). Then SGP
  on the un-canonicalized form might give a tighter bound.
- **Reference**: §13.11.20 A4, `crates/sat-explore/src/
  smallest_grammar.rs` (~380 LoC) + `tests/smallest_grammar_lower_bound.rs`
  (~340 LoC).

---

## H. Citation hygiene meta-findings (NOT a research direction, but
documented for future agents)

### H.1 Systematic LLM-agent citation hallucination

- **What was tested** (§13.11.21 + V1 round-5 Haiku audit):
  systematic WebFetch verification of every paper citation in
  `literature_index.md`.
- **Measured** (Haiku audit of 44 entries):
  - 28 (63.6%) fully verified
  - 13 (29.5%) partial (papers exist but co-authors omitted)
  - 1 (2.3%) full hallucination (Meseguer-Thati → actually
    Escobar-Meseguer-Sasse)
  - 2 unverifiable (paywall / future publication)
- **Pattern**: arXiv IDs and DOIs correct; paper TITLES roughly
  correct; AUTHOR NAMES, VENUES, and YEARS frequently hallucinated.
  My round-4 spot-check (~5 entries) missed 12 of 16 defects;
  full audit was necessary.
- **Policy now landed** (`literature_index.md` top-of-file):
  - Every citation MUST be WebFetch-verified by main-thread before
    propagation
  - Agent-only citations get `[UNVERIFIED]` tag
  - Future audits MUST be COMPLETE, not sampled
  - D-finite vs D-algebraic distinction MUST be explicit
- **Why not pursue as research direction**: this is meta-quality
  hygiene, not a project research outcome. But it's load-bearing
  for downstream agents reading the literature_index.

## How to use this register

1. **Before proposing a new approach**, grep this doc for the
   approach's structural keyword (e.g. "compress", "operad", "bisim",
   "FTA", "narrowing"). Avoid repeating settled investigations.

2. **When extending an existing approach**, locate the entry above
   and check the "revisit-when" condition. If your new information
   doesn't satisfy it, the dismissal stands.

3. **When in doubt**, run an EMPIRICAL cost-profile measurement
   FIRST (G3-style) to confirm the optimization target is actually
   the bottleneck. The Items 8+31 work is the model — measure
   first, optimize the measured-dominant cost component.

4. **After running an experiment**, document the result here:
   structural obstacle (precise, not vague), measurement
   reproducer (path to test + cargo command), and revisit-when
   condition.

This register grows monotonically. Don't delete entries — supersede
them with NEW entries that point at the old one. Each version of the
rationale is a snapshot of what we knew at the time.
