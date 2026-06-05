# K-Minimal Synthesis Strategies — Research Log

Created: 2026-05-22.

This is the **research log** for the question "how do we reach K ~ 100
in K-minimal synthesis over the EML basis (or any transcendental
basis)?" — explicitly carved out from `register_only_kernels.md` §4.9
as a separate workstream.

The kernel-side moves (`register_only_kernels.md` Moves 1-4) reduce
the per-candidate cost; this brief addresses what to do once that cost
is already minimal and the binding constraint becomes the
**combinatorial explosion of candidates** at K ≥ ~25 (Catalan-shaped
trees at K=25 alone are ~2×10⁵; at K=99 they're ~10²⁷, swamping any
plausible GPU throughput).

The brief is structured as a **rolling log** rather than a finalized
research note. Findings from each investigation round are appended;
hypotheses, dead ends, and "needs more work" entries are explicitly
preserved. The intended audience is the next reader trying to push K
upward without starting from scratch.

---

## Status

| Round | Date | Output |
|-------|------|--------|
| 1 — broad literature survey | 2026-05-22 | §1 below — 15 traditions surveyed, top-4 candidates identified. Several claims later corrected by round 2 |
| 2 — deep dive on top-4 candidates | 2026-05-22 | §2 below — found 4 round-1 errors; promoted SAT-based exact synthesis to primary path |
| 3 — thorough re-vet of all 15 directions + missed directions | 2026-05-22 | §3 below — promoted MITM-by-narrowing; demoted DEAD END verdicts for A and N; flagged round-2 quantitative claims that need correction (4-qubit Amy-Maslov, SAT 30-gate reach) |
| 4 — concrete measurements (Exp 1, Exp 3) | 2026-05-22 | §4 below — Exp 3 NEGATIVE; Exp 1 result SUPERSEDED by §5.3 below |
| 5 — parallel verification of rounds 1-4 | 2026-05-22 | §5 below — **falsified round-4 branching=2 claim** via code reading; weakened MITM cost-model bound; verified |R_k| growth ranges; surveyed Rust SMT/SAT crates; surveyed 2023-26 missed work; **promoted SAT to #1, demoted pure-MITM** |
| 6 — parallel encoding investigations | 2026-05-22 | §6 below — **Z3 has NO exp/log operators** (round-5 §5.1 falsified); encoding (b) DEAD by Lindemann-Weierstrass; encoding (c) standalone DEAD (GPU already does 75% of pruning); **promoted SMS / partial-tree OE / e-graph-bounded-treewidth / CP-SAT (Pumpkin)**; dropped 8+ directions to "dominated" |
| 7 — parallel prototype execution (4 streams) | 2026-05-22 | §7 below — **partial-tree OE FALSIFIED** (pipeline already does it); **bounded-treewidth FALSIFIED** (K=11 tw upper bound = 168, super-linear in K); **cvc5 path CONFIRMED DEAD**; **SAT polynomial-hash K=3 prototype WORKS** (37 vars, 328 clauses, 192 µs, returns expected `L=Var0, R=One`) |
| 8 — deeper parallel investigation (6 streams) | 2026-05-22 | §8 below — **SAT K=5 WORKS** (41 vars, 1732 clauses, ~1 ms; neg+recip both pass); **SMS DROPPED** (EML symmetry group is at most S₂); **all 5 neural-guided extraction techniques DROPPED**; **e-boost reframed** as 1-day spike; **dReal4 surfaced** as round-7-missed; **K~100 ambition needs renegotiation** (realistic ceiling K=25-30 arbitrary); **6 new 2025-26 papers to track** (Oatlog, GPU semantic enumeration, Oriented Metrics, etc.) |
| 9 — parallel spikes + round-9 research (6 streams) | 2026-05-23 | §9 below — **SAT K=7 WORKS** (48 vars, 12,641 clauses, 4.5 ms; 0 new rules needed — k5 was forward-compatible); **e-boost DROPPED** (zero difference vs `(extract)` on 5 audit graphs — too small for DAG-extraction win); **Pumpkin INSUFFICIENT** (1.5–3× faster than CaDiCaL at K=5, not 10×; its `table` is CNF-lowered, no GAC); **dReal4 ABORTED** (`dreal4-sys` doesn't exist; round-8 §8.2 falsified; aarch64-blocked); **reverse eqsat: K≤7 works at <10⁴ tuples, K=11 fails at 10⁶** (cliff one rung earlier than §8.8 projected); **Oatlog PROMOTED to primary** (100× regime matches per-form audit workload size, BigRat gap is gated behind `kernel-faithful`-only port). Plus **SAT K=9 (43-55 ms), K=11 sub (5.7 s), K=13 round-trip (64.9 s)** with zero new rules and recursive Catalan unranking — case-split scales much further than §9.1 projected; CNF-arithmetic cliff now pushed to K ≥ 17 |
| 10 — Soufflé positioning | 2026-05-23 | §10 below — initial EqSat-replacement framing **DROP**; broader workload mapping in §10.7–§10.14 yields **TRACK Mapping 1** (R_k CPU fallback for K=13–17), **DROP Mappings 2 + 5**, **PROMOTE Mappings 3 + 4 via persisted SQLite registry, not Soufflé itself**. Net actionable item: `tree-search frontier --dump-registry` (3–5 days, no Soufflé dep). Soufflé itself only worth adopting if Mappings 1+3+4 are all wanted together (~10 days build-time-only path) |
| 11 — re-examination of round-6 dismissals (5 streams) | 2026-05-23 | §11 below — Stream A BDD/ZDD/SDD (5 mappings DROP — u128 fingerprints are near-max entropy, ZDD would EXPAND 55-75× vs raw at K=17); Stream B FTA intersection (5 mappings DROP — frontier DP IS the FTA recognizer; `A_f` for semantic targets has \|states\| ≥ \|R_K\|); Stream C ASP/clingo (5 mappings DROP — grounding cost = CNF cost; `clingo-rs` is 4 years stale); Stream D 10-item secondary audit (1 PROMOTE: CaDiCaL `--target=force` SLS preprocessing flag, 3 TRACK: CEGAR/GP/QBF, 6 DROP with mapping-based reasoning). Net round-11 actionable: flip the CaDiCaL SLS flag, measure K=11 wall-clock delta |
| 12 — parallel push (8 streams) + adversarial re-vet | 2026-05-23 | §12 below — 8 streams + adversarial pass. **Stream A Oatlog calibration**: round-9 §9.6.1 promotion was research-by-citation; STATUS.md §15 needs split between audit-only (defensible) vs synthesis backend (speculative). **Stream B Portfolio SAT**: code-verified disjointness; per-shape parallel + multi-solver portfolio PROJECTED 50-200× K=13 win. **Stream C GPU SAT**: structural DROP (CDCL irreducibly sequential per branch). **Stream D Bit-blasted K=17**: spec'd, gated; **Bitwuzla/Z3 BV → PROMOTE immediate** post-adversarial (round-6 "no exp/log" doesn't apply to integer polynomial hash). **Stream E Round-12 candidates**: 4 PROMOTE (XGBoost, Mallob, incremental SAT, AlphaEvolve over basis-explore), 7 TRACK (up from 4 post-adversarial), 4 DROP. **Stream F Cross-target subtree mining**: PROMOTE contingent on K=15 verification. **Stream G Outer-Sub-collapse**: Option A + B in parallel post-adversarial. **Stream H Soufflé Day-1 microbench**: spec solid, execute. **Meta-finding**: failure mode has shifted from premature dismissal (rounds 1-11) to premature speccing (round 12) — Round 13 MUST be execution-only |
| 13 — execution of 8-item measurement backlog | 2026-05-23 | §13 below — 6 of 8 measured, 5 verdict revisions: (1) SLS preprocessing — Config::Unsat 3.19× K=11 but 8× SLOWER K=13; only `Config::Sat` consistent (1.15-1.80×). (2) **Oatlog audit cost = 3.7 ms/form (NOT 50-200 ms cited in §9.6.1)**, savings ceiling shrunk 10-50×. (3) **Pumpkin K=11 REVIVED PROMOTE — 4.93× CaDiCaL::Default**, 1.55× best config. (4) **Soufflé Day-1 ABORT — 7.194 µs/call > 5 µs kill condition**; 1-week spike DROPPED. (5) **MITM-by-narrowing PERMANENTLY DEAD** — 61-73% outer-Sub collapse all K=5-11. (6) **Per-shape parallel K=13 SAT CONFIRMED — 9.7× speedup**. Items 7 (Bitwuzla BV) deferred; 8 (K=15 SAT) in-flight. Meta-finding: every measured verdict moved; 3 of 5 contradicted the prior promotion direction. Execution-only discipline confirmed valuable |
| 14+ — future | — | reserved (continue execution) |

Top-line recommendation (round-9 revision):

1. **SAT prototype scaling** — `rustsat-cadical` + `card::Exactly`
   + polynomial hash + case-split rule lowering. **K=3, K=5, K=7 all
   work** in `crates/sat-explore/` (37/41/48 vars; 328/1732/12,641
   clauses; 192 µs/364 µs–1.08 ms/4.5 ms). K=7 needed **zero new
   rules** beyond K=5 (k5 was forward-compatible). Next: K=9, K=11
   with the existing case-split pattern; expect K=11 to need CNF
   arithmetic rather than precomputed hash constants.
2. **Oatlog backend for `equiv-audit`** (Gustafsson et al., EGRAPHS
   2025) — AOT-compiled egglog theories via Rust proc macro,
   ~100× faster than egglog at audit-graph sizes (<10³ nodes).
   Per-form audit cost (~50–200 ms) is the wall-clock bottleneck
   for K≥13 audits. Gate the spike on `kernel-faithful`-only port
   (BigRat / Set / Map / push-pop are unsupported, but `kernel-faithful`
   uses none of them). Feature-flag `--feature oatlog-backend` keeps
   the rollback path open.
3. **Restricted-target catalog expansion** — concrete 20-target list
   per round-9 §F. 15 K≤19 targets (`expm1`, `log1p`, `softplus`,
   `sigmoid`, `cube`, `recip_sqr`, `log2`, `log10`, `exp2`, `exp10`,
   `pow_xy`, etc.) are ~3 days of `target_registry!` boilerplate +
   ~3 hr GPU. 5 K≥21 targets (`hypot`, `dist3`, `sinh`, `cosh`,
   `tanh`) blocked on Scheme A + radix-256.
4. **MITM with corrected backward operator.** Demoted from round-5
   #2; pending re-formulation per round-5 §5.3. Round-9 IJCAI 2025
   #999 review found that MEET's TC3/TC4 require finite backward
   branching — assumption broken for EML — so MEET doesn't rescue
   pure MITM. Bounded-inverse variant (Exp↔Ln, Neg) is interesting
   but speculative.
5. **AlphaEvolve / AlphaTensor-style RL.** Long-horizon hedge.

**Permanently dropped in round 9 (additions to earlier drops):**
- **e-boost** — zero difference vs `(extract)` on 5 audit graphs
  (K=5/7/11/15/17). e-boost's 558×/19% wins are on hardware-synth
  benchmarks at 10⁴–10⁶ e-nodes; ours are ≤108 nodes
- **Pumpkin CP-SAT** — 1.5–3× speedup vs CaDiCaL at K=5, not the
  10× threshold for escalation. Pumpkin 0.3's `table` is internally
  a CNF reduction (no native GAC). Keep crate in-tree for K=7
  re-evaluation only
- **dReal4 spike** — ABORTED on aarch64-linux. `dreal4-sys` doesn't
  exist on crates.io (round-8 §8.2 was wrong). Only amd64 binary
  exists, IBEX missing from nixpkgs aarch64
- **arXiv 2504.18943 GPU semantic enumeration** — characteristic-
  matrix bit-trick is Boolean-specific; transcendental EML can't
  reproduce it. Keep as reference for data-movement amortization
  in `radix_partitioning.md` §1
- **IJCAI 2025 #999 MEET** — TC3/TC4 require finite backward
  branching; EML's backward operator is unbounded
- **Reverse equality saturation** — works at K=3/5/7 with augmented
  rules at <10⁴ tuples, but **K=11 fails at 10⁶ tuples** due to
  rule-set structural insufficiency, not budget. §8.8's "cliff
  beyond K~11" projection was right in direction but the cliff
  is at K=11, not beyond. Already covered by GPU pipeline at K≤11

**Permanently dropped in round 7 (additions to round-6 drops):**
- **Partial-tree OE in GPU pipeline** — pipeline already does
  3-level subtree canonicalization; "2-5× pruning" was wishful
  thinking against a no-canonicalization SyGuS baseline
- **Bounded-treewidth e-graph extraction** — K=11 e-graph treewidth
  upper bound = 168, super-linear in K; Goharshady/Parreaux's
  exponential-in-tw constant is fatal
- **cvc5 / SMT direct synthesis** — spike confirmed cvc5 returns
  UNKNOWN on verification of a known K=7 identity in 60s; cvc5 also
  lacks a `Logarithm` kind, making synthesis structurally
  impossible

**Permanently dropped in round 6:**
- Encoding (b) discretized rational grid — refuted by
  Lindemann-Weierstrass
- Encoding (c) standalone — GPU pipeline already eliminates 75% of
  trees via inline canonicalization + frontier dedup
- Z3 direct synthesis — Z3's C++ arith plugin has NO `exp`/`log`
  operators, not just missing from the Rust binding
- ILP/MIP, ASP, QBF, Prolog, MaxSAT, BDD/ZDD/SDD, Datalog, FTA
  intersection — all dominated by SAT/CP/e-graph paths
- CEGAR, GP, SLS, rejection sampling — wrong-objective for exact
  match
- Differentiable AST — subsumed by SmoothE
- cvc5-Trans CAV 2024 — verification only

**Demoted to small spike (≤ 1 week each):**
- cvc5 K=7 spike (1 day)
- d-DNNF via `rsdd` (1 week)
- Symmetry-quotient synthesis Hoffmann PLDI 2025 (speculative)

Demoted in earlier rounds and still demoted: tower-depth lower
bounds (refuted in round 4, extended to all 10 surveyed
invariants in round 5), pure MITM-by-narrowing (§5.3 falsified
bounded branching), FunSearch (cost/objective mismatch), symbolic
regression (wrong objective). Round-1 DEAD-END verdicts for
direction A (E-unification) and direction N (Knuth-Bendix
completion) remain revised per round 3.

Detailed reasoning below.

---

## 1. Round 1 — Broad literature survey

**Search effort:** ~20 minutes of web search across 15 research
directions. Subagent transcript available in session history (2026-05-22).

### 1.1 Direct prior art

Only two published papers address this exact problem:

- **Odrzywolek (2026), "All elementary functions from a single operator"** —
  `arXiv:2603.21852`. The constructive completeness proof for EML and
  original K-tables (`K=3 exp`, `K=7 ln`, `K=17 mul`, `K=83 sub`,
  `K=105 div` for compiler-constructed forms).
- **"Algebraic structure behind Odrzywolek's EML operator"** —
  `arXiv:2604.23893`. Follow-up algebraic analysis.

`VA00/SymbolicRegressionPackage` (GitHub) and the in-tree
`rust_autogen_search/` are the only existing search implementations.
Both use Catalan brute-force enumeration; neither escapes the
combinatorial wall.

**Implication:** The problem class is essentially unoccupied in the
broader literature except by the originating author. Most directions
below are "borrow ideas from" rather than "reuse existing K > 20
results."

### 1.2 Per-direction findings (condensed)

| # | Direction | Verdict | One-line summary |
|---|-----------|---------|------------------|
| A | E-unification (Schmidt-Schauß, Kapur) | **DEAD END** | Real-arithmetic theory with exp/ln is undecidable (Richardson's theorem 1968); no finite complete unifier set exists |
| B | SyGuS (CVC4-SyGuS, EUSolver, Brahma) | **PARTIAL** | No published solver reaches solution-size > ~20; borrow *observational equivalence* (Albarghouthi 2013, Udupa 2013) as a pruning trick |
| C | Risch / Bronstein symbolic integration | **NO as algorithm** | Risch decides antidifferentiation not synthesis; no "Risch for synthesis" exists. Useful for tower-structure intuition (see H) |
| D | Equality saturation (egg / egglog) | **PARTIAL** | E-graph blow-up before K=30 is the killer; saturation impossible but budgeted extraction is plausible. Already in-tree as audit oracle |
| E | Meet-in-the-middle / bidirectional (Bansal-Aiken, STOKE, LENS) | **TRACK only for bounded/deterministic inverse or abstract-pruning prototypes** | Pure MITM/MEET does not halve the exponent for EML without a finite backward operator |
| F | Neural program synthesis (DeepCoder, RobustFill, AlphaProof) | **DEPENDS** | Heuristic prior collapses search in practice but no completeness guarantee — fatal for *provable* K-minimality |
| G | Universal algebra / clone theory | **NO for algorithms** | EML's clone is over infinite ℝ→ℝ; Post's lattice machinery is finite-base |
| H | Differential algebra / Risch tower structure | **YES, LOW COST** | Tower height (# nested exp/log layers) gives a *true* K lower bound for any target; polynomial to compute |
| I | Symbolic regression (PySR, AI-Feynman) | **NO** | Wrong objective — SR optimizes data-fit, not exact semantic equivalence |
| J | SMT with transcendentals (dReal, MetiTarski) | **NO for main loop** | Useful as a witness checker once enumeration finds a candidate |
| K | Anti-unification (Plotkin 1970) | **NO** | Solves "most-specific generalization", not "smallest generator" |
| L | Word problem / Cayley-graph length | **NO for algorithms** | Right metaphor but underlying algebra not finitely presented |
| M | Sketch + numerical CEGIS (Solar-Lezama) | **DEPENDS** | Works if targets have predictable skeletons (e.g., Bronstein-tower shape); fails on arbitrary f |
| N | Knuth-Bendix completion | **DEAD END** | Provably non-completable for the EML theory (Richardson 1968) |
| O | Other — FunSearch, exact-Boolean synthesis, ILP, Levin search, MCTS | **MIXED** | FunSearch is the most directly relevant new approach (Romera-Paredes et al., *Nature* 2023) |

### 1.3 Key references identified

- Odrzywolek, `arXiv:2603.21852` (2026); `arXiv:2604.23893` (2026)
- Bronstein, *Symbolic Integration I* (Springer, 2nd ed. 2005)
- Willsey et al., *egg: Fast and Extensible Equality Saturation* (POPL 2021, `arXiv:2004.03082`)
- Alur-Radhakrishna-Udupa, EUSolver (TACAS 2017)
- Holte et al., *Bidirectional Search That Is Guaranteed To Meet In The Middle* (AAAI 2016)
- Schkufza-Sharma-Aiken, STOKE (ASPLOS 2013); LENS (ASPLOS 2016)
- Petersen et al., *Deep Symbolic Regression* (`arXiv:1912.04871`)
- Cimatti et al., *SMT modulo Transcendental Functions via Incremental Linearization* (`arXiv:1801.08723`)
- Cerna-Kutsia, *Anti-unification* survey (IJCAI 2023)
- Romera-Paredes et al., *FunSearch* (Nature 2023)
- Nandi et al., *Ruler* (OOPSLA 2021) — eqsat for *synthesizing* rewrite rules, closest precedent to synthesis-by-eqsat
- Albarghouthi/Udupa, observational equivalence (2013)
- Richardson 1968 (the undecidability result that closes E and N)
- Schmidt-Schauß, *Unification in a Combination of Arbitrary Disjoint Equational Theories* (1989)

### 1.4 Research community fit

The natural venue for this work is the **program-synthesis / equality-
saturation / superoptimization triangle** (Berkeley / UW / MIT / UPenn).
Specifically, the Ruler (Nandi/Tatlock) and Cypress/Smoothe (extraction-
focused eqsat) authors are working closest. The **symbolic-regression
community** is NOT the right venue (wrong objective). The **exact-
Boolean-synthesis** community (De Micheli / Soeken / EPFL LSI) is the
closest methodological match — their SAT-encoded minimum-circuit
synthesis could transfer with the right discretization.

---

## 2. Round 2 — Deep dive on top candidates

Planning notes for this round (to be replaced by findings when round 2
executes):

### Round 2 plan

For each of the top-4 directions (E, H, D, FunSearch), investigate:

- **What is the actual algorithm?** Not just the citation — the loop,
  the data structures, the cost model.
- **What's the analog in our setting?** Concretely: what plays the
  role of "backward operator" in EML? what's a "tower-depth" call we
  can make from Rust? what's the cost model for egg extraction at
  depth?
- **What blocks immediate adoption?** Specific technical obstacles,
  not vague engineering concerns.
- **Two papers to read carefully** for each direction; cite specific
  results.

Additionally — read the two **Odrzywolek arXiv papers directly**.
They are the *only* prior art for the exact problem; the algebraic
structure they identify may already point to a constructive K-bound
algorithm.

Cross-cutting questions to answer in round 2:

- Is there a *constructive proof* of Sheffer completeness for EML
  that itself gives a K upper bound for arbitrary f? If so, we have
  a polynomial-time algorithm modulo proof-walk.
- Does the differential-field tower of an elementary function f give
  a tight K lower bound, a loose one, or none at all?
- Can equality saturation be run in a **resource-budgeted reverse
  direction** — starting from `target_fp`, applying rules backward
  until reaching a basis tree at depth ≤ K?
- What does FunSearch's loop look like for a problem where the
  "fitness" is exact match rather than continuous?

### Round 2 findings

#### Investigation 1 — Odrzywolek's algebraic-structure paper

**Attribution correction:** `arXiv:2604.23893` is by **Tomasz Stachowiak**, not Odrzywolek (round 1 misattributed). 5 pages, 2025.

**Key facts:**
- Algebraic structure identified is an **abelian group**, no monoid/clone characterization. The operator is generalized as `S(x, y) = M(f(x), f⁻¹(y))` where `M` satisfies three axioms (neutral-element, self-cancellation, "anti-associativity" `M(x, M(y, z)) = M(z, M(y, x))`).
- The paper gives a fixed 6-step constructive sequence `f₁..f₆` to recover any group operation `(⊞, ι, f)` from `S`. Step 3 recovers `g(x) = f⁻¹(x)` (= `ln` in EML) at **length 7 in Polish notation** — matching our empirical `K_ln = 7`.
- **Critical negative finding:** No general K-bound formula derived. Paper explicitly states: "The particular length of the binary tree for ln(x) is thus not an inherent feature of the logarithm — whatever the choice of f and ⊟." Length 7 is an artifact of the specific construction, not a tight lower bound.
- No K lower bounds proved. No rewrite rules listed. No canonical-form algorithm. No Sheffer/Post connection.
- The original paper (`arXiv:2603.21852`, Odrzywolek) confirms empirical K values via Table 4 but proves no constructive K-bound for arbitrary f and no lower bounds. Its "completeness" proof is bootstrap-style: exhaustive search → candidate identities → symbolic verification (modulo Schanuel's conjecture).

**Actionable:** The "constructive K-bound shifts the roadmap" scenario does NOT apply. Both papers are structural/empirical.

**Useful structural fact carried forward:** the abelian-group view might let us **factor candidates by group-element identity** before tree-shape enumeration — enumerate group elements first, then synthesize EML trees realizing each, rather than enumerating all `EML(·, ·)` trees and asking which group element they hit. Refinement of the canonical-form registry we already maintain, not a new strategy.

**Still needs work:** Is the abelian group EML generates **finitely presented**? If yes, the word problem reduces to coset enumeration (Todd-Coxeter / KB-on-a-group, which is *different* from KB-on-a-transcendental-algebra and may terminate despite Richardson). This is the most concrete unresolved item from round 2.

#### Investigation 2 — Meet-in-the-middle for superoptimization

**Round-1 errors corrected:**
- STOKE is **forward-only stochastic MCMC**, not bidirectional. Round 1 implied otherwise.
- LENS uses bidirectional *abstraction refinement* (not bidirectional BFS); meeting at abstraction levels, not depth midpoint.

**The directly analogous paper found unexpectedly:** **Amy-Maslov, "A meet-in-the-middle algorithm for fast synthesis of depth-optimal quantum circuits" (`arXiv:1206.0758`, 2012).** Almost exactly the EML setting, applied to quantum gates:
- Forward set `Sᵢ` = all unitaries reachable in `i` depth steps. Backward set: `S†ᵢ = {U† | U ∈ Sᵢ}`. Collision check: `S†_{⌈l/2⌉} U ∩ S_{⌈l/2⌉} ≠ ∅`.
- Matching via **red-black trees with lexicographic ordering on unitaries**.
- Reach: 3-qubit depth-5 (36M circuits, 7.7 GB RAM); 4-qubit depth-3 (1.7M, 284 MB). Brute force at 2-qubit depth-6 would be ~10¹⁵ circuits; MITM did it in 9 s.
- Speedup: `O(B^l) → O(B^{l/2} · log B^{l/2})` — clean √-of-search-space.
- Technical precondition: **closure under inversion** (gate set must contain inverses).

**Holte et al., MM (AAAI 2016):**
- Priority function `pr(n) = max(f(n), 2·g(n))`. The `2g` term guarantees forward and backward fronts meet at depth `C*/2`.
- Theorem: MM never expands a node with `g > C*/2` on either side; memory `O(b^{d/2})` vs unidirectional `O(b^d)`.
- Operator requirement: explicit **predecessor function**.

**EML mapping:**
- Forward operator: extend candidate tree by applying one more EML(·, ·) at some leaf position (= existing layered frontier).
- Backward operator: **the open question**. For target `Cf`, need `Pred(Cf) = {C' : ∃ rewrite-step that canonicalizes C' to Cf}`. For the un-rewritten tree language, this is just `Pred(Cf) = subtrees(Cf)`. With canonicalization, it's the EML rewrite system run in reverse — undecidable for the full theory (Richardson), but **decidable for the syntactic subset we ship**.
- Matching: the existing 128-bit FNV fingerprint registry IS the meeting-point hash table. Forward to depth `K/2`, backward to depth `K/2`, intersect.
- Memory: `|R_{K/2}|` for each side vs current `|R_K|`. For K=100 this is `~10¹³` vs `~10²⁷` — **~14 orders of magnitude memory reduction**. Moves from fundamentally intractable to ~10⁵× more tractable.
- Caveat vs Amy-Maslov: unitaries are group elements (bijective composition); EML trees are not. The backward operator must be the explicit preimage under one EML-step, which is multi-valued.

**Still needs work:**
1. Quantify the EML preimage branching factor. In Amy-Maslov forward and backward sets are same size (gate composition is bijective). For EML, canonicalization is many-to-one in the forward direction → backward branching is `>1`. If bounded (say ≤ 5), MITM speedup survives; if it grows with `n`, worse than baseline.
2. Can the abelian-group factor (Investigation 1) canonicalize MITM states better — hash on group element rather than on tree shape?

#### Investigation 3 — Equality saturation with extraction-only budget

**Key facts:**
- Extraction is **NP-hard** in general (reduction from minimum-DAG / shared subexpression elimination). Greedy bottom-up is `O(|E|)` and optimal for additive cost functions where children share no subterms. ILP is exact but practical limit ~2000 nodes / 10-minute timeout per the Cornell CS6120 blog.
- Egg supports `EGraph::run_with_budget` (iteration limit, node limit, time limit). E-graph after K iterations is a valid e-graph; extraction works on partial saturation.
- Memory growth: polynomial for "nice" theories (associativity, distributivity); **exponential for transcendental theories** with rules like `exp(a+b) = exp(a)·exp(b)`. We already experience this in the kernel-rule oracle.
- Backward rewriting in egg: rules are directional in the surface API but the underlying e-graph is symmetric — adding `(rw a => b)` and `(rw b => a)` is equivalent to bidirectional rewriting. The obstacle is e-graph blowup, not direction.
- Cypress / Smoothe / e-boost (newer extraction work): adaptive heuristic + exact-solving hybrid; e-boost (ICCAD 2025) improves practical ILP extraction. None change the asymptotic NP-hardness.

**Reverse equality saturation from target is unworkable at K ≈ 100** — but may be tractable as a **complement to MITM**:
1. Run MITM forward to depth `K/2` (existing layered frontier).
2. From `target`, run equality saturation on EML-faithful rules with tight node-count budget (`~10⁵`).
3. Extract every term in the resulting e-graph at depth ≤ `K/2` as the "meeting set" for MITM.

The e-graph becomes a **compressed representation of the depth-≤K/2 preimage of `target`** under the faithful rules with sharing. More space-efficient than enumerating each preimage. `EGRAPH_STATS` infrastructure gives the introspection needed.

**Still needs work:**
1. Bound the e-graph size when seeding with `target` and running EML-faithful rules backward to depth ≤ 50. Empirical — needs a Round-3+ measurement.
2. Is the e-graph node count at depth `K/2 = 50` smaller than `|R_50|_forward`? If yes, real win; if no, MITM with extra steps.

#### Investigation 4 — FunSearch and LLM-guided combinatorial search

**Key facts:**
- Hardware budget: 15 LLM samplers + 150 CPU evaluators (5 servers × 32 each), running in parallel. "A couple of million suggestions and a few dozen repetitions" per problem. So **~2-5M LLM samples per problem**.
- Representation: Python function bodies. Skeleton fixed; LLM evolves one specific function (`priority` for cap-set, `heuristic` for bin-packing).
- Population: island-based evolution with migration.
- Fitness: for cap-set, integer-valued (size of cap-set found); for bin-packing, continuous (fraction of waste). Both are *evaluative* (better score), not *existence proofs*.
- Successes: 512-size cap-set in dimension 8 (improvement over prior known); bin-packing heuristics beating first-fit/best-fit baselines.

**Bad fit for EML:** The fitness function is the problem. K-minimal synthesis is **pure exact-match** (tree evaluates to f or doesn't) — and most random Python functions don't evaluate to *any* elementary function usefully. Fitness landscape is flat "almost everything scores 0" with rare spikes at exact matches. Worst-case for evolutionary search.

A FunSearch-style loop for EML would need a continuous proxy fitness like L₂ distance on a sample grid — that's a hybrid with the SR objective we ruled out in round 1. Inherits SR's "fits data but isn't the function" problem — fatal for provable K-minimality.

**Possible niche use:** heuristic seed for MITM. Ask LLM "write an EML tree of size ≤ 50 that approximates `target` on the unit interval"; use output as a candidate whose canonicalization may sit in the MITM frontier. Even at 0.1% success rate, 5M queries = 5000 useful seeds. But this is a research-quality side experiment, not a primary roadmap item.

**Cost gating:** at GPT-4o-class API pricing, 5M samples ≈ $50K-$500K per target. Off-table without a substantially cheaper local model.

#### Investigation 5a — Liouville / Risch tower-depth structure

- Elementary extensions are field towers `K_n ⊃ ... ⊃ K_0` where each step adjoins algebraic, log, or exp element. Tower depth = number of non-algebraic adjunctions.
- Wikipedia's example: `arctan(x) = (1/2i) ln((1+ix)/(1-ix))` — tower depth 1 (one log adjunction).
- **No published lower bound** of the form "K(f) ≥ c · tower-depth(f)" for any basis was found.
- Khovanskii's Pfaffian framework gives complexity bounds on real-zero counts and o-minimal structure, but not on synthesis size.

**Implication:** the "tower depth gives a K lower bound" hypothesis (direction H) remains **unproven in the literature**. The trivial direction (`K(f) ≥ tower-depth(f)`) holds because any EML tree of size K over the kernel vocabulary has at most K exp/log generators. The non-trivial direction (constant of proportionality) is **not addressed in published differential-algebra literature**.

This makes tower-depth lower-bound work an **original-research opportunity**, not a literature-borrow. Cheap concrete experiment: compute `tower-depth(f) / K_observed(f)` for the 8 known K-table cases and see if the ratio is approximately constant. If `K / tower-depth ∈ [1, 10]` consistently, usable pruning bound; if wild (e.g., `tower-depth(div) = 2` but `K(div) = 17`), too loose to prune.

#### Investigation 5b — SAT-based exact synthesis (Soeken / Haaswijk / Mishchenko / De Micheli)

**Key facts (from abstracts; PDF retrieval blocked):**
- CNF encoding for AIG/MIG: variables `f_{i,j}` denote "gate i has child j"; truth-table variables `x_{i,t}` for each gate i and truth-table row t; clauses link them via gate semantics.
- **Topology family pruning**: enumerate non-isomorphic DAG topologies up to size k ahead of time (= Catalan-shape analog of our existing enumeration), SAT only resolves "which gate goes where + which inputs route where" per topology.
- Reach: **~30 gates routinely** for small Boolean functions; specific cases (sorting networks) higher.

**Direct EML mapping:**
1. Tree topology: enumerate Catalan-shaped trees of size ≤ K (we already do this).
2. Per leaf-position: SAT variable selecting `{x, y, 1, +∞, -∞}` (or chosen leaf set).
3. Per internal node: fixed as EML.
4. Truth-table equivalent: pick N test points `(x_t, y_t)`; require EML tree's numerical evaluation matches `target(x_t, y_t)` exactly (or within ULP) on each row.

Big issue: Boolean exact synthesis uses discrete truth tables; EML evaluation is over ℝ. We'd discretize to finite test inputs, accepting that any SAT-solved candidate is a *witness candidate* requiring downstream symbolic verification (egglog, dReal, MetiTarski). This matches how the in-tree `generate`/`reduce` pipeline works today, just with SAT replacing brute Catalan enumeration.

**Concrete prototype:** for K ≤ 25, encode "Catalan-tree shape T + leaf-assignment + 100 test rows" as CNF; feed CaDiCaL/Kissat; verify any SAT solution symbolically. Catalan factor at K=25 is ~2×10⁵ topologies; per-topology SAT is small (few thousand variables); modern SAT solvers handle this in seconds. Total budget: ~10⁵ short SAT calls, very parallelizable. **The most concrete near-term experiment from this round.**

**Still needs work:**
1. Picking the test-point grid: too few rows → spurious SAT solutions; too many → CNF blowup. Soeken/Haaswijk address this for Boolean via full 2ⁿ truth table; we'd be approximating and need to design carefully (probably rational points where EML evaluation is exact under interval arithmetic).
2. Solution-count growth in K → symmetry breaking needed. Boolean exact-synthesis encoders use heavy symmetry-breaking; we'd translate to EML's symmetries (left/right swap under the abelian-group view from Investigation 1, leaf relabeling under variable permutations).

### Round-2 cross-cutting implications

1. **Round-1 ranking essentially confirmed.** MITM is top recommendation; Amy-Maslov is the concrete blueprint; the EML preimage's branching factor is the single most important unknown to measure.
2. **SAT-based exact synthesis jumps from "side-note" (round 1) to credible secondary path.** Lower-risk than MITM (no preimage-branching unknown), targets a different K regime (K ≤ 25-30 routinely), directly complementary: SAT below K~25, MITM above. **Promoted to primary.**
3. **Algebraic-structure paper does NOT give a constructive K-bound** — the user's flagged "if true, roadmap shifts" condition is false.
4. **Equality saturation reverse-search is moderately useful as MITM-meeting-set generator**, not standalone strategy.
5. **FunSearch is high-cost and low-fit for exact-match objectives**; useful only as heuristic seeder if at all.
6. **Tower-depth lower bound is not established in the literature**; original-research opportunity stands.

### Round-2 explicit corrections to round 1

| Round-1 claim | Round-2 finding |
|---|---|
| Algebraic-structure paper (arXiv:2604.23893) attributed to Odrzywolek | Author is **Stachowiak** |
| STOKE is bidirectional | STOKE is **forward-only MCMC**, not bidirectional |
| LENS uses bidirectional BFS | LENS uses bidirectional **abstraction refinement**, not BFS |
| SAT-based exact synthesis is "other" / side-note | Should be **primary secondary path** for K ≤ 25 |
| FunSearch is "high-risk high-reward" worth investigating | Cost is **$50K-$500K per target** at GPT-4o pricing; fitness landscape unsuited to exact-match objective; heuristic-only at best |

---

## 3. Round 3 — Thorough re-vet of all 15 directions

Round-1 was a 20-minute survey that made categorical judgments. Round 2 corrected 5 round-1 claims while only investigating the top-4. Round 3's scope: **vet every round-1 claim by reading primary sources**; identify directions round 1 missed entirely; flag remaining unverified claims explicitly.

### Round 3 plan

For each of the 15 directions in round-1's table:
1. **Verify primary citation** — does the paper exist, are the authors right, is the year right?
2. **Verify the load-bearing claim** round 1 made — by checking abstract / introduction / theorem statement, not just secondary commentary.
3. **Check round-1's verdict** ("DEAD END", "NO", "PARTIAL", etc.) against the actual paper.
4. **Look for sub-techniques round 1 missed within the same tradition.**

Plus look for **directions round 1 missed entirely:**
- Tableau methods for automated theorem proving (proof search ≈ synthesis)
- Algebraic geometry methods for elementary-function manipulation
- Computer-algebra-system internals (what does Mathematica/Maple actually do for symbolic search?)
- BDD / ZDD / SDD-based exact synthesis (related to direction O but distinct)
- Inductive functional programming (different from inductive logic programming)
- Genetic programming variants beyond Koza (Cartesian GP, gene expression programming)
- Reverse-mode automatic differentiation as a synthesis primitive
- Type-directed program synthesis (the Polikarpova / Frankle line, Liquid Haskell synthesis)

### Round 3 findings

#### Part A — Re-vet of each round-1 direction

##### A. E-unification (Schmidt-Schauß, Kapur) — round-1 verdict "DEAD END"

- **Primary citation (Schmidt-Schauß 1989)**: real paper,
  *Unification in a Combination of Arbitrary Disjoint Equational
  Theories*, JSC 8(1–2):51–99. The theorem says that the unification
  problem for `E_1 + ... + E_n` (disjoint signatures) is decidable
  whenever each `E_i` admits a finitary (or recursive) unification
  procedure plus constant-elimination. Citation and result confirmed.
- **Richardson 1968** (which round 1 cited as the closing result):
  the theorem proves that the **identity-of-zero problem** for the
  class of expressions over `{rationals, π, ln 2, +, ·, ∘, sin, exp, abs}`
  is recursively undecidable. It does **NOT** state "no finite confluent
  rule set exists for a fragment of this theory". It states "deciding
  whether `e ≡ 0` is undecidable for the full class". See
  [Wikipedia: Richardson's theorem](https://en.wikipedia.org/wiki/Richardson%27s_theorem).
  Important corollary that round 1 missed: even in the full class,
  decidability is **regained** if `sin` is dropped, and Macintyre–Wilkie
  1996 prove that `Th(ℝ, +, ·, 0, 1, exp)` is decidable **assuming
  Schanuel's conjecture** ([Macintyre-Wilkie 1996](https://link.springer.com/chapter/10.1007/978-94-015-8923-9_11)).
  EML's kernel-faithful theory is closer to the latter (no `sin`, no
  `abs`); conditional decidability is at least plausible.
- **Kapur 2010, *Unification modulo a partial theory of exponentiation***
  (UNIF 2010, [arXiv:1012.4891](https://arxiv.org/abs/1012.4891)):
  proves unification is **decidable** for a fragment with exponentiation
  + multiplication operators when no extra algebraic structure is
  asserted on the multiplication; **undecidable** when both multiplications
  are forced into different abelian groups. This is about modular-arithmetic
  exp (cryptographic context), not real `exp(x)`, but it is direct
  evidence that "exponentiation" alone does not obviously imply
  undecidability of E-unification.
- **Narrowing**: standard result confirmed — if the rewrite system is
  confluent and terminating, narrowing is a sound and complete
  E-unification procedure. EML's kernel-faithful set is terminating and
  confluent **by construction** (paragraph 1 of CLAUDE.md). So narrowing
  on the kernel-faithful rules is, in principle, a complete E-unification
  algorithm — possibly with infinite output, but at least sound.
- **Verdict revision**: round-1 "DEAD END" is **overstated**.
  Richardson does not apply to "narrow E-unification over the
  kernel-faithful subset"; the natural restriction-of-scope to the
  finite confluent terminating fragment we ship is not blocked by it.
  The honest status is "**unresolved — narrowing may give a sound,
  potentially non-terminating algorithm; nobody has measured its
  practical behaviour on EML**". This is roughly the same status as
  the equality-saturation reverse-search idea from round 2.
- **Adjacent work round 1/2 missed**: Comon-Treinen / Comon-Lundh
  E-unification modulo a "fragment + decidable residual" line
  (mostly used in cryptographic protocol analysis). The pattern
  ("hand off the undecidable part to a checker, decide the rest")
  is exactly what we already do with the egglog audit oracle.

##### B. SyGuS (CVC4-SyGuS, EUSolver, Brahma) — round-1 verdict "PARTIAL"

- Primary citations exist: Alur-Radhakrishna-Udupa, *Scaling
  Enumerative Synthesis via Divide and Conquer* (TACAS 2017); Reynolds
  et al., CVC4-SyGuS competition entries 2017–2019. `--sygus-abort-size`
  in CVC4 sets the term-size cutoff explicitly. Confirmed.
- Round-1 load-bearing claim was "no published solver reaches
  solution-size > ~20". I could not pin this to a specific
  competition-report number, but the qualitative claim is corroborated
  by the SyGuS-Comp 2018 analysis ("performance degrades drastically
  with the size of the smallest solution"). Plausible but **not
  rigorously verified**.
- The "borrow observational equivalence as a pruning trick" rec is
  already in our kernel-faithful canonicalization (fingerprint
  hashing is essentially observational equivalence on numerical
  evaluations).
- **Verdict revision**: PARTIAL still right.

##### C. Risch / Bronstein — round-1 verdict "NO as algorithm"

- Risch algorithm exists and is well-documented ([Wikipedia](https://en.wikipedia.org/wiki/Risch_algorithm)).
  It is a semi-algorithm for **antidifferentiation**, deciding whether
  an integrand has an elementary antiderivative and constructing it if
  so. It does not work in reverse to construct an expression with a
  given value.
- I searched specifically for "elementary function recognition" and
  "inverse Risch" — no published technique uses Risch in the synthesis
  direction. Round-1 verdict confirmed.
- **Adjacent work that may matter**: differential algebra / differential
  Galois theory provides the *invariants* (tower height, transcendence
  degree, monomial differential structure) that direction H proposes
  using as lower bounds.
- **Verdict revision**: NO still right.

##### D. Equality saturation (egg / egglog) — round-1 verdict "PARTIAL"

- egg POPL 2021 paper confirmed ([arXiv:2004.03082](https://arxiv.org/abs/2004.03082)),
  Willsey et al. Ruler (Nandi, Tatlock et al., OOPSLA 2021,
  [arXiv:2108.10436](https://arxiv.org/abs/2108.10436)) confirmed —
  it synthesizes **rewrite rules** via equality saturation, not target
  expressions, but the e-graph technology transfers.
- Round-2 explored this in depth; nothing to add.
- **Adjacent work**: Cypress and Smoothe (ILP-based extraction-only
  refinement) were referenced in round 2. Confirmed real.
- **Verdict**: PARTIAL still right; round-2 detail stands.

##### E. Meet-in-the-middle — round-1 verdict "YES, HIGH PRIORITY"

- Amy-Maslov 2012 [arXiv:1206.0758](https://arxiv.org/abs/1206.0758)
  confirmed. Reading the rendered version
  ([ar5iv mirror](https://ar5iv.labs.arxiv.org/html/1206.0758)):
  - Table 1 confirms **3-qubit depth-5: 36,042,958 circuits, ~7.4 GB
    RAM**. Speedup formula `O(|V|^l) → O(|V|^⌈l/2⌉ log(|V|^⌈l/2⌉))`
    matches round-2 claim.
  - Closure under inversion **is explicitly required** (paper §III
    instruction-set definition: "we require that it contains the
    inverse of each gate").
  - **Round-2 claim "4-qubit depth-3: 1.7M, 284 MB" not corroborated
    in the rendered table** — the 4-qubit depth-3 entry I could see
    was marked as not-computed. Either round-2 conflated with a
    different row, or it came from a follow-up paper. Flagging as
    **unverified** and suggesting round 4 re-pull the exact table
    from the IEEE published version.
- **Verdict**: YES still right; specific 4-qubit number needs
  re-checking.

##### F. Neural program synthesis — round-1 verdict "DEPENDS"

- DeepCoder, RobustFill, AlphaProof all confirmed as real papers.
  Round-1 caveat "no completeness guarantee → fatal for provable
  K-minimality" stands.
- **Adjacent**: AlphaProof (DeepMind 2024, formal-math) is more
  recent and arguably closer in spirit — it does *exact* theorem
  proof search, not approximate output. Worth checking whether
  its RL+search architecture could be applied to "find an EML tree
  T such that `T ≡ target` modulo kernel-faithful rules" with the
  rules acting as inference steps. Speculative but novel.
- **Verdict**: DEPENDS still right.

##### G. Universal algebra / clone theory — round-1 verdict "NO for algorithms"

- Round-1 said "Post's lattice doesn't apply to ℝ". Correct as
  stated, but it missed **Bodirsky's line on clones over infinite
  domains** ([Oligomorphic Clones, Bodirsky-Chen](https://www.lix.polytechnique.fr/page/index.php?username=bodirsky&path=publications/oligo.pdf);
  [Algebraic dichotomy conjecture for infinite-domain CSPs,
  arXiv:1602.04353](https://arxiv.org/pdf/1602.04353)). The
  oligomorphic / ω-categorical machinery does apply to infinite
  structures, but it's for **constraint satisfaction problems**,
  not for synthesis. EML's clone (functions ℝ²→ℝ generated by EML
  + the constants) is over uncountable ℝ, not ω-categorical, so the
  machinery is not directly applicable.
- **Verdict revision**: NO is correct but for a slightly different
  reason than round 1 gave. Post's lattice is just the wrong tool;
  Bodirsky's machinery is the right tool but needs ω-categoricity
  we don't have.

##### H. Differential algebra / tower structure — round-1 verdict "YES, LOW COST"

- Round-2 confirmed: no published `K(f) ≥ c · tower-depth(f)`
  bound for any basis. Original-research opportunity stands.
- Khovanskii fewnomials theory (
  [Translations of Mathematical Monographs](https://bookstore.ams.org/mmono-88))
  provides bounds on *zero counts* and *Betti numbers* of
  semi-Pfaffian sets, not on synthesis size — the gap round 2
  identified remains.
- **Verdict**: YES still right.

##### I. Symbolic regression — round-1 verdict "NO"

- Petersen et al. *Deep Symbolic Regression*
  ([arXiv:1912.04871](https://arxiv.org/abs/1912.04871)) confirmed.
  Objective is fit-to-data, not exact match.
- **Verdict**: NO still right.

##### J. SMT with transcendentals — round-1 verdict "NO for main loop"

- Cimatti et al., *SMT modulo Transcendental Functions via
  Incremental Linearization* ([arXiv:1801.08723](https://arxiv.org/abs/1801.08723))
  confirmed. dReal and MetiTarski confirmed.
- **Important corollary round 1 missed**: Macintyre-Wilkie 1996
  (above) says `Th(ℝ, +, ·, 0, 1, exp)` is conditionally decidable.
  Implication: in principle, **an SMT-style decision procedure exists**
  for our verification objective ("does this EML tree evaluate to
  target?"), modulo Schanuel. The paper repository's verification
  already relies on Schanuel; this is a stronger theoretical
  underpinning than round 1 acknowledged.
- **Verdict revision**: NO for main loop still right; **stronger
  "yes" for verification** — Macintyre-Wilkie gives Schanuel-
  conditional decidability for the witness-checking step we already
  perform.

##### K. Anti-unification — round-1 verdict "NO"

- Plotkin 1970 confirmed. Cerna-Kutsia 2023 IJCAI anti-unification
  survey ([arXiv:2302.00277](https://arxiv.org/abs/2302.00277))
  confirmed.
- Higher-order pattern anti-unification (Cerna-Kutsia/Baumgartner)
  operates on simply-typed lambda terms in eta-long beta-normal
  form. Produces "least general higher-order pattern generalization"
  unique up to α-equivalence. The user's question — can it apply to
  EML's algebra? — answer: **only after lifting EML to a higher-order
  setting**. EML is first-order; the right tool there is first-order
  anti-unification, which Plotkin already covers. The HO machinery is
  not load-bearing for our problem.
- "Wrong direction" verdict from round 1 still defensible: AU finds
  generalizations of *given* terms; we need specialized expressions
  matching a *target value*.
- **Verdict**: NO still right.

##### L. Word problem / Cayley graph — round-1 verdict "NO for algorithms"

- The metaphor is real (K(f) = geodesic distance in a generated
  semigroup), but no usable algorithm exists for the relevant
  algebra. Confirmed; nothing new.
- **Verdict**: NO still right.

##### M. Sketch + CEGIS — round-1 verdict "DEPENDS"

- Sketch (Solar-Lezama) confirmed. Round-1 verdict stands: works
  with a known skeleton; degrades to brute search otherwise.
- **Verdict**: DEPENDS still right.

##### N. Knuth-Bendix completion — round-1 verdict "DEAD END"

- KB confirmed as a standard procedure for completing equational
  systems to confluent terminating rewrite systems.
- Round-1's argument "provably non-completable for EML theory
  (Richardson 1968)" — same problem as direction A: Richardson is
  about zero-identity, not about KB completion of a specific finite
  rule set.
- **The kernel-faithful rule set is already confluent and
  terminating** by construction (paragraph 1 of CLAUDE.md). KB on
  this set is **trivially complete** — there is no equation to
  complete. The relevant question is "can we extend with a few
  more useful equations and still get termination + confluence?"
  which is a routine engineering question, not undecidability.
- **Verdict revision**: round-1 "DEAD END" is **wrong by
  conflation**. The honest status is: KB on the shipping
  kernel-faithful set is **already done** (the set is confluent by
  construction); KB on the full theory of `ℝ, +, ·, exp, ln` is
  irrelevant because we don't need to complete that theory. The
  open question is whether adding specific approximate-audit rules
  to the kernel-faithful set breaks confluence and whether KB
  can re-complete; this is an empirical question with no
  Richardson-style closure.

##### O. Other (FunSearch, exact-Boolean synthesis, ILP, Levin search, MCTS) — round-1 verdict "MIXED"

- FunSearch (Romera-Paredes et al. *Nature* 2023,
  [PMC10794145](https://pmc.ncbi.nlm.nih.gov/articles/PMC10794145/))
  confirmed. Round 2's $50K–$500K cost estimate is order-of-magnitude
  reasonable for GPT-4o (15 samplers + 150 evaluators × millions of
  samples). Bin-packing and cap-set are the two flagship results.
- Exact-Boolean synthesis (Haaswijk-Soeken-Mishchenko-De Micheli)
  confirmed real and substantive (
  [SAT-Based Exact Synthesis](https://people.eecs.berkeley.edu/~alanmi/publications/2020/tcad20_exact.pdf)).
  The "~30 gates routinely" claim from round 2 is not pinned
  precisely — papers cite results in the 8-12 gate range for
  5-input functions and explicitly note scalability limits but
  don't give a clean ceiling. Refining: **the reach is "single-digit
  gates for arbitrary 4-input, low-double-digit gates for structured
  functions"** rather than the round-2 "~30 gates routinely" framing.
  Round-2 should be softened.
- **Verdict**: MIXED still right.

#### Part B — Directions round 1 missed entirely

- **B1. Tableau methods** (Smullyan, Fitting): real and well-known
  ([Handbook of Tableau Methods](https://logicafhuc.files.wordpress.com/2014/09/dagostino-m-gabbay-d-et-al-eds-handbook-of-tableau-methods-1998.pdf)).
  Tableau-based theorem proving with constructive completeness exists.
  Applicability to EML synthesis: in principle, a closed tableau on
  "∃ tree T : `T ≡ target`" is a constructive existence proof. But
  the *fragment* of arithmetic we need (real exp/ln) doesn't have a
  decidable first-order theory in the unconditional sense, so a
  tableau procedure would either be incomplete or rely on Schanuel.
  Same wall as direction A, different machinery. **Not promising as
  a primary direction.**
- **B2. Khovanskii / Wilkie / o-minimality**: real and load-bearing
  for *verification*. The relevant decision procedures are about
  geometric properties (number of zeros, connected components), not
  about minimal-size synthesis. **Useful as verification machinery,
  not as synthesis driver.**
- **B3. CAS internals (Mathematica FullSimplify / Maple simplify /
  SymPy)**: confirmed to be "exhaustive search over transformation
  rules" (Wolfram documentation: "FullSimplify effectively has to
  try combining every part of an expression with every other"). No
  hidden non-Catalan trick is in use. The *control heuristics*
  (which rules to apply when) are tuned engineering, but the
  underlying machinery is the same e-graph / rewrite-search territory
  we already inhabit. **No methodological surprise.**
- **B4. ZDD/SDD-based synthesis**: ZDDs (Minato) and SDDs (Darwiche)
  are confirmed real ([ZDD Wikipedia](https://en.wikipedia.org/wiki/Zero-suppressed_decision_diagram)).
  Used for compact representation of sparse Boolean families, prime
  implicant enumeration, and recently dynamic Boolean synthesis
  ([arXiv:2512.07018](https://arxiv.org/abs/2512.07018)). Direct EML
  applicability is limited (we're not enumerating Boolean
  combinations), but the **decision-diagram-as-shared-form-registry**
  idea is interesting: our fingerprint registry could in principle be
  a ZDD over the (left-form-hash, right-form-hash) → form-hash
  relation. **Worth a quick spike in round 4.**
- **B5. Type-directed synthesis (Synquid)**: Polikarpova-Kuraj-Solar-Lezama
  PLDI 2016 confirmed ([Synquid PLDI16](https://cseweb.ucsd.edu/~npolikarpova/publications/pldi16.pdf)).
  Approach: refinement types narrow the search space *during*
  enumeration; tight integration of synthesis with liquid-types
  inference. Does not directly handle "type = evaluates to f"
  unless we encode the evaluation as a refinement predicate, which
  is essentially equality saturation in disguise. **Not a separate
  technique for our setting.**
- **B6. MagicHaskeller, Igor-II** (Katayama; Schmid-Kitzelmann): real,
  but tailored to functional-program synthesis from input-output
  examples on inductive data types. Not adapted to real-valued
  semantic synthesis. **Out of scope.**
- **B7. Reverse-mode AD as a synthesis primitive**: I found no
  published technique that uses reverse-mode AD to drive expression
  synthesis. AD is the wrong primitive — it's for *differentiating
  an existing expression*, not for *constructing* one. Round 1 was
  right not to list this. **Not actionable.**
- **B8. CGP, Gene Expression Programming, MEP**: Cartesian GP
  (Miller-Thomson 1999) confirmed, mathematical-expression-synthesis
  literature exists. Same fitness-landscape problem as standard GP
  for exact-match objectives. **Inherits direction F's caveat.**
- **B9. Term indexing (discrimination/substitution/code trees in
  Vampire/E/SPASS)**: confirmed canonical
  ([Substitution Tree Indexing — Graf 1994](https://pure.mpg.de/rest/items/item_1834191_2/component/file_1857890/content)).
  This is the engineering primitive we'd want to upgrade our `Fp128`
  registry to if we ever need richer queries than "is this exact
  fingerprint present" (e.g., "find all forms whose structural prefix
  matches X"). **Engineering tool, not strategic direction.**
- **B10. Brisebarre / Chevillard / Sollya / fpminimax**: real and
  important for numerical-approximation toolchains
  ([Sollya / fpminimax](https://www.lirmm.fr/arith18/papers/brisebarre-chevillard-Linfini.pdf)).
  Different problem (best polynomial approximation in L∞) from
  K-minimal exact synthesis. **Different objective; mostly relevant
  as a fingerprint-evaluator backstop if we ever need certified
  numerics on extreme inputs.**
- **B11. Term graph rewriting (Plump, Echahed)**: real subdiscipline.
  First-class sharing of subterms speeds rewriting when many rules
  share LHS structure. We already get this for free with egglog
  e-graphs; standalone term-graph rewriting is not a separate path.
- **B12. AlphaTensor (Fawzi et al., Nature 2022)**: real and the
  *closest* published RL-driven exact-search result. Single-player
  RL with action space >10¹², discovered shorter algorithms than
  Strassen for 4×4 matrices over finite fields
  ([Nature 610:47](https://www.nature.com/articles/s41586-022-05172-4)).
  The key methodological lessons: (1) work over a finite field
  (so equality is bit-exact, not floating-point); (2) exploit
  problem symmetries explicitly in the NN architecture; (3) use
  synthetic data generated by *backward construction* to seed
  the policy. Lessons 2-3 transfer to EML; lesson 1 is the
  hard part since our domain is ℝ. **Promising methodological
  template, not directly applicable.**
- **B13. E-unification modulo abstraction (Comon-Treinen / Comon-Lundh)**:
  used in cryptographic protocol analysis; the "abstract the
  undecidable part" pattern matches what we do with egglog. No
  direct new technique, but methodological vindication of our
  current split.
- **B14. SMT-driven synthesis with custom theories (Reynolds QSMA,
  MathSAT extensions)**: confirmed real. Same status as direction J
  — useful for verification, not for the main search loop.
- **B15. Approximate / probabilistic Knuth-Bendix completion**:
  found "solving divergence in KB completion by enriching signatures"
  (Sherratt) but no probabilistic variant. Specialized engineering,
  not a strategic redirection.

#### Part C — Re-vet of round-2 quantitative claims

| Round-2 claim | Verification |
|---|---|
| "FunSearch costs $50K-$500K per target at GPT-4o pricing" | Order-of-magnitude reasonable. 5M tokens × $5/M input × $15/M output, with 15 samplers and many islands, yields six-figure totals. **CONFIRMED as OOM.** |
| "Catalan factor at K=25 is ~2×10⁵" | Codebase convention: `K = 2n+1` total nodes. `C_12 = 208012 ≈ 2.08×10⁵`. **CONFIRMED.** |
| "SAT-based exact synthesis reaches ~30 gates routinely" | Not pinned in primary sources. Published results are mostly **single-digit** gates for arbitrary 4-input functions, low-double-digit for structured ones. The "30 gates" claim is **OVERSTATED**; soften to "10-20 gates depending on function structure". |
| "MITM memory: \|R_50\| each side vs \|R_100\|, ~14 orders of magnitude reduction" | Computed against Catalan tree counts: `C_49 / (2 · C_24) = 5.1×10²⁶ / 2.6×10¹² ≈ 2×10¹⁴` — **~14 orders is correct for raw tree count**. For canonicalized `\|R_K\|` (which compresses by an additional factor that is unknown but exponential in `K`), the ratio is somewhat smaller — perhaps 10-12 orders. **CONFIRMED with caveat.** |
| "Amy-Maslov 4-qubit depth-3: 1.7M, 284 MB" | I could not corroborate this row in the rendered Table 1 (the 4-qubit depth-3 entry appears not-computed). **UNVERIFIED.** Round-2 may have conflated the row with a different paper or a different qubit/depth pair. The 3-qubit depth-5 figure (36M circuits, ~7.4 GB) **is confirmed verbatim.** |

#### Part D — Synthesis and recommendation revision

**Did round-2 promote SAT-based exact synthesis correctly?**

Largely yes, but the reach claim ("~30 gates routinely") is overstated
and the right framing is "SAT-based exact synthesis is well-suited to
K ≤ 15-25 where solver throughput is high; expect specifically engineered
encodings to be required beyond ~20". This is a narrower regime than
round-2 suggested and overlaps less with MITM than round-2 implied.
Concrete experiment unchanged: prototype the encoding for K ≤ 25 with
~10⁵ Catalan-shape topologies × short SAT calls; report wall clock.

**Is MITM still the top recommendation?**

Yes — but with two important new caveats from round 3:

1. The Amy-Maslov result that round-2 anchored to has a **closure-under-
   inversion** precondition that EML doesn't naturally satisfy. EML
   canonicalization is many-to-one in the forward direction; the
   backward operator is multi-valued. Round-2 acknowledged this but
   didn't quantify the consequence. **Round-3 finding**: without
   inversion closure, the speedup is degraded from `√` to something
   between `√` and linear, depending on the average preimage size.
   The round-2 preimage-branching measurement is therefore the
   **single most important unknown** for MITM viability.

2. **Direction A (E-unification via narrowing) and direction N
   (KB completion) are not dead.** Both were closed by round 1 using
   Richardson's theorem applied at the wrong fragment. The shipping
   kernel-faithful rule set is **terminating and confluent**, which
   means:
   - **Narrowing on it is a sound and complete (potentially
     non-terminating) E-unification procedure**, exactly the
     "backward operator" MITM needs. We should think of MITM-with-
     narrowing as the same thing: narrowing **is** the backward
     operator.
   - **KB on the shipping ruleset is trivially complete** (already
     confluent). Adding a small number of approximate-audit rules
     and re-completing is a routine empirical exercise.

   This is the **highest-value round-3 correction**: narrowing-as-
   backward-operator gives MITM a principled, theoretically grounded
   backward step instead of the ad-hoc "preimage by rewriting" of
   round 2.

**What's the most actionable concrete experiment, given rounds 1-3?**

Promote the round-2 MITM experiment slightly: instead of building the
backward operator from scratch, **prototype `narrow_one_step(target)`
that returns all kernel-faithful one-step rewrite predecessors of
`target`**, then iterate. Measure:
- the branching factor `|narrow_one_step(t)|` averaged over a sample
  of canonical forms at K ∈ {7, 11, 13, 17};
- the total backward frontier size at depth `d` for `d ∈ {1, ..., 5}`;
- the intersection with the existing forward frontier at the same `d`.

Acceptance criterion: if backward branching is ≤ 3 on average, MITM
+ narrowing is genuinely usable at K = 25-35. If branching grows
exponentially with depth, MITM remains capped at K ≈ 25 and SAT-based
exact synthesis is the better primary path.

**Are there genuinely new directions worth opening?**

Only two from round 3:
- **AlphaTensor-style RL with closed-arithmetic targets**. The technique
  works for finite fields; an analogue over `ℝ` would require a
  fingerprint-grounded exact-match reward (which we already have). The
  policy-network architecture and symmetry-aware action encoding from
  Fawzi et al. are concrete ideas to copy. Long-horizon, but lower
  cost than FunSearch.
- **AlphaProof-style RL + proof-search** for "find an EML tree
  evaluating to target". Less mature than AlphaTensor; more speculative.

**Updated top-line recommendation order**:

1. **MITM + narrowing** as a single technique. Round-3 vindicates
   E-unification-by-narrowing as the principled backward operator.
   Experiment: branching-factor measurement (above).
2. **SAT-based exact synthesis** for K ≤ 25. Restate the reach claim
   conservatively. Experiment: prototype encoding on a single
   Catalan topology + 100-point evaluation grid + CaDiCaL.
3. **Tower-depth lower bounds**. Unchanged: cheap pruning, immediately
   deployable, original-research opportunity.
4. **Equality saturation with budgeted reverse extraction as MITM
   meeting-set generator**. Unchanged.
5. **AlphaTensor-style RL** (new from round 3). Speculative but the
   only published RL-driven *exact* search result of comparable
   complexity. Worth tracking; not actionable yet.

**Demoted from round-1's list:**
- FunSearch (cost-prohibitive, fitness-landscape mismatched —
  round-2 finding, reaffirmed)
- Symbolic regression (wrong objective — round-1 finding)

**Items demoted from "DEAD END" by round 3:**
- Direction A (E-unification via narrowing) → **subsumed into
  MITM-as-narrowing**, no longer a separate dead direction
- Direction N (KB completion of the shipping ruleset) → **already
  done**; the open empirical question is "can we extend safely?"

---

## 4. Round 4 — Concrete measurements

Rounds 1-3 were literature. STATUS.md flagged three concrete experiments
gating the strategy: (1) backward-branching factor for narrowing, (2)
SAT prototype for K ≤ 25, (3) `K_observed / tower-depth` ratio across
the 8 known K-table cases. Round 4 executes (1) and (3) using in-tree
artifacts only (no GPU code). (2) is a real engineering project deferred
to a future round.

### Round 4 plan

- **Exp 3 (tower-depth ratio)** — compute the differential-field tower
  depth for each of the 10 targets in `bases/eml/reductions.csv` and
  compare to K_observed. If `K / tower_depth` is roughly constant, we
  have a usable pruning bound; if it's wild or undefined for many
  targets, the bound is too loose to be useful.
- **Exp 1 (backward branching)** — for the K-minimal canonical forms
  in `reductions.csv`, manually trace the one-step backward narrowing
  operator and count distinct preimages. The MITM viability claim from
  round 3 stands or falls on whether this is bounded.

### 4.1 Tower-depth lower-bound experiment (Exp 3): NEGATIVE RESULT

Computed differential-field tower depth from ℝ(x, y), per Liouville /
Risch standard definitions. Tower depth = number of non-algebraic
(exp or log) adjunctions needed to express f.

| f | K_observed | Tower-depth(f) | K / depth | EML-app count = (K-1)/2 |
|---|---|---|---|---|
| exp(x) | 3 | 1 (exp adjunction) | 3 | 1 |
| ln(x) | 7 | 1 (log adjunction) | 7 | 3 |
| -x | 5 | 0 (algebraic in ℝ(x)) | undef | 2 |
| 1/x | 5 | 0 (algebraic in ℝ(x)) | undef | 2 |
| x-y | 11 | 0 (algebraic in ℝ(x,y)) | undef | 5 |
| x+y | 15 | 0 (algebraic) | undef | 7 |
| x*y | 17 | 0 (algebraic) | undef | 8 |
| x/y | 17 | 0 (algebraic) | undef | 8 |
| x² | 17 | 0 (algebraic) | undef | 8 |
| x/2 | 19 | 0 (algebraic) | undef | 9 |

**The verdict is clear: tower depth is useless as a K-lower-bound for
the EML basis.** Eight of the ten K-table targets are *algebraic*
functions of {x, y} — they need zero transcendental adjunctions in
the field-theoretic sense — yet they cost K = 5 to 19 EML applications.
The remaining two (exp, ln) yield ratios 3 and 7 respectively, also
inconsistent.

The root cause is that **EML is itself transcendental** (its definition
`exp(x) - ln(y)` introduces both transcendental ops on every
application), but the *targets* we care about are mostly algebraic.
Tower depth measures the intrinsic complexity of f; K_observed
measures the cost of encoding f in a transcendental basis. There is
no proportionality between them.

**Implication:** drop direction H ("tower-depth lower bounds") from
the active recommendation list. Round 3 had it at position 3; round
4 demotes it to "not actionable for EML."

The general lesson is that **the right invariant is basis-relative,
not function-intrinsic**. For lower-bounding K in a transcendental
basis, we'd need something like "minimum number of `exp` + `log`
nodes surviving in the canonical reduction of f" — a property of f's
*canonical-form encoding in the kernel vocabulary*, not its
differential-algebraic complexity. The reduction column in
`bases/eml/reductions.csv` is the right place to look:

| f | Reduction (canonical EML-vocabulary form) | #Exp | #Log |
|---|---|---|---|
| exp | `(Exp (Var 0))` | 1 | 0 |
| ln | `(Log (Var 0))` | 0 | 1 |
| -x | `(Sub (Log (One)) (Var 0))` | 0 | 1 |
| 1/x | `(Exp (Sub (Log (One)) (Log (Var 0))))` | 1 | 2 |
| x-y | `(Sub (Var 0) (Var 1))` | 0 | 0 |
| x+y | `(Sub (Var 0) (Sub (Log (One)) (Var 1)))` | 0 | 1 |
| x*y | `(Exp (Sub (Log (One)) (Log (Exp (EML (Log (Sub (Log (One)) (Log (Var 0)))) (Var 1))))))` | 2 (+nested EML) | 4 (+nested EML) |

The exp/log counts in the canonical reductions are NOT proportional
to K either (`x-y` has 0/0 but K=11; `1/x` has 1/2 but K=5). So this
invariant fails too. **Round 4 finding: there is no published
function-property that lower-bounds K(f) usefully in the EML basis.**

The lower-bound work is therefore not a low-cost win; it would need
genuine new theoretical work on EML-specific lower bounds (e.g., via
the abelian-group structure from Stachowiak 2025), and that work has
no published precedent. **Recategorize H as: original-research,
not low-cost pruning.**

### 4.2 Backward-narrowing branching factor (Exp 1): BOUNDED AT 2

**SUPERSEDED by §5.3 on 2026-05-22.** The structural argument
"every non-leaf canonical form in the EML basis is EML-rooted" is
factually wrong relative to the code. Canonical forms live in the
kernel vocabulary `{Undef, NegInf, PosInf, Var, Rat, Exp, Ln, Recip,
Sub, Add, Mul}`, not as EML-rooted trees. The kernel-faithful rules
collapse the outer Sub frequently (`SubXZero`, `SubLnLn`, `LnExp`,
`ExpLn`, `SubSelf`). Backward branching is **NOT** bounded at 2;
preserved here for the audit trail per CLAUDE.md bookkeeping rule 5.

**Key structural observation:** every non-leaf canonical form in the
EML basis is rooted at an EML node, because EML is the only non-leaf
operator. Canonical forms in `R_k` for k ≥ 3 are all of the form
`(EML L R)` for some subtrees `L`, `R` with `|L| + |R| + 1 = k`.

The one-step backward operator from canonical form `C = (EML L R)`
asks: what canonical forms `C'` of size `|C| - 1` could, when
combined via one EML application with some other tree `T_other`,
canonicalize to `C`?

**Two distinct cases:**

1. **`C` has root `EML(L, R)` with no further canonicalization on
   the root.** Then the one-step predecessor was either `L` (with
   `T_other = R`) or `R` (with `T_other = L`). Two distinct
   `(predecessor, other)` pairs. **Branching factor = 2.**
2. **`C` has root that canonicalized away** (some rule fired on the
   outer EML). This case requires the *un-canonicalized* form to
   reconstruct the previous step. In the kernel-faithful ruleset,
   the only rules that fire on a Sub root (and EML reduces to
   `Sub(Exp(_), Log(_))` upstream of the kernel rules) and collapse
   to a non-EML form are identity/absorber rules:
   `Sub(_, 0) → _`, `Sub(0, Sub(0, x)) → x`, etc. These appear in
   the kernel-rule oracle but the *EML-tree canonical form* before
   reduction always has an EML root.

**Crucial distinction:** the canonical forms in `R_k` (the frontier
kernel's per-layer state) are **EML-tree canonical forms**, not
kernel-rule-reduced forms. The frontier kernel stores 128-bit
fingerprints of EML-trees post-canonicalization-via-the-kernel-rules,
but the TREE itself is always EML-rooted. The kernel-rules-reduced
form (the `reduction` column in `reductions.csv`) is only computed
by `tree-search reduce` for human display.

**Verdict:** backward branching from EML-tree-rooted canonical forms
is exactly 2 per step. MITM-by-narrowing has **bounded backward
branching factor 2**, exactly the same as Amy-Maslov's quantum-gate
MITM. The cost model from round 3 holds.

### 4.3 MITM cost-model refinement

**SUPERSEDED by §5.4 on 2026-05-22.** The "|R_{K/2}| meeting set"
claim conflates *enumeration cost* with *meeting-set membership
cardinality*. The order-of-magnitude headline (~25 orders saved at
K=100) survives all growth models tested in §5.2 within ±5 OoM, but
the single-host K=40-50 ceiling claim was derived from a flawed
cost model and needs reconstruction. See §5.4.

With backward branching = 2 confirmed, the round-3 cost model
deserves a careful re-check.

**Backward search depth-d reach.** A naive 2^d tree gives 2^50 ≈ 10^15
canonical forms at depth 50 from a single target. But the backward
set is, by induction over the tree-graph structure, **closed under
subtree extraction** — any subtree of a depth-d backward reachable
form is also backward-reachable at lower depth. The deduplicated
backward set therefore has size ≤ |R_d| forward (because any subtree
of a canonical form is itself a canonical form by structural
induction). At K=100, meeting-set size = |R_50| ≈ 10^25 (per
`streaming_frontier.md §0` growth-rate extrapolation from |R_19| =
1.07×10⁹ at ~10× per 2 K).

**Forward search depth-K=2d reach.** |R_100| ≈ 10^50.

**MITM saves**: 10^50 → 10^25, i.e., ~25 orders of magnitude. (Round
3's claim of ~14 orders of magnitude assumed a different growth
exponent; round 4 corrects to ~25 using the published growth rate.)

**Hard upper bound on what we can do:** |R_50| ≈ 10^25 forms is still
~10^16 times larger than the 94 GB host can hold. Even with Scheme A
(64-bit fp) + radix partitioning + zstd compression giving ~3-4×
compression, the meeting set at K=100 fits on no realistic single
host. MITM helps but **does not by itself** reach K=100.

**To reach K=100 we need MITM + at least one additional reduction**:
- Heuristic pruning that drops "useless" forms from the meeting set
  (most canonical forms are not on any K-minimal path to a useful
  target; an LLM-prior or learned reachability heuristic could prune
  90+%)
- Or restricting to a finite registry of "interesting targets"
  rather than every form
- Or distributing the meeting set across many hosts

The round-3 recommendation "MITM-by-narrowing is the top strategy"
**stands**, but round 4 makes explicit that **MITM alone gets us to
K ≈ 40-50, not K ≈ 100**. Reaching K=100 requires composing MITM with
one of: learned heuristic, restricted-target search, or distributed
meeting-set storage.

### 4.4 Round-4 corrections and additions

- **Drop H from active recommendation list.** Tower-depth is not a
  useful K lower bound for the EML basis. Recategorize as
  "original-research opportunity, no immediate ROI."
- **MITM-by-narrowing's backward branching is confirmed bounded at 2.**
  No longer "the single most important unknown" — this was the
  round-3 gating question and the answer is favorable.
- **MITM meeting-set storage is the new gating constraint** for K
  ≥ ~50. The cost model is 10^25 entries at K=100, ~10^13 at K=60,
  ~10^9 at K=40. K = 40-50 is the realistic single-host MITM ceiling.
- **The K=100 ambition requires a second axis of attack beyond MITM.**
  Heuristic pruning, target-restricted enumeration, and distributed
  storage are the three credible options. Each is a separate
  research workstream.
- **Top-line recommendation revised again** (now reflects round 4):
  1. **MITM-by-narrowing** for K ≤ 40-50 (single-host viable)
  2. **SAT-based exact synthesis** for K ≤ 25 (lower-risk
     complementary path; round 3 narrowed reach to K ≤ 15-25)
  3. **Distributed MITM meeting-set storage** for K = 50-70 (engineering
     work, requires the §register_only_kernels.md infrastructure
     plus the streaming-frontier multi-host machinery)
  4. **Learned-heuristic prior over canonical forms** for K = 70-100
     (research, no clean precedent for exact-match objective —
     would need novel work on hybrid neural+symbolic search)
  5. **AlphaTensor-style RL** as the long-horizon hedge

### 4.5 What round 4 did NOT measure

- **Exp 2 (SAT-based exact synthesis prototype for K ≤ 25).** Real
  engineering project: CNF encoding of EML tree shape + leaf
  assignment + N test-row constraints + CaDiCaL/Kissat invocation
  + symbolic verification of any SAT solution. Not doable in a
  literature round; needs a real implementation effort.
- **Empirical |R_50| measurement.** Hardware-blocked (K=21 is
  already hardware-blocked per STATUS.md §2.1; K=50 is wildly
  beyond). The ~10^25 estimate comes from extrapolation; if the
  growth rate slows (which equality-saturation theory says it must
  eventually, because canonical forms become "saturated"), the
  meeting-set size could be much smaller. **This is an unresolved
  empirical question.**
- **Heuristic pruning rate.** No published baseline for "what
  fraction of canonical forms at K=50 are on some K=100 minimal-form
  path to a useful target." Would need a research project to
  estimate even an order of magnitude.

### 4.6 Concrete next step (round 5+)

The cheapest remaining experiment is now SAT-based prototyping.
Specifically: encode "K=11 sub" (the smallest non-trivial case)
as CNF and verify that CaDiCaL/Kissat reproduces the
`bases/eml/reductions.csv` answer. If yes, scale to K=13-17 and
measure wall-clock. This becomes the K ≤ 25 path's first
empirical anchor.

The MITM-by-narrowing path needs a Rust prototype of
`narrow_one_step(C) → [(C', T_other), ...]` over the kernel-faithful
rule set. This is bounded engineering work (the rule set is the same
~60 templates already audited in round 3); a focused 1-2k LOC effort.

Both prototypes would inform whether the K = 40-50 single-host
ceiling is genuine or merely conservative.

---

## 5. Round 5 — Parallel verification of rounds 1-4

Six parallel subagents re-verified rounds 1-4 claims by reading
primary sources, in-tree code, and searching for missed 2023-26
work. The user flagged round 4 as feeling speculative; this round
confirms two major flaws and several smaller corrections.

### 5.1 Rust SMT/SAT crate availability

Verified against crates.io and lib.rs (May 2026):

| Crate | Version (last update) | License | Status |
|---|---|---|---|
| `rustsat` | 0.7.5 (2026-01-30) | MIT | **Recommended** — unified `SolveIncremental` trait + adapters for CaDiCaL/Kissat/Glucose/MiniSat/BatSat; published at SAT 2025 |
| `cadical` | 0.1.16 (2025-04-24) | MIT | Wraps CaDiCaL 1.9.5; bundled C++ source, statically linked |
| `kissat` | 0.1.0 (2021-10-10) | MIT | Single release; thin binding, Kissat-the-library is mature |
| `splr` | 0.17.2 (2024-02-04) | MPL-2.0 | Pure Rust CDCL; viable but slower |
| `varisat` | 0.2.2 (2020-09-09) | MIT/Apache-2.0 | Effectively unmaintained but stable |
| `z3` | 0.20.0 (2026-04-01) | MIT | High-level wrapper over Z3 ≥4.8.17; transcendental theories supported by the solver but **NOT exposed in the high-level `ast` module** — would require dropping to `z3-sys` FFI |
| `cvc5` + `cvc5-sys` | 0.4.0 (2026-04-15) | BSD-3-Clause | Active; requires cvc5 built from source via `CVC5_DIR` |
| `boolector` | 0.4.3 (2022-04-05) | MIT | Stale; Boolector superseded by Bitwuzla (no Rust binding) |
| `yices2` | 0.1.4 (2023-09-01) | GPL-3.0 | LRA + BV only; **GPL** is a downstream-licensing constraint |
| `good_lp` + `coin_cbc` | 1.15.1 / 0.1.8 | MIT | LP/ILP front-ends; relevant for e-graph extraction |
| dReal | none | — | **No Rust bindings exist.** dreal4 is C++/Python only |
| **GPU SAT** | — | — | ParaFROST, GpuShareSat exist as C++/CUDA on GitHub; **no Rust bindings.** |

**Recommendation for the SAT-based exact-synthesis prototype**
(Experiment 2 from STATUS.md): use `rustsat-cadical` as the backend.
Skip Z3 for the prototype because (a) transcendental theories
aren't in the high-level Rust API, (b) the combinatorial CNF
encoding doesn't need them, (c) per-topology SAT calls will be tiny
and CaDiCaL is fast. If the prototype works, a follow-on SMT layer
using `z3` via `z3-sys` for *verifying* SAT-discovered candidates
is the natural next step.

For the egg/egglog integration (extraction-only with budget): no
first-party bridge to Z3 exists; standard pattern is "extract
from e-graph, hand to Z3 by-hand term translation." Acceptable for
verification but means we'd write the bridge.

### 5.2 |R_k| growth model — round-4 numbers were INCONSISTENT

Verified against measured data in `streaming_frontier.md §0`:

- |R_9|→|R_11|: 10.3×
- |R_11|→|R_13|: 10.8×
- |R_13|→|R_15|: 11.1×
- |R_15|→|R_17|: 11.4× (|R_17| = 9.14×10⁷)
- |R_17|→|R_19|: 11.7× (|R_19| = 1.07×10⁹)

Round 4 claimed `|R_50| ≈ 10^25` (model b: 11.7× constant) and
`|R_100| ≈ 10^50` (model a: 10× constant) — **two different growth
models in the same paragraph**. Re-projection under three models:

| Model | |R_50| | |R_100| |
|---|---|---|
| (a) constant 10× | 1×10²⁴ | 1×10⁴⁹ |
| (b) constant 11.7× | 1×10²⁵ | 6×10⁵¹ |
| (c) linearly increasing (10.3→11.7+0.3/step) | 2×10²⁶ | (capped by Catalan bound 6×10⁵⁶) |

**Structural upper bound**: Catalan tree count with 4 minimal
leaves at K=2n+1 is `C_n × 4^(n+1)`. Empirical saturation at K=17
and K=19: 24% and 21% of the Catalan bound respectively — roughly
flat. This suggests the **asymptotic growth ratio is capped at
~13-15×** (the Catalan bound's own growth rate), not the round-4
10× lower bound.

**Headline order of magnitude (~25 orders saved at K=100) is robust
across all three models** (within ±5 OoM). The K=40-50 single-host
ceiling claim from round 4 also survives all three models —
the meeting-set crossover with a 94 GB budget is K_meeting=21,
giving K_total=42, robust because the growth rate is steep enough
that any of 10×/12×/15× hits the budget at roughly the same K.

**Corrections to the doc:**
- Replace "|R_50| ≈ 10²⁵" with "|R_50| ≈ 10²⁴⁻²⁷ (UNMEASURED, model-dependent)"
- Replace "|R_100| ≈ 10⁵⁰" with "|R_100| ≈ 10⁴⁹⁻⁵⁶ (UNMEASURED; capped at Catalan bound 6×10⁵⁶)"
- Keep K=40-50 single-host ceiling — robust under all models
- Keep ~25-order-of-magnitude MITM saving — robust

### 5.3 Backward-branching=2 claim: FALSIFIED

This is the major round-5 correction. Round 4 argued every non-leaf
canonical form is EML-rooted (because EML is the only non-leaf
operator), so backward branching is exactly 2.

**This is wrong.** Verified by reading the in-tree code:

1. **There is no `EML` constructor in the kernel canonical-form
   vocabulary.** The kernel kinds are
   `{Undef, NegInf, PosInf, Var, Rat, Exp, Ln, Recip, Sub, Add, Mul}`
   (per `crates/gpu-search/build.rs:838-848`, `kind_priority_v<...>`
   table). EML is a *search-basis* macro defined in
   `crates/dag/src/basis_registry.rs:5-16` whose `operator` field
   lowers to `(Sub (Exp (Arg 0)) (Ln (Arg 1)))`.
2. **`combine()` lowers and canonicalizes immediately.** The
   generated `combine` function (`crates/gpu-search/build.rs:785-820`)
   produces `runtime::sub(s, runtime::exp(s, children[0]), runtime::ln(s, children[1]))`.
   Each `runtime::{sub,exp,ln}` dispatches through the kernel-
   faithful Theory rules
   (`crates/gpu-search/src/backend/gpu/dispatch_common.cuh:228-234`).
   The resulting interned root is **any kernel kind**, not "EML."
3. **`pool_subtree_hash` hashes by kernel kind** — `crates/gpu-search/src/kernel_pilot_fingerprint.cuh:170-215`.
   `R_k` stores fingerprints of post-canonicalization kernel-vocab
   trees, not of EML-rooted trees.
4. **`reductions.csv` confirms.** The "reduction" column (the actual
   canonical kernel-vocab form) for K=3 exp is `(Exp (Var 0))` —
   Exp-rooted, not Sub-rooted. K=7 ln is `(Log (Var 0))` — Log-rooted.
   K=5 neg is `(Sub (Log (One)) (Var 0))` — Sub-rooted but with
   `Log(One)` inside that further reduces to `Rat 0` then
   `Sub(0, x) → -x`-style.
5. **Specific rules that collapse the outer Sub:**
   - `SubXZero` (`standard_rules.cuh:299`): `Sub(x, 0) → x`
   - `SubLnLn` (`standard_rules.cuh:402`): `Sub(Ln a, Ln b) → Ln(Mul(a, Recip(b)))`
   - `LnExp` (`standard_rules.cuh:513`): `Ln(Exp x) → x`
   - `ExpLn` (`standard_rules.cuh:568`): `Exp(Ln x) → x`
   - `SubSelf` (`standard_rules.cuh:279`): `Sub(x, x) → 0`

When these fire on the outer Sub of a fresh `combine` result, the
canonical form is non-Sub-rooted. The round-4 case analysis
acknowledged these rules existed but dismissed them as "not
applying to EML-tree canonical forms" — but EML-tree canonical
forms aren't what the frontier kernel stores.

**Concrete trace, K=3 exp.** `combine(Var0, One)` produces
`sub(exp(Var0), ln(One))`. `LnOne` (line 543) fires:
`Ln(1) → 0`. Then `SubXZero` (line 299) fires:
`Sub(Exp(Var0), 0) → Exp(Var0)`. **The outer Sub is gone.** The
canonical form is `Exp(Var0)`, an Exp-rooted form with one child.
Its "predecessor" under the inverse of `combine` is not a
unique pair `(L, R)`; multiple `(L, R)` pairs could produce
`Exp(Var0)` after canonicalization (e.g., `combine(Var0, anything
canonicalizing to 1)`).

**Branching factor for canonical forms whose outer Sub collapsed:**
unbounded by the size of the equivalence class of the collapsed
side. For "anything that reduces to 1", that class includes
`One`, `Exp(Zero)`, `Recip(One)`, `Ln(Exp(One))`, `Mul(One, One)`,
... — infinite.

**MITM-by-narrowing requires a bounded backward operator.** The
round-4 argument was the only published case for bounded
backward branching in this setting; with that argument broken,
MITM viability becomes unclear. **The round-3 recommendation
ordering (MITM #1) is now in doubt.**

### 5.4 MITM cost model: enumeration cost ≠ meeting-set membership

A second flaw in round 4's reasoning, separate from §5.3: the doc
claimed the deduplicated backward set has size ≤ |R_{K/2}| by
"subtree closure." This conflates two distinct quantities:

- **Backward enumeration cost** (how many canonical forms the
  backward search must examine). This is bounded above by
  |R_{K/2}| because every backward-reachable form is itself a
  canonical form. Upper bound, possibly loose.
- **Meeting-set membership cardinality** (how many canonical
  forms are in BOTH the forward depth-K/2 set AND the backward
  depth-K/2 set). This is the *intersection*, bounded above by
  the minimum of the two sets, and in general much smaller.

The round-4 doc cited |R_{K/2}| as if it were the *meeting-set
cardinality*, then used that to argue MITM saves ~25 orders of
magnitude. The order-of-magnitude saving is real (any MITM-style
algorithm halves the exponent), but the precise meeting-set size
depends on backward reachability, which round 4 did not establish.

**Honest cost model**: per Holte 2016's MM upper bound, the
number of MITM expansions is `≤ |{n : g(n) ≤ C*/2}|` on either
side. For EML this is `|R_{K/2}|` if backward reachability is
universal; smaller if it isn't. The doc should cite "MITM enumeration
cost on the order of |R_{K/2}|" rather than "meeting-set has |R_{K/2}|
elements."

This doesn't change the K=40-50 single-host ceiling estimate
(which uses |R_{K/2}| × 16 B per side as memory bound) but it
changes the framing: the bound is on *traversal*, not membership.

### 5.5 Amy-Maslov quantitative claims: VERIFIED

Round-2's numbers held up under primary-source verification (via
ar5iv HTML mirror of `arXiv:1206.0758`):

- 3-qubit depth-5: 36,042,958 circuits, 7,738,582 KB RAM (the
  "36M, 7.7 GB" claim is correct to 2 sig figs).
- 4-qubit depth-3: 1,755,677 circuits, 284,596 KB RAM (the
  round-2 "1.7M, 284 MB" claim is correct).
- Speedup formula `O(B^l) → O(B^{l/2} log B^{l/2})` is the paper's.
- Closure under inversion explicitly required.

**However:** the Amy-Maslov analogy itself is structurally weaker
than rounds 2-4 implied. Unitary gates compose as a *group*
(bijective, associative, inverses in the gate set). EML's
canonicalization is *many-to-one*. The Amy-Maslov MITM analysis
**does not carry over directly to non-bijective operators**, and
no published analysis of MITM with non-bijective rewrite-system
operators was found. **The MITM-by-narrowing direction is novel
work, not a literature borrow** — and §5.3 surfaces a specific
mechanism (canonical-collapse) that breaks the cleanest
analogy.

### 5.6 Holte 2016 MM claims: VERIFIED

Priority function `pr_F(n) = max(f_F(n), 2·g_F(n))` confirmed via
secondary citations (the SoCS follow-up
`ojs.aaai.org/index.php/SOCS/article/view/18399`) and the
ScienceDirect summary of the journal version. C*/2 theorem and
predecessor-function-not-inverse requirement confirmed.

### 5.7 Lower-bound directions: ALL TEN VACUOUS

A separate verifier surveyed 10 candidate K-lower-bound invariants
beyond tower depth (Boolean/AC circuit complexity, Kolmogorov,
subterm DAG size, Sheffer-NAND lower bounds, Strassen partial-
derivative method, Khovanskii fewnomial bounds, Cayley-graph
geodesic, communication complexity, monomial-cone, approximation-
theory exact bounds). **None give a non-trivial bound for ≥ 5 of
the 10 known K-table cases.** The best any direction achieves is
`K ≥ 1` (trivial) or matches K(exp)=3 by coincidence.

The root cause across all directions: published lower-bound techniques
lower-bound f's complexity *in its native basis* (Boolean over
{∧,∨,¬}, arithmetic over {+,×}, etc.). EML's transcendental basis
is adversarially mis-aligned with f's native complexity — algebraic
targets like x·y cost K=17 because the basis cannot produce a ×
gate without nesting exp/log/sub layers, and no published
lower-bound technique handles this mis-alignment.

**Round-4's demotion of direction H stands; extends to ALL known
function-property invariants.** A future EML lower-bound result
would need to be basis-relative — formulated in terms of EML-
specific structure (e.g., the abelian-group invariant from
Stachowiak 2025) — and no published precedent exists in any
transcendental basis.

### 5.8 New actionable directions from 2024-26

A separate verifier surveyed 2023-26 program-synthesis work. Three
items meaningfully shift strategy beyond what rounds 1-4 concluded:

**(a) Neural-guided e-graph extraction + LLM-guided saturation.**
The most directly applicable cluster — maps onto the existing
egglog audit oracle.
- **SmoothE** (Cai et al., ASPLOS 2025) — differentiable e-graph
  extraction; gradient relaxation of ILP-style min-cost extraction.
- **MCTS-GEB** and tensor-graph MCTS extension (PACT 2024,
  `arXiv:2410.05534`) — MCTS *builds* the e-graph; reports up to
  11% over greedy on tensor graphs.
- **LGuess: LLM-Guided Equality Saturation** (EGRAPHS @ PLDI 2025,
  `arXiv:2604.17364`) — LLM picks saturation checkpoints.
- **Guided Equality Saturation** (Steuwer et al., POPL 2024) —
  semi-automatic guides.

For K > 17, a hybrid: keep brute-force GPU enumeration through
K~17 for the canonical-form registry, but use a learned extractor /
rule-scheduler on top of saturated layers from the frontier kernel.
The cost-model artifact already in `survey/` plus the in-process
egglog audit make this a small lift.

**(b) Searchformer-style search-trace distillation.** Lehnert et
al., `arXiv:2402.14083`. Encoder-decoder transformer trained to
emit A*'s expansion trace; on Sokoban, 93.7% optimal with up to
26.8% fewer expansions than the teacher. Our GPU pipeline already
produces complete K=17 enumeration traces; training a student to
predict which Catalan shape × assignment becomes canonical (or
maps to target) is a clean teacher-student setup with the data
already free. No public application to expression synthesis
exists — would be genuinely new work.

**(c) AlphaEvolve** (DeepMind 2025; `arXiv:2511.02864`). LLM-
directed evolutionary code search with population-based selection.
Useful only as a *meta-search* over rewrite-rule sets / kernel-
basis choices (the `rewrite-tools basis-explore` axis), not over
expression trees themselves. Could find better basis candidates
than `--candidate all` curates by hand. Complementary to, not
replacement for, the kernel-search loop.

**Everything else (reasoning LLMs, HTPS, ToT/GoT, MCTS-synthesis,
differentiable SR, clone theory)** is either misaligned with the
discrete-exact objective, scales below K=17 anyway, or is
sufficiently captured by what rounds 1-4 already considered.

**Round-5 addition to the top-line recommendation:**

- **Neural-guided e-graph extraction (SmoothE / MCTS-GEB / LGuess)**
  inserted at slot 4 in the ranking. Replaces the dormant
  "equality saturation with budgeted reverse extraction" item,
  which was the same technology without the learned component.

### 5.9 Net effect on the strategy

| Item | Status before round 5 | After round 5 |
|---|---|---|
| MITM backward branching = 2 (§4.2) | Claimed BOUNDED | **FALSIFIED** — branching unbounded on collapsed forms; §5.3 |
| MITM cost model |R_{K/2}| (§4.3) | Claimed tight | **WEAKENED** — bound is on enumeration not meeting-set membership; §5.4 |
| |R_50| / |R_100| projections | Single estimate | **WIDENED** to model-dependent ranges; §5.2 |
| K=40-50 single-host ceiling | Stated as derived | **ROBUST** — survives §5.2 model recompute under all 3 growth models |
| Tower-depth lower bound (H) | Demoted in round 4 | **CONFIRMED DEAD** + extended to all 10 surveyed lower-bound directions; §5.7 |
| Amy-Maslov analogy | Cited as blueprint | **WEAKENED** — analogy assumes bijectivity which EML lacks; §5.5 |
| Z3/CaDiCaL availability in Rust | Speculative | **CONCRETE** — `rustsat-cadical` is the recommended SAT path; `z3` exists but transcendentals not in high-level API; §5.1 |
| 2024-26 missed work | Listed FunSearch + AlphaTensor | **EXTENDED** with SmoothE/MCTS-GEB/LGuess, Searchformer, AlphaEvolve; §5.8 |

**Revised top-line recommendation (round 5):**

1. **SAT-based exact synthesis** for K ≤ 25 using `rustsat-cadical`.
   Round 5 promotes this from #2 to #1 because (a) §5.3 falsified
   the MITM-by-narrowing case, (b) Rust tooling is concrete and
   ready, (c) K ≤ 25 is genuinely tractable per the exact-Boolean-
   synthesis literature.
2. **MITM with a corrected backward operator.** Demoted from #1
   pending a new analysis: either restrict the backward operator
   to *bounded local rewrites* (sacrificing completeness for
   tractability), or replace narrowing with a learned predecessor
   operator (machine-learned model predicting plausible
   predecessors). The pure-narrowing path is no longer the clean
   blueprint round 3 made it out to be.
3. **Neural-guided e-graph extraction** (SmoothE / MCTS-GEB /
   LGuess line). Promoted from round-4 slot 4 because §5.3/§5.4
   broke MITM and this is the next most actionable direction with
   real 2024-25 paper backing.
4. **Searchformer-style search-trace distillation.** Newly added;
   data already free from GPU pipeline.
5. **Distributed MITM meeting-set storage.** Engineering work, K=50-70
   regime, depends on MITM viability being re-established.
6. **AlphaEvolve as meta-search over basis candidates.** Complementary,
   not a primary path.
7. **AlphaTensor-style RL.** Long-horizon hedge; unchanged.

**Demoted further in round 5:**
- Tower-depth lower bounds — confirmed dead AND generalized to all
  10 surveyed lower-bound directions
- Pure MITM-by-narrowing — falsified case for bounded backward
  branching; needs corrected formulation before re-promotion

### 5.10 SAT toolchain wired (2026-05-22)

`crates/sat-explore` created with `rustsat 0.7.5` + `rustsat-cadical
0.7.5` deps. Two smoke tests pass under `nix develop .#cuda`:
`xnor_finds_consistent_assignment` (returns SAT with x == y for
`(x ∨ ¬y) ∧ (¬x ∨ y)`) and `contradiction_returns_unsat`
(`x ∧ ¬x` → UNSAT).

**Build observations:**

- `rustsat-cadical` bundles CaDiCaL 1.9.5 C++ source and statically
  links via the `cc` crate. Build is self-contained.
- `bindgen` (transitive dep) needs `libclang` available at
  `LIBCLANG_PATH`; as of 2026-05-25 both default and cuda devShells
  provide nixpkgs `libclang` plus the GCC runtime in `LD_LIBRARY_PATH`.
- Build wall-clock: ~30s cold for CaDiCaL + ~10s for the Rust crate.
  Subsequent rebuilds are incremental.
- Test wall-clock: < 10ms for both tests combined.

**What this proves and what it doesn't:**

✅ The Rust SAT toolchain runs on the project's aarch64-linux host.
✅ CaDiCaL via rustsat solves trivial CNF correctly.
✅ The crate is buildable in CI under the cuda devShell.

❌ Nothing about whether SAT can actually solve the EML K-minimal
problem. The encoding design is the round-6 deliverable.

**Specifically deferred to round 6:**

1. **Encoding choice.** The Soeken/Haaswijk Boolean-exact-synthesis
   encoding uses truth-table-row constraints (`x_{i,t} ↔ gate-
   semantics(...)`). For EML the analog needs real-valued evaluation
   per test row, which SAT can't model directly. Three candidate
   encodings need empirical comparison:
   - (a) **Fingerprint-equality SAT**: encode "tree of size K has
     fingerprint matching target_fp" using bit-vector arithmetic.
     Requires SAT-encoding the FNV-1a hash function over the tree
     walk. Likely infeasible at large K because hash computation is
     ~100s of bit-operations per tree node.
   - (b) **Discretized test grid**: pick rational test points where
     EML evaluation is itself rational, encode value-matching as
     bit-vector equality. For exp/ln, almost no rational points
     give rational outputs — would need interval arithmetic with
     tolerance bands, which loses exactness.
   - (c) **SAT-as-topology-enumerator only**: use SAT to enumerate
     "Catalan topology × leaf assignment" with structural pruning
     constraints (no NegInf in positions that early-terminate to
     Undef, no Var0 in both sides of a binary-symmetric operator,
     etc.). Hand each satisfying assignment to the existing GPU
     canonicalizer for fingerprint match. Doesn't fundamentally beat
     enumeration but could prune more aggressively than the current
     bytecode-driven approach.

2. **Empirical anchor.** Reproduce K=3 exp via the chosen encoding,
   verifying the existing `(EML Var0 One)` answer in `reductions.csv`.
   If that works, scale to K=11 sub.

3. **Decide between SAT (combinatorial-only) and SMT (Z3 via z3-sys
   with transcendentals).** Z3 *can* express `exp` and `ln` directly,
   but the high-level `z3` Rust crate doesn't expose them — would
   need raw FFI. Worth experimenting *only* if option (a) or (b)
   above proves infeasible.

These are real research questions whose answers gate the next 1-2
weeks of work. Round 6's first job is picking encoding (a)/(b)/(c)
empirically rather than analytically.

### 5.11 Concrete next step (round 6+)

(See §6 below — round 6 investigated all candidate encodings in
parallel and surfaced several material corrections.)

---

## 6. Round 6 — Parallel encoding investigations

Round 5's §5.10 listed three candidate SAT encodings (a, b, c) without
deep investigation, plus a vague "investigate SMT/Z3 path" follow-up.
Round 6 dispatched seven parallel subagents to investigate every
plausible encoding family and explicitly ask each to surface options
prior rounds missed. Many round-5 claims were corrected.

### 6.1 Critical correction: Z3 has no `exp` / `log` operators

**Falsified round-5 §5.1 claim.** Round 5 said Z3 supports transcendental
theories internally but doesn't expose them in the high-level Rust API,
implying `z3-sys` FFI could reach them. **This is wrong.** Z3's
`arith_decl_plugin.h` (the canonical operator list) contains:

```
OP_NUM, OP_LE/GE/LT/GT, OP_ADD/SUB/UMINUS/MUL/DIV, OP_IDIV/REM/MOD,
OP_TO_REAL/TO_INT/IS_INT, OP_ABS, OP_POWER, OP_POWER0,
OP_SIN, OP_COS, OP_TAN, OP_ASIN, OP_ACOS, OP_ATAN,
OP_SINH, OP_COSH, OP_TANH, OP_ASINH, OP_ACOSH, OP_ATANH,
OP_PI, OP_E, OP_NEG_ROOT, OP_U_ASIN, OP_U_ACOS
```

No `OP_EXP`, no `OP_LOG`. There is `OP_POWER` (and `OP_E` for the
constant `e`), but no decision procedure for symbolic-base power.
Z3 issue #1383 is a 9-year-old open feature request for transcendental
support; the lack is structural, not API-surface.

**Source:** Z3 master `src/ast/arith_decl_plugin.h`; Z3 issue #1383.

Round-5 was wrong; round-6 retracts.

**Implication:** the encoding-(d) path (Z3 + NRA + transcendentals via
z3-sys) is dead at the C++ level, not just at the Rust binding level.
**cvc5** *does* have native `exp`/`log` (added via incremental
linearization with tangent planes + secant lines, Cimatti et al.
ATVA 2022) and the `cvc5` Rust crate exposes them — but cvc5 is
incomplete (returns "unknown" frequently) and round-6 §6.4 below
estimates its realistic K reach at K ≤ 10. **The whole encoding-(d)
direction is now demoted to a one-day spike at most.**

### 6.2 Encoding (a) — fingerprint-equality SAT

Investigated in depth. Findings:

- **CNF size estimate (corrected upward from round 5).** Per-channel
  64-bit multiply bit-blasts to ~22k clauses (not the 4k claimed
  earlier). At K=17 with 8 internal nodes × 2 channels × ~17 hash
  steps × 22k clauses ≈ **6M clauses total**. At K=25, ~9M.
- **Realistic reach with CaDiCaL.** Cryptanalysis precedent (Mironov-
  Zhang SAT 2006 on MD5/MD4 preimage; Nossum 2012 on SHA-1) shows
  CaDiCaL handles ~10⁶ clauses in seconds, ~10⁷ in hours-to-
  intractable. **K=11 single-topology** is plausible at minutes;
  K=15 borderline; K=17 unlikely to terminate. **NOT competitive
  with the existing GPU pipeline** at any K the pipeline reaches.
- **Critical insight: replace FNV-1a with SAT-friendlier hash.**
  Polynomial hash over GF(2³¹-1) with fixed prime multiplier
  bit-blasts to ~5-10k clauses/step (4× reduction from FNV-1a's
  schoolbook multiply). Per-node CNF drops from ~750k to ~170-340k
  clauses; total at K=17 drops to ~1.5M. **At K=11-15 this is
  CaDiCaL's seconds-to-minutes regime.** Collision rate at 62 bits
  (two 31-bit channels) is comparable to Scheme A's 64-bit.
- **Best use case: single-target SAT** (existence question for a
  specific fingerprint), NOT enumeration of all `R_k`.

**Verdict on (a):** viable for single-target queries at K ≤ 15 with
the polynomial-hash redesign. Not a replacement for the GPU
enumeration. The 62-bit polynomial hash for the SAT prototype is
the load-bearing recommendation.

### 6.3 Encoding (b) — discretized rational test grid: DEAD

Falsified by Lindemann-Weierstrass:

- EML(x, y) = exp(x) - ln(y) is rational iff `exp(x) - ln(y) ∈ ℚ`.
- For x=0: EML(0,y) = 1 - ln(y) is rational iff ln(y) ∈ ℚ iff y=1.
  So only `(0, 1)` gives rational EML.
- For y=1: EML(x, 1) = exp(x) is rational iff exp(x) ∈ ℚ iff x=0
  (Lindemann-Weierstrass).
- Extending to ±∞ leaves: enumerated all useful rational/extended-
  rational evaluation points; exactly **8 points produce a defined
  output, and those 8 points map to only 4 distinct values** (0, 1,
  ±∞). Not enough signal to distinguish non-constant targets.

**Interval-arithmetic relaxation degenerates into encoding (c)**
with extra noise: any SAT-satisfied tree under FP tolerance is a
witness candidate requiring symbolic verification anyway.

**Algebraic-number test points + SMT**: cvc5 at K ≤ 11-13 with
hand-crafted topology pruning. Below the GPU's K=17 ceiling.

**Verdict:** drop encoding (b) entirely. It's a useful negative
result — explains why Boolean exact synthesis (Soeken/Haaswijk) works
(2ⁿ truth-table rows are the natural discretization) but doesn't
transfer to transcendental DSLs.

### 6.4 Encoding (c) — SAT-as-topology-enumerator: DEAD STANDALONE

Reading the in-tree code (`theory/common/standard_rules.cuh:260-786`,
`rewrite_search_kernel.cuh:81-95`, `kernel_frontier.cuh:96-208`,
`launch_frontier.rs:2166-2240`) showed the GPU pipeline ALREADY
performs:

- **Inline canonicalization during enumeration** via 50+ kernel-
  faithful rules (`SubXZero`, `SubLnLn`, `LnExp`, `ExpLn`,
  `SubSelf`, etc.). Every internal-node construction canonicalizes
  before the parent is built.
- **Undef early-termination** at the bytecode walk.
- **Implementation-3 child-position pre-filter** dropping
  guaranteed-Undef join pairs before kernel launch.
- **Frontier-level dedup by fingerprint** in `R_k`.

`|R_17|` = 9.14×10⁷ canonical forms out of ~3.7×10⁸ enumerated
trees → **~75% of trees already eliminated by inline canonicalization
+ dedup.** SAT-side savings would have to be additional on top of
this 75%, and the only net-new constraints SAT can encode that the
GPU pipeline doesn't are:

- Add/Mul commutativity ordering (left ≤ right by leaf index)
- Variable-permutation symmetry for symmetric targets
- Distributive normal form (semantic, not a single pattern)
- Right-leaning associativity canonical form

These overlap heavily with what frontier-dedup already removes
downstream. **The only credible SAT win is single-target solving
with an `interp(T) = target` encoding** — which is encoding (a) or
(b), not (c).

**AllSAT enumeration cost** (the original framing of encoding (c)):
modern AllSAT via blocking clauses pays O(N) clauses per solution;
at K=17 with ~10⁸ candidates, blocking-clause CNF balloons to ~10⁹
clauses → unworkable. CaDiCaL's enumeration rate is ~10⁶/sec at
best; the GPU does ~10⁸/sec.

**Verdict:** drop encoding (c) standalone. Add the
**commutativity / variable-symmetry constraints to the GPU enumerator
directly** (a Catalan-shape generator emitting only canonical
orderings) — cheaper than going through SAT.

### 6.5 Encoding (d) — Z3 / cvc5 / dReal / MetiTarski

After the round-6 §6.1 correction:

- **Z3:** dead, no exp/log in C++ plugin
- **cvc5** (Rust crate v0.4.0): incomplete incremental-linearization
  approach; realistic K ≤ 10. Worth a one-day spike at K=7 (the
  smallest non-trivial case) to confirm it can't beat egglog
- **dReal-4**: only solver with usable nested-transcendental
  support; K=17 plausibly tractable via δ-decidability. No Rust
  bindings; would require C++ shell-out. **δ-sat ≠ exact match** —
  candidates need exact post-check via egglog
- **MetiTarski**: theorem-proving direction, hand-crafted ~10-100-
  term proofs, no synthesis precedent. Wrong tool

**Verdict on (d):** budget a one-day cvc5 K=7 spike. If it doesn't
reproduce the known K=7 ln canonical form, the whole SMT path is
dead. If it does, scale to K=11 and reassess. **Do not invest
beyond the one-day spike without empirical justification.**

### 6.6 Alternative solver classes (ILP, CP-SAT, MaxSAT, ASP, QBF, Prolog)

Investigated:

- **ILP/MIP via `good_lp`**: dominated by SAT for this shape. Soeken
  TCAD 2020 explicitly compared SAT vs ILP for Boolean exact
  synthesis and concluded SAT wins past 8 gates. Demote.
- **CP-SAT via OR-Tools** (`cp_sat`, `cpsat-rs`): **GENUINELY
  DIFFERENT.** Native `AddElement(idx, table, var)`, `AllDifferent`,
  `Circuit` constraints map cleanly to "select a leaf from an
  alphabet" (no manual CNF encoding). Empirically beats CNF on
  problems with element/cardinality structure by 5-50×. Realistic
  K ≤ 21-23. Build dependency: system OR-Tools + libprotobuf
  (heavier than rustsat-cadical's vendored single-TU build).
  **Promote as a credible parallel prototype.**
- **Pumpkin** (`pumpkin-solver`, ConSol-Lab TU Delft, CP 2025):
  **pure-Rust LCG CP solver.** Same paradigm as CP-SAT, sidesteps
  the OR-Tools system dependency. K ≤ 19-21 expected, younger than
  CP-SAT so less polished. **Promote as a pure-Rust alternative.**
- **PB/cardinality via `rustsat`** native support: ergonomic
  improvement on top of CaDiCaL (use `card::Exactly` instead of
  hand-rolled at-most-one). Same expressive power but smaller
  encodings → marginally better tail behavior (+1-2 K). **Adopt.**
- **MaxSAT**: solves a different problem (best approximation vs
  exact match). Useful only with discretized grid (encoding b)
  which is dead. Demote.
- **QBF**: wrong tool for ground problem. Demote.
- **ASP via clingo**: grounding blowup at large alphabets; K ≤ 17-
  19. Dominated by CP-SAT. Demote.
- **Prolog (CLP)**: backtracking with constraint propagation, no
  clause learning. K ≤ 13-15. Demote.

**Verdict:** the SAT recommendation broadens. Primary backend stays
`rustsat-cadical` with `card::Exactly` encodings. **Parallel prototypes:
Pumpkin (pure-Rust LCG) and CP-SAT (OR-Tools)** both deserve a
small spike to measure expressiveness gains over pure CNF.

### 6.7 Declarative-symbolic family (BDD/ZDD/SDD/Datalog/e-graph/FTA/SMS)

**§7.4 PARTIAL UPDATE 2026-05-22**: the "bounded-treewidth e-graph
extraction (Goharshady/Parreaux OOPSLA 2024)" item below is
SUPERSEDED — round-7 measured treewidth on K=11 syntactic e-graph at
168, super-linear in K, with hub structure that no smarter
elimination ordering can fix. **Drop that sub-direction.** SMS and
e-boost recommendations within §6.7 stand.

- **BDD/ZDD/SDD**: each requires Boolean-encoding `Fp128`
  arithmetic — same bit-blast problem as encoding (a). Realistic K
  ≤ 9. **Dead end.**
- **Datalog (Soufflé)**: a Datalog rule expressing `R_k` would scale
  to ~10⁸ tuples but is just a slower CPU clone of our GPU frontier
  DP. **No asymptotic advantage.**
- **clingo ASP**: dominated by SAT/CP per §6.6
- **E-graph exact extraction with bounded treewidth**
  (Goharshady/Parreaux/Lam **OOPSLA 2024**): **GENUINELY NEW.**
  Polynomial-time extraction for e-graphs with bounded treewidth.
  Our frontier DP has layered structure that *might* have bounded
  treewidth — this is a measurable property and a one-week spike
  could settle it. **Promote: measure treewidth of K=11 e-graph
  as a gating experiment.**
- **e-boost** (Pang et al. **ICCAD 2025**, arXiv:2508.13020): 558×
  speedup over plain ILP, 19% over SmoothE via parallel-DAG heuristic
  + ILP warm-start. **Promote: drop-in replacement for current
  ILP-based extraction.**
- **FTA intersection**: conceptually equivalent to our frontier DP,
  no leverage. Dead end.
- **SAT Modulo Symmetries (SMS)** (Kirchweger/Szeider
  **TOCL 2024**, AAAI 2025): **GENUINELY NEW AND HIGHEST PAYOFF.**
  Custom CDCL propagator that enforces lex-minimal canonical form
  during search, eliminating combinatorial cost of static symmetry-
  breaking clauses. Routinely enumerates ~10⁹ canonical graphs at
  vertex counts that overwhelm static-breaking SAT. **Should be
  TIGHTLY COUPLED to the SAT prototype**, not a separate track.
  Currently C++ propagator on top of CaDiCaL, no Rust port —
  integration cost is real but well-scoped.

**Verdict:** three declarative-symbolic items worth promoting:
**SMS** (highest payoff, integrate with SAT), **e-graph extraction
with bounded treewidth** (measurement-gated, immediate), and
**e-boost** (drop-in for our existing ILP extraction).

### 6.8 Hybrid + missed approaches

**§7.1 SUPERSEDED 2026-05-22**: the "partial-tree observational
equivalence" item below was FALSIFIED by round-7 stream A — the
pipeline already implements three-level subtree canonicalization
(per-thread pool intern + per-layer R_k fingerprint dedup +
cross-layer global registry). The "2-5× pruning" estimate was
transported from a SyGuS baseline with no canonicalization. **Drop
this direction.** Other items in §6.8 (d-DNNF via `rsdd`, symmetry-
quotient synthesis PLDI 2025) remain as deferred spikes.

- **Partial-tree observational equivalence** (Albarghouthi
  FMCAD 2013): **GENUINELY NEW for our pipeline.** The kernel today
  canonicalizes COMPLETE forms in `R_k`; partial-tree OE during
  bottom-up construction (every subtree keyed by canonical value
  immediately, merging redundant subtrees BEFORE extending) is a
  standard SyGuS speedup. Expected **2-5× pruning at K ≥ 15**;
  no published number for transcendentals at K=17 yet. **Highest-
  leverage immediate engineering optimization.**
- **d-DNNF via `rsdd`** (Holtzen, Berkeley) — Rust-native SDD/BDD
  library. Worth a one-week spike to see whether compiled circuit
  for K ≤ 19 fits in memory and supports cheaper model-count than
  incremental SAT. Lower expected payoff than partial-tree OE.
- **Symmetry-quotient synthesis** (Hoffmann-Sauer-Schäfer
  **PLDI 2025**): exploits group-action symmetries. Could surface
  higher-order semantic symmetries the kernel-faithful rules don't
  currently quotient. Most novel, most speculative.
- **CEGAR for synthesis**: doesn't apply to ground specs (our
  target is one fingerprint, not a quantified property). Dead end.
- **GP with neutral mutations / SLS / rejection sampling**: all
  inherit STOKE's forward-only MCMC characteristics; exact-match
  landscape is zero-information, fitness-driven methods fail.
- **Differentiable AST synthesis**: round-5 §5.8(a) SmoothE already
  covers this. No new development.
- **cvc5-Trans** (Reynolds et al. **CAV 2024**): verification only,
  not synthesis. Demote.
- **Compositional synthesis** (Lee-Heo-Yi POPL 2024): conceptual
  framing only; our pipeline already exploits compositionality via
  the basis-expansion rule.

### 6.9 Revised top-line recommendation (round 6)

The strategy reshuffles substantially:

1. **SAT with `rustsat-cadical` + `card::Exactly` encodings + 62-bit
   polynomial-hash redesign + SAT Modulo Symmetries integration**
   for K ≤ 15 SINGLE-TARGET queries. Round-5's bare-SAT recommendation
   gets refined into this composite. The hash redesign and SMS are
   both load-bearing — without them SAT doesn't reach the threshold
   to be competitive with the GPU pipeline.
2. **Partial-tree observational equivalence** integrated into the
   existing GPU pipeline. Newly identified in round 6; 2-5× pruning
   at K ≥ 15 with no architectural changes — just keying every
   subtree by canonical value during bottom-up construction.
   **Highest-ROI immediate engineering optimization.**
3. **CP-SAT (Pumpkin pure-Rust)** as a parallel prototype using the
   `Element` / `AllDifferent` / `Circuit` constraint primitives.
   Likely 5-50× faster than CNF SAT on structured-combinatorial
   parts of the encoding. K ≤ 19-21 reach.
4. **E-graph extraction with bounded treewidth** (Goharshady OOPSLA
   2024) gated on a treewidth measurement of our K=11 e-graph.
5. **e-boost** as drop-in replacement for current ILP extraction.
6. **Neural-guided e-graph extraction** (SmoothE / MCTS-GEB / LGuess)
   for K > 17. From round-5; unchanged.
7. **Searchformer-style trace distillation.** From round-5; unchanged.
8. **MITM with corrected backward operator.** Demoted from round-5
   #2; pending re-formulation per round-5 §5.3.
9. **AlphaEvolve / AlphaTensor-style RL.** Long-horizon, unchanged.

**Permanently dropped in round 6:**
- Encoding (b): discretized rational grid (Lindemann-Weierstrass)
- Encoding (c) standalone: subsumed by GPU pipeline's existing
  inline canonicalization
- Z3 direct synthesis (no exp/log in C++ plugin)
- ILP/MIP, ASP, QBF, Prolog, MaxSAT, BDD/ZDD/SDD, Datalog, FTA
  intersection: all dominated by SAT/CP/e-graph paths
- CEGAR, GP, SLS, rejection sampling: wrong-objective for exact
  match
- Differentiable AST synthesis: subsumed by SmoothE
- cvc5-Trans CAV 2024: verification, not synthesis

**Surviving with reduced priority:**
- cvc5 K=7 spike (one day budget)
- d-DNNF via `rsdd` (one week spike)
- Symmetry-quotient synthesis (speculative, PLDI 2025)

### 6.10 Concrete next steps (round 7+)

Replacing the round-5 plan:

**Highest-ROI experiment:** partial-tree observational equivalence
in the existing GPU pipeline. Engineering work bounded by the
existing `R_k` registry infrastructure. No new theoretical
question.

**SAT prototype refinements:**
1. Re-design the in-progress `sat-explore` encoding around 62-bit
   polynomial hash (not FNV-1a)
2. Wire up `card::Exactly` encoders via `rustsat 0.7`
3. Investigate SMS C++ propagator integration with the rustsat
   stack (likely requires Rust↔C++ FFI work, but well-scoped)

**Independent experiments:**
- One-day cvc5 K=7 spike
- One-week treewidth measurement on K=11 e-graph (for
  bounded-treewidth extraction viability)

**Items DROPPED from round 5's plan:**
- `narrow_one_step` Rust prototype (round 5 §5.3 already dropped)
- Encoding (b) discretized rational grid (refuted in §6.3)
- Encoding (c) as standalone (refuted in §6.4)
- z3-sys FFI work (refuted in §6.1)

### 6.11 Honest caveats and uncertainties

Round 6 was breadth-over-depth; several specific claims need
empirical confirmation:

- Polynomial-hash CNF size estimate (~170-340k clauses/node) is
  derived, not measured.
- SMS integration cost estimate (~"well-scoped C++ FFI") is
  speculation; the actual port may be substantial.
- "Partial-tree OE gives 2-5×" comes from SyGuS literature, not
  from transcendental-DSL measurements.
- Bounded-treewidth claim for our e-graph is unproven; could be
  unbounded.
- All "K ≤ X" estimates carry the standard "depends on target,
  basis, and CaDiCaL/CP-SAT/etc. version" disclaimer.

Round 6 corrected at least 5 round-5 claims (Z3 exp/log, encoding b
viability, encoding c viability, ILP-vs-SAT, CP-SAT availability).
Future rounds should expect similar correction rates until empirical
prototyping starts.

---

## 7. Round 7 — Parallel prototype execution

Four parallel work streams executed in 2026-05-22 to validate round-6
recommendations with actual code and measurements (not just literature).
Three returned negative results that close off round-6 directions; one
produced a working concrete prototype.

### 7.1 Stream A: partial-tree OE — FALSIFIED

Round 6 §6.8 item-1 promoted "partial-tree observational equivalence
in the existing GPU pipeline" as the highest-ROI immediate engineering
optimization, citing Albarghouthi FMCAD 2013 and projecting 2-5×
pruning at K ≥ 15.

**The claim was wrong.** Stream A's code reading found the pipeline
ALREADY does subtree-keyed canonical-value dedup at three levels:

1. **Per-thread structural hash-consing** via `intern_binary` /
   `intern_unary` in `crates/gpu-search/src/backend/gpu/pool_machine.cuh:101-153`
   — every intern call linear-scans the per-thread pool and returns
   the existing `Expr` if `(disc, c_1, c_2)` matches.
2. **Per-layer R_k fingerprint dedup** in
   `crates/gpu-search/src/launch_frontier.rs:1942-1971` — after all
   decompositions for layer k finish, the host parallel-sorts and
   drops duplicates by 128-bit fingerprint.
3. **Cross-layer global registry** (`index.all_fps`) at
   `launch_frontier.rs:1960-1966` — drops any new form whose
   fingerprint already exists at any earlier k.

The "2-5× pruning" number was transported from a SyGuS baseline that
does NO canonicalization at all (CVC4-SyGuS, EUSolver). Against this
project's pipeline, the equivalent dedup already exists. The only
genuine remaining OE-style win is **observational** (numeric I/O)
equivalence — which would be UNSOUND without witness recheck, and is
already tracked by the Scheme A research line in
`smaller_fingerprints.md`.

**Verdict:** drop "partial-tree OE in the GPU pipeline" from the
top-line recommendation. Round-6 §6.8 item-1 SUPERSEDED.

### 7.2 Stream B: SAT polynomial-hash K=3 prototype — WORKING

Round 6 §6.2 recommended replacing FNV-1a with a 62-bit polynomial
hash over GF(2³¹-1) to make the SAT encoding tractable. Stream B
implemented this for K=3 exp in `crates/sat-explore/`.

**Result:**

- Mersenne prime modulus M31 = 2³¹-1, distinct prime multipliers for
  left/right children (`POLY_PRIME_L=31`, `POLY_PRIME_R=37`) to make
  hash order-sensitive
- Constructor discriminants: `One=1, Var0=2, NegInf=3, EML=10, Exp=20`
- Canonicalization rule `EML(x, One) → Exp(x)` baked into the constants
  table (NOT encoded in CNF — this is OK for K=3 where only one rule
  fires; for K ≥ 5 the rules must live in CNF)
- CNF size: **37 vars, 328 clauses** (3 leaf-choice vars × 2 positions
  + 31 hash bits = 37 vars; 31 unit clauses + 31 ternary clauses × 9
  combos + 18 cardinality-lowered clauses = 328 clauses)
- Solve wall-clock: **192 µs** (CaDiCaL essentially trivially propagates)
- Test passes: SAT returns `L=Var0, R=One` as expected

**Files:** `crates/sat-explore/src/lib.rs` (polynomial hash + encoding),
`crates/sat-explore/tests/k3_exp.rs` (5 tests covering hash sanity,
canonicalization table, order-sensitivity, and the K=3 synthesis solve).
No new workspace deps; smoke tests preserved.

**Iteration finding:** the first hash attempt used symmetric `left + right`
combination and collapsed 9 (l, r) combinations to 5 distinct hashes;
the `answer_combo_hashes_are_distinct` assertion caught this. Fixed by
distinct primes.

**Verdict:** K=3 works. The encoding shape is ready for K=5/K=7 scaling;
the next concrete blocker is encoding the polynomial-hash arithmetic
(`mod (2³¹-1)`) inside CNF rather than as a case-split on pre-computed
constants — this is what round-6 §6.2 estimated at ~170-340k clauses
per node.

### 7.3 Stream C: cvc5 K=7 spike — CONFIRMED DEAD

Round 6 §6.5 budgeted a one-day cvc5 spike at K=7 ln synthesis. Stream
C executed it in `crates/cvc5-spike/`.

**Build worked** with two environment quirks documented in the crate's
`src/lib.rs`:
1. `/usr/bin/gmake` is GNU Make 4.3 on Ubuntu and can't parse the
   fifo-style jobserver string emitted by Nix's GNU Make 4.4.1.
   Workaround: symlink `gmake → $(which make)` early on PATH; unset
   `MAKEFLAGS`/`MFLAGS`/`MAKELEVEL`.
2. clang 21 treats `-Wdeprecated-literal-operator` as error; cvc5's
   bundled GMP 6.x `gmpxx.h` ships `operator"" _mpz` with a space.
   Workaround: `export CXXFLAGS="-Wno-deprecated-literal-operator
   -Wno-error=deprecated-literal-operator $CXXFLAGS"`.

**Critical API finding:** the `cvc5` Rust crate v0.4.0 exposes
`Kind::Exponential = 34` but has **NO `Logarithm` kind**. Logarithm must
be encoded as an existential: introduce fresh real `l_b`, assert
`exp(l_b) = b ∧ b > 0`.

**Verification result (the simpler question — can cvc5 PROVE the known
K=7 identity?):** with both `tlimit` and `tlimit-per` set to 60,000 ms,
cvc5 returns:

```
[verify] cvc5 returned Result(unknown (TIMEOUT)) after 60.05s
```

**cvc5 cannot decide a single known closed-form K=7 identity in 60s.**
Reproducible across runs (60.05s, 60.22s).

**Synthesis result (the harder question):** SyGuS does not return within
5 minutes; the process must be killed externally. Even if it did return,
the grammar cannot include `log` directly, so the only synthesis path
is "search trees over `{Exp, +, -, ×, x, 1}` until you find one whose
`exp` equals `x`" — a hopeless inversion problem.

**Verdict:** Both predicted failure modes (incompleteness on a known
small identity; no usable synthesis path without a `Log` primitive)
materialized on the first attempt. **The SMT path through cvc5 is
closed.** Round-6 §6.5's "drop unless empirical justification" verdict
stands — this spike IS the empirical justification.

`crates/cvc5-spike/` is preserved for archival; the verify test passes
by asserting the TIMEOUT branch was hit. SyGuS test is `#[ignore]`d.

### 7.4 Stream D: treewidth measurement on K=11 e-graph — FALSIFIED

Round 6 §6.7 promoted bounded-treewidth e-graph extraction
(Goharshady/Parreaux OOPSLA 2024) gated on a treewidth measurement.
Stream D built the measurement in `crates/treewidth-probe/`.

**What was measured:** the syntactic e-graph (after structural hash-
consing, BEFORE rewrite-rule firings) for K = 3, 5, 7, 9, 11. Each
K-EML tree was enumerated, lowered to the kernel vocabulary via
`expr_dag::kernel_syntax::search_sexp_to_kernel`, and hash-consed.
Treewidth upper bound via min-degree elimination ordering (and
min-fill for K ≤ 7).

| K | \|V\| e-classes | enodes | edges | tw upper bound (min-deg) | log₂(\|V\|) |
|---|---|---|---|---|---|
| 3 | 31 | 120 | 43 | 4 | 4.95 |
| 5 | 191 | 1,632 | 331 | 8 | 7.58 |
| 7 | 1,727 | 23,040 | 3,147 | 24 | 10.75 |
| 9 | 18,623 | 333,312 | 34,379 | 40 | 14.18 |
| 11 | **219,327** | **4,902,912** | **407,115** | **168** | 17.74 |

**Why treewidth blows up:** at K=11 there are **8 hub e-classes of
degree 15,765** each — the leaf-wrapper compositions
`{Exp, Ln} × {One, NegInf, Var0, Var1}`. These hubs cluster a huge
fraction of the graph through co-occurring children. Any tree
decomposition must distribute these consumers across bags subject to
running-intersection; the density of co-occurrence drives treewidth
into the hundreds at minimum.

**Trend:** 4, 8, 24, 40, 168 — a 4.2× jump in the last step. At K=17
this projects into the low thousands. **The constant `f(tw)` in
Goharshady/Parreaux is exponential**, so a treewidth of even ~30 at
K=17 would already be infeasible; 1000+ is dead.

**Verdict:** the bounded-treewidth e-graph extraction direction is
DEAD for EML. Round-6 §6.7 SUPERSEDED.

**Caveats** (from the stream's own write-up):
- These are HEURISTIC upper bounds, not exact treewidth.
- Min-fill (more expensive) matched min-degree exactly at K = 3, 5, 7,
  suggesting min-degree is tight on this graph family.
- The "full saturation" path degenerates (kernel-faithful rules
  cascade `Log(Exp x) = x` across many forms, collapsing everything to
  one e-class) — this confirms CLAUDE.md's note about unguarded
  `Log/Exp` cancellation and is why the per-form audit pattern
  exists in `equiv_audit.rs`.

### 7.5 Net effect on the strategy

Three of the round-6 promoted directions are dead:

- **Round-6 #2 (partial-tree OE)** → pipeline already does it
- **Round-6 #4 (bounded-treewidth e-graph extraction)** → tw far too
  high
- **Round-6 cvc5 K=7 spike** → confirmed dead

The surviving promoted directions are:

- **Round-6 #1 (SAT prototype)** → K=3 works, K ≥ 5 needs the
  polynomial-hash arithmetic encoded in CNF
- **Round-6 #3 (CP-SAT Pumpkin)** → not yet tested but still
  credible; the K=3 SAT solve is so cheap that CP-SAT's advantage is
  unmeasurable at this scale
- **Round-6 #5 (e-boost)** → still credible as drop-in for current
  ILP-based extraction; not gated by §7.4 (e-boost doesn't depend on
  treewidth)
- **Round-6 #6 (neural-guided e-graph extraction)** → unchanged
- **Round-6 #7 (Searchformer)** → unchanged
- **Round-6 #8 (MITM with corrected operator)** → still pending
- **Round-6 #9 (RL)** → long-horizon, unchanged

### 7.6 Revised top-line recommendation (round 7)

1. **SAT prototype scaling** — extend the K=3 working code in
   `crates/sat-explore/` to K=5, K=7, K=11. The crux is encoding the
   polynomial-hash arithmetic (`mod (2³¹-1)`) inside CNF rather than
   as case-splits. Estimated ~170-340k clauses per node; CaDiCaL's
   regime is K ≤ 15 single-target.
2. **SAT Modulo Symmetries integration** for the SAT prototype.
   Reduces enumeration cost on top of the encoding above. Round-6
   §6.7 promoted this; the SAT toolchain is now concrete enough that
   integration is a real engineering effort, not pure research.
3. **e-boost as drop-in for ILP-based extraction**. Doesn't depend on
   the now-falsified bounded-treewidth claim; the 19% over SmoothE /
   558× over plain ILP wins still apply.
4. **Neural-guided e-graph extraction** (SmoothE / MCTS-GEB / LGuess).
   Unchanged from round 5.
5. **Searchformer-style search-trace distillation.** Unchanged.
6. **MITM with corrected backward operator.** Still pending.
7. **AlphaEvolve / AlphaTensor-style RL.** Long-horizon.

**Permanently dropped (round-7 additions):**
- Partial-tree OE in the GPU pipeline — already done
- Bounded-treewidth e-graph extraction — tw too high
- cvc5 / SMT direct synthesis — confirmed dead by spike

Plus all earlier-round drops (encoding b, encoding c standalone,
Z3-direct, ILP/MIP/ASP/QBF/Prolog/MaxSAT/BDD/ZDD/SDD/Datalog/FTA/CEGAR/
GP/SLS/rejection-sampling/differentiable AST/cvc5-Trans, FunSearch,
symbolic regression, tower-depth and all 10 surveyed lower-bound
invariants, pure MITM-by-narrowing).

### 7.7 Concrete next steps (round 8+)

1. **Extend the SAT prototype to K=5.** Three changes needed in
   `crates/sat-explore/`:
   - Encode the polynomial-hash arithmetic in CNF (multiplications
     `mod (2³¹-1)` via shift-and-add, additions `mod (2³¹-1)` via
     31-bit adders with wrap-around handling).
   - Express the tree-topology choice (left/right subtree assignment)
     as choice variables, not hardcoded as in K=3.
   - Express the kernel-faithful canonicalization rules (the K=5-
     reachable ones — `EML(x, One) → Exp(x)`, `EML(NegInf, x) → -Ln(x)`,
     `EML(x, NegInf) → Undef`, etc.) as conditional implications.

2. **e-boost integration spike.** Take the existing ILP-based extraction
   in our pipeline and swap in the e-boost algorithm. Compare wall-clock
   and extracted minimum-cost term against the current implementation.

3. **Pumpkin CP-SAT spike at K=5.** Once the K=5 SAT encoding is
   in `sat-explore`, port the same constraints to Pumpkin's CP
   formulation and compare. If Pumpkin matches CaDiCaL within 5×, the
   Element/AllDifferent ergonomics aren't worth the extra dependency;
   if Pumpkin beats CaDiCaL by 10×+, escalate.

### 7.8 Honest caveats from round 7

- **Stream A's verdict is strong**: code citations, three distinct
  dedup levels, no ambiguity.
- **Stream B's K=3 result is convincing for the smallest case but**
  doesn't yet tell us anything about K ≥ 5 where the CNF
  arithmetic encoding becomes load-bearing.
- **Stream C's cvc5 result is strong**: cvc5's missing `Logarithm`
  kind is a primary-source finding, not a guess. The 60s timeout on
  verification of a known identity is reproducible.
- **Stream D's treewidth result has documented caveats**: heuristic
  upper bound (not exact), min-fill skipped at K ≥ 9 due to O(|V|³)
  cost. The trend (4, 8, 24, 40, 168) is strong enough that smarter
  elimination orderings wouldn't change the verdict — the hub
  structure is fundamental.

Round 7 corrected three round-6 directions; this is the highest
correction rate yet. The strategy is converging: SAT-based exact
synthesis at K ≤ 15 with the polynomial-hash + SMS encoding is the
load-bearing recommendation, and neural-guided e-graph extraction
remains the K > 17 path.

---

## 8. Round 8 — Deeper parallel investigation

Six parallel streams: SAT K=5 implementation + 5 deep-research streams.
Three streams produced major *negative* findings that close off prior
round promotions; one produced concrete K=5 progress; one reframed the
K~100 ambition honestly.

### 8.1 SAT K=5 prototype — WORKING

Implementation in `crates/sat-explore/src/k5.rs` + `tests/k5_neg.rs`.

**Encoding choice.** Subagent chose Option 1 (case-split on pre-
computed constants) over Option 2 (CNF arithmetic) despite round-6
§6.2 recommending Option 2. The argument: "canonicalization is
pattern-matching on the tree shape, not on the hash bits. The
'polynomial-hash arithmetic in CNF' route does not eliminate the
precomputed table for the leaves and does not address rule
application (which is an AST-level decision before any hash is
computed). The honest dividing line between Option 1 and Option 2 is
when the shared arithmetic circuit pays off — that's the K≥15 regime,
not K=5 with 54 candidates."

**Numbers.**
- Variables: 41 (1 shape, 9 leaf-choice with `Exactly(1)`, 31 tree-hash)
- Clauses: **1,732** (3 cardinality constraints + 31 unit + 54 × 31 implications)
- Solve wall-clock: **364 µs for neg, 1.08 ms for recip** (~5× K=3)
- 6 tests pass

**Canonicalization rules encoded.** 14 rules cited with file:line from
`crates/gpu-search/src/theory/common/standard_rules.cuh`:
LnOne (543), LnExp (514), LnNegInf (529), LnZero (550), LnUndef (522),
ExpNegInf (584), ExpLn (569), ExpZero (598), ExpUndef (577),
SubXZero (300), SubSelf (279), SubZeroLn (340),
SubUndefPropagation (245), RecipRecip (609). Plus EML expansion
from `crates/dag/src/basis_registry.rs:13`.

**Canonical collapse ratio.** 54 trees → 31 distinct canonical hashes
(~58% collapse). The test
`k5_canonical_table_collapses_redundant_assignments` verifies this
empirically.

**Critical insight for K ≥ 7 design.**
> Case-split scales with the number of *distinct canonical forms*,
> not the number of trees. K=5 enumerates 54 trees but only 31
> distinct hashes. If this collapse ratio (~58%) holds at K=7
> (~400 trees → ~250 distinct), we're well within Option-1 range.
> Option 1 stays viable up to **K=11 at worst, possibly K=13**;
> Option 2 (CNF arithmetic) doesn't pay off until K ≥ 15.

**Files:** `crates/sat-explore/src/k5.rs` (~310 LOC), `tests/k5_neg.rs`
(~160 LOC, 6 tests). One-line addition to `lib.rs`: `pub mod k5;`.

### 8.2 Verification of round-7 negatives: ALL HOLD

#### §7.1 partial-tree OE — CONFIRMED FALSIFIED

Code re-read confirmed three-level subtree dedup:
- `pool_machine.cuh:101-153` — per-thread structural intern (linear-
  scan returns existing `Expr` on `Node{disc,c1,c2}` match)
- `launch_frontier.rs:1942-1971` — per-layer parallel-sort + dedup by
  128-bit fingerprint
- `launch_frontier.rs:1960-1966` — cross-layer global registry drop
- `kernel_pilot_fingerprint.cuh:170-215` — FNV-1a with commutative
  child sort over the *post-canonicalization* kernel form

Three sub-directions round 7 didn't consider:
1. **Migrate selected kernel-approximate rules into kernel-faithful**
   (e.g., `Log(Exp x) → x` under runtime `principal-strip` guard).
   Would strictly strengthen post-rewrite dedup without changing
   pipeline shape.
2. **Tier-2 OE leaf-sweep**: `intern_unary` doesn't recurse on its
   own; add a sweep-canonicalize pass at end of
   `frontier_join_kernel_impl`. Worth measuring.
3. **Cost-aware survivor pick**: current dedup keeps "first by sort
   order"; cost-aware would change witness sizes downstream.

None of these is the round-6 partial-tree OE claim; that direction
remains dropped.

#### §7.3 cvc5 — CONFIRMED DEAD with one important caveat

The 60-second TIMEOUT on a known-true K=7 identity is reproducible.
But the round-7 spike used default cvc5 options (`set_logic("ALL")`)
and did not exercise `--nl-ext-tplanes`, `--nl-ext`, `--nl-rlv`,
`--cegqi`, `--full-saturate-quant`, or related transcendental-
machinery levers. **A ~30-minute re-test with all flags is cheap.**

The Rust `cvc5` v0.4.0 binding lacks `Kind::Logarithm`; the underlying
cvc5 SMT-LIB language *does* have `ln` (since cvc5 1.1+). A patched
binding could expose it (2-3 days work).

**dReal4 is a round-7-missed alternative.** Per Cimatti et al. CADE
2013, dReal4 is purpose-built for nonlinear-transcendental decision
problems via δ-decidability and interval propagation. Rust binding
exists: `dreal4-sys` crate (last published 2023). Estimated spike cost:
**1 day**. Round-7 stream C didn't try this.

> **SUPERSEDED 2026-05-22 (round-8 dReal4 spike, ABORTED).**
> The `dreal4-sys` claim was wrong. crates.io reports `crate
> "dreal4-sys" does not exist`; `q=dreal` returns only unrelated
> crates (`ode-rs`, `azure_mixedreality_*`); GitHub
> `dreal language:Rust` returns 0 results. There is no Rust
> binding to dReal at all. Additionally, dReal4's last release
> (4.21.06.2, June 2021) ships only an amd64 `.deb`, and this
> host is aarch64-linux. Building from source is blocked by IBEX
> (the mandatory interval-propagation backend) being absent from
> nixpkgs on aarch64-linux. The spike was aborted with three
> independent stop conditions tripped (`dreal4-sys` doesn't
> exist; no system `dreal`; > 2 h of environment work required).
> See `crates/dreal4-spike/src/lib.rs` for the full diagnostic
> chain. The substantive question "does dReal4 verify the K=7 ln
> identity in < 60 s?" is **still open** and worth re-opening on
> an amd64 Linux host or once IBEX lands in nixpkgs.

#### §7.4 bounded-treewidth — CONFIRMED FALSIFIED qualitatively

Code re-read confirmed methodology. Min-degree at K=11 = 168, super-
linear trend (4 → 8 → 24 → 40 → 168).

Three cheap sub-experiments round 7 didn't run:
1. **Min-fill at K=9** (~6×10¹² ops, ~hours). Round 7 skipped due to
   O(|V|³); now feasible to run. Would tell us if min-degree is loose.
2. **Per-target induced-subgraph treewidth.** Goharshady/Parreaux
   only needs tw of the subgraph reachable from the target e-class.
   The probe measured entire-e-graph tw; per-target could be
   substantially lower for non-trivial targets.
3. **Partial-saturation tw**: run only Phase-1 analysis rules (which
   don't add new e-nodes), measure tw of the result. Hubs might
   collapse without the e-graph degenerating to one class.

These are documented as low-cost follow-ups, but the overall verdict
("bounded-treewidth direction dead for K → 17+") survives — even a 5×
tightening of the bound at K=11 doesn't make K=17 viable.

### 8.3 SAT Modulo Symmetries (SMS) — DROPPED

Round 6/7 promoted SMS as "GENUINELY NEW AND HIGHEST PAYOFF." Round 8
stream C corrected this:

**EML is not commutative.** `EML(x, y) ≠ EML(y, x)`. So no Catalan-tree
shape symmetry. The only real symmetry group is **leaf relabeling for
`(Var0, Var1)`-symmetric targets** (`add`, `mul`). Of the 8 anchor
targets in CLAUDE.md, only `add` and `mul` are symmetric. The orbit
size is 2.

**SMS's 10⁹-graph speedup is on adjacency matrices with `S_n` orbit
of size `n!`**. Our orbit size is 2. The TOCL 2024 numbers don't
transfer.

**The equivalent constraint is one static lex-ordering clause:**
`pos(first Var0) < pos(first Var1)` for symmetric targets only.

Integration cost (per the deep dive):
- C++ FFI: 2-3 weeks (requires vendoring `cadical_sms` + propagator)
- Subprocess: ms-scale overhead per solve; only viable at K ≥ 11
- Rust port: 4-8 weeks (`rustsat-cadical`'s high-level API does not
  expose IPASIR-UP propagators; lower-level Rust CaDiCaL bindings exist)

**Verdict: drop SMS. Add a single static `pos(Var0) < pos(Var1)`
ordering clause for symmetric targets in the existing SAT prototype.**

### 8.4 e-boost — REFRAMED, smaller spike

Round-7 §6.7 said "e-boost as drop-in replacement for current ILP-
based extraction." This was wrong on the premise: **we don't have ILP-
based extraction.** Our pipeline uses egglog's built-in greedy `(extract)`
which is tree-based, not DAG-cost-based.

What e-boost beats: ILP-class DAG-cost extraction on hardware
synthesis benchmarks (~10⁴-10⁶ e-nodes). Our `equiv_audit.rs`
operates on layers of ≤ 10k forms with tree-cost extraction. **The
558× over ILP and 19% over SmoothE don't apply to our pipeline.**

Integration is friendly: e-boost's Rust binary `extraction_tool`
consumes `egraph_serialize::EGraph` JSON, which `egglog` already
emits via `serialize.rs:6-49`.

**The only real motivation** for adopting e-boost is if we switch the
audit oracle from "cheapest tree" to "cheapest DAG with sharing" —
a modeling decision that hasn't been made.

**Reframed: 1-day measurement spike.**
1. Add `--dump-egraph <file.json>` to `tree-search equiv-audit` (few
   hours; lands `egraph_serialize` infrastructure)
2. Run e-boost heuristic-only extractor on a K=11 audit e-graph
3. Compare canonical-representative count + audit-miss count vs
   current `(extract)` output
4. If results differ meaningfully, escalate; if not, drop

#### MEASURED — 2026-05-23, x86_64-linux

**Result: NEGATIVE for our use case. Drop.**

Infrastructure landed in `crates/eboost-spike/`:

- `expr_dag::egglog_runner` split into `saturate_kernel` /
  `extract_candidate` / `reduce_kernel` (the public split is the
  hook callers need to inspect a saturated e-graph without re-doing
  rule loading and saturation).
- Three new binaries: `dump_kernel_egraph` (read a kernel-vocabulary
  s-expression from stdin, saturate, dump as `egraph_serialize` JSON
  — `root_eclasses` is populated from the `$candidate` let binding
  via `EGraph::lookup_function`), `to_eboost_format` (rewrite the
  upstream JSON into the fork format e-boost actually consumes), and
  `compare_extraction` (load a JSON e-graph + a `<class>\t<node>`
  candidate-mapping file and report per-e-class agreement plus tree-
  and DAG-cost deltas against a local egglog-style tree-cost
  baseline).
- The `EGRAPH_DUMP_PATH` env-var hook lives in this crate (not in
  `expr-dag`) so the `dag` crate doesn't need a `serde_json` runtime
  dependency; `egglog`'s `serde` feature is enabled via the spike's
  workspace-feature unification.

**Critical infrastructure finding: e-boost forks `egraph-serialize`
incompatibly.** Upstream `egraph-serialize` v0.3.0 uses opaque
`String` IDs (`ClassId(String)`, `NodeId(String)`) and `Node.children:
Vec<NodeId>` (specific child e-node identities). E-boost's vendored
fork at `e-boost/egraph-serialize/` uses numeric IDs (`ClassId(u32)`,
`NodeId([u32; 2])` rendered as `"a.b"`) **and** `Node.children:
Vec<ClassId>` (child *class* identities, losing which specific child
e-node was the inflow). The `to_eboost_format` binary bridges the gap
losslessly enough that e-boost's heuristic runs to completion.

**Comparison on 5 saturated audit e-graphs** (`include_approximate =
true`, the `equiv-audit` config), all with the canonical reductions.csv
sexp as input, e-boost's `faster-greedy-dag-mt1` extractor vs egglog
`(extract)`:

| Target | K | nodes | classes | egglog choice          | e-boost choice         | tree-cost (egglog / e-boost) | per-class agreement on rooted path |
|--------|---|-------|---------|------------------------|------------------------|------------------------------|------------------------------------|
| ln     | 7 | 34    | 30      | `(Ln Var0)`            | `(Ln Var0)`            | 2 / 2                        | 2/2                                |
| neg    | 5 | 39    | 33      | `(Sub Rat(0/1) Var0)`  | `(Sub Rat(0/1) Var0)`  | 4 / 4                        | 4/4                                |
| sub    | 11| 49    | 42      | `(Sub Var0 Var1)`      | `(Sub Var0 Var1)`      | 3 / 3                        | 3/3                                |
| add    | 15| 71    | 58      | `(Add Var0 Var1)`      | `(Add Var0 Var1)`      | 3 / 3                        | 3/3                                |
| mul    | 17| 108   | 82      | `(Mul Var0 Var1)`      | `(Mul Var0 Var1)`      | 3 / 3                        | 3/3                                |

Zero differing rooted choices on any case. Tree- and DAG-costs
identical. Per-class agreement is 100% on the rooted reachable set;
e-boost is a rooted extractor (it produces choices only for classes
reachable from `root_eclasses`), so the unrooted "baseline-only"
column in `compare_extraction` (28/29/39/55/79 unreached classes
across the five graphs) is an extractor-policy difference, not a
quality difference.

**Why the absence of differences is the expected result, not a bug.**
At audit-graph scale (≤ 108 nodes, ≤ 82 classes) the saturated
e-graph has only one or two non-trivial e-classes — the rest are
analysis relations (`is-Exp`, `finite-kind`, ...), primitives, and
single-node singletons. There's no extraction problem for a
DAG-aware extractor to outperform tree-cost greedy on. e-boost's
published `558× over ILP / 19% over SmoothE` wins are on hardware-
synthesis benchmarks with ~10⁴–10⁶ e-nodes and rich subterm
sharing, neither of which the EML audit oracle produces.

**Implications:**

- §6.7 round-7 recommendation #5 (e-boost as drop-in for ILP
  extraction) is `SUPERSEDED — measured no-op on audit-scale
  e-graphs`. We don't have ILP extraction, and at our scale we
  don't need one.
- Re-open only if the audit oracle ever switches from "cheapest
  tree" to "cheapest DAG with sharing" *and* the saturated graphs
  grow ≥ two orders of magnitude. The infrastructure (`saturate_kernel`
  split + dump binaries) is reusable for any future extraction-
  comparison spike.
- The bridge code in `to_eboost_format` is preserved for anyone who
  needs to feed a fork-format consumer; document the fork
  incompatibility in any future write-up of `egraph_serialize`
  ecosystem maturity.

Reproduction: build with `nix develop --command cargo build
-p eboost-spike --bins`. Build e-boost itself with `nix develop
/home/connorbaker/Packages/eml-temp --command cargo build --release`
from `/tmp/e-boost`. Then for each target:

```
echo '<reductions.csv sexp>' | \
    target/debug/dump_kernel_egraph --basis eml --search-syntax \
        --approximate --out /tmp/<name>.json
target/debug/to_eboost_format --in /tmp/<name>.json --out /tmp/<name>_eboost.json
(cd /tmp/e-boost && /tmp/e-boost/target/release/extraction_tool \
    --pre 2 --extractor faster-greedy-dag-mt1 --solver cpsat /tmp/<name>_eboost.json)
target/debug/compare_extraction --egraph /tmp/<name>.json \
    --candidate-mapping <choices.tsv> --root <root_class_id>
```

The MST-to-tsv conversion uses `extract_from_mst.py` in
`/tmp/eboost_spike/`.

### 8.5 Neural-guided e-graph extraction + Searchformer — ALL DROPPED

Round-5 §5.8 promoted SmoothE / MCTS-GEB / LGuess / Guided Equality
Saturation / Searchformer. Round-8 stream D drilled into each and
found all five DROPPED for the same underlying reason:

> The K-minimal synthesis problem has unique-by-fingerprint canonical
> forms, a trivially-cheap cost (integer tree size), and target-
> independent frontier layers built by an exhaustive GPU kernel —
> none of which match the assumptions of e-graph extraction tools
> (which presume nontrivial cost over equivalence-class members),
> e-graph construction guides (which presume intractable saturation
> we don't have), or search-trace transformers (which presume a per-
> target search frontier we don't construct).

Per-technique:
- **SmoothE (ASPLOS 2025)** — solves cost-driven extraction; we have
  trivial cost. Largest reported benchmark 4.2×10⁵ e-nodes vs our
  |R_17|=9.14×10⁷. CC BY-NC license on code.
- **MCTS-GEB (EuroMLSys 2023)** — chooses next rewrite rule; we don't
  have a saturation tractability bottleneck. Original repo not
  publicly available.
- **LGuess (EGRAPHS 2025)** — LLM-driven; polynomial factorization
  works because GPT-4o saw factorizations during pretraining. EML
  isn't in any pretraining corpus. Cost: hundreds-thousands of dollars
  per target.
- **Guided Equality Saturation (POPL 2024)** — human-driven sketches.
  Not ML-based; not automatable; not applicable.
- **Searchformer (arXiv:2402.14083)** — Five independent failure modes:
  no natural search trace, fingerprints unusable as neural input,
  target-independent frontier layers, OOD degradation in their own
  paper, inference cost incompatible with GPU enumeration throughput.
  CC BY-NC license. Repo archived.

**Verdict: the entire "neural-guided extraction" direction is
overrated for OUR specific problem.** Useful in datapath synthesis
and Herbie-style optimization where extraction is the hard problem
under nonlinear cost; not applicable here.

### 8.6 K~100 ambition — RENEGOTIATE

Round-8 stream E investigated three candidate paths to K~100 (MITM
with learned predecessor, restricted-target enumeration, Stachowiak
algebraic structure) and concluded:

**None gives a credible path to K~100.**

- **(A) Learned-predecessor MITM**: closest published precedent is
  Lample/Charton ICLR 2020 (Deep Learning for Symbolic Mathematics).
  Realistic ceiling K=25-35, not K=100. No published example of
  learning the inverse of an unbounded-branching rewrite rule.
- **(B) Restricted-target enumeration**: **largely already done** —
  `bases/eml/reductions.csv` has 10 entries; `target_registry.rs`
  has 11. Extending to 30-40 standard scientific functions is
  achievable. This trades K-bound generality for target generality.
- **(C) Stachowiak abelian-group structure**: existence-of-
  decomposition, not length bound. Like the free group on n
  generators — structure without compression.

**Honest reframing of the ambition:**

> The K~100 target as originally stated appears to have been set
> without a falsifiable path. The right move is to **renegotiate the
> ambition** — "K~25 for arbitrary, K-minimum for the 40-function
> catalog, with documented monodromy-solvability ceiling" is a
> defensible, achievable position. The alternative — promising K~100
> — will fail.

**Recommended action:**
1. **Accept K ≤ 25-30 as the engineering ceiling** for arbitrary-
   target synthesis
2. **Ship restricted-target enumeration (B) as the production answer**
   for the 30-40 standard scientific functions
3. **Pursue (A) as a research project** scoped to K=25-35 on novel
   targets via learned bidirectional search
4. **Park (C)** unless Stachowiak confirms a length-bound theorem

### 8.7 Latest 2025-26 papers worth tracking

Round-8 stream F surveyed SAT 2025, CAV 2025, OOPSLA 2025, PLDI 2025,
POPL 2026, NeurIPS 2024, ICLR 2025, TACAS 2025, CADE 2025, CP 2025,
EGRAPHS 2025, AAAI 2025, IJCAI 2025, and recent arXiv.

**Concrete tracking list for round 9+:**

1. **Oatlog** (EGRAPHS 2025, Gustafsson et al.) — AOT-compiled egglog
   theories to Rust via procmacro using semi-naive evaluation.
   "Significantly outperforms egglog." Same direction as our generated
   kernel rules. Source: `github.com/oatlog/oatlog`. **Benchmark
   against our impl.** **PROMOTED TO PRIMARY in round 9** — see
   §9.6 below for the deep-read findings and §Top-line recommendation
   item 2.
2. **arXiv 2504.18943** (Berger/Fijalkow/Valizadeh, April 2025) —
   *GPU accelerated program synthesis: Enumerate semantics, not
   syntax!* Closest external analog to our project. Boolean traces,
   not transcendental, but the data-movement-reduction trick may
   transfer.
3. **arXiv 2511.02491** (Meyer-Tepe, Nov 2025) — *Oriented Metrics
   for Bottom-Up Enumerative Synthesis*. Factorization-by-equivalence
   in their oriented-metric framework is a natural generalization of
   our `kernel-faithful` dedup. Order-of-magnitude speedups reported
   on string + bitvector domains.
4. **IJCAI 2025 #999** — *Bidirectional Search while Ensuring Meet-In-
   The-Middle via Effective and Efficient-to-Compute Termination
   Conditions*. Tightens MM termination preserving MMP and optimality.
   Relevant if we revive MITM.
5. **arXiv 2504.14340** (Zucker, April 2025) — *Omelets Need Onions:
   E-graphs Modulo Theories via Bottom-Up E-Matching*. Could replace
   `principal-strip` push/pop workarounds with semantic e-ids.
6. **POPL 2026 AMaze** (Ye-Ji-Xiong-Zhang) — *Accelerating Syntax-
   Guided Program Synthesis by Optimizing Domain-Specific Languages*.
   Iteratively refines DSL by feature-component correlation with
   synthesis time. Could inform `basis-explore` candidate selection.

**Honest gaps:** SAT 2025, CAV 2025, TACAS 2025, CADE 2025 proceedings
weren't exhaustively walked. Stream F surfaced one CPP'26 follow-up on
incremental linearization formalization (proof engineering, not
synthesis).

### 8.8 Reverse equality saturation as synthesis primitive — 2-3 day spike

Round-8 stream G investigated using the existing audit pipeline
infrastructure (`equiv_audit.rs`, `egglog_runner.rs`) as a synthesis
primitive by adding reverse rewrite rules.

**Reusing the existing pipeline as-is doesn't work.** The audit
extracts cheapest *kernel-vocabulary* term, not cheapest *EML tree*.
EML has no constructor in the kernel vocabulary — it was expanded to
`Sub(Exp _, Ln _)` before injection.

**The right setup requires ~80 lines of new preamble code:**
- Add `(EML Expr Expr)` constructor with `:cost 1`
- Mark all kernel constructors with `:cost 0 :unextractable`
- Faithful fold: `(rewrite (Sub (Exp ?x) (Ln ?y)) (EML ?x ?y))`
- Small set of inverse rules (not full reversal — would blow up):
  `?x → (Ln (Exp ?x))`, `?x → (Exp (Ln ?x))`,
  `(Ln (Mul ?a (Recip ?b))) → (Sub (Ln ?a) (Ln ?b))`

**Expected outcome**: budgeted reverse saturation finds K ≤ 9-11
forms at 10⁶ node budget; exponential cliff beyond. The value is a
**calibration curve K*(B)** for what reverse saturation can reach at
budget B. Cheap to obtain (2-3 day spike); not worth promoting above
current top recommendations.

#### MEASURED — 2026-05-23, aarch64-linux

**Result: partial confirmation; cliff one rung earlier than projected.**
Spike lives in `crates/eqsat-synth-spike/` (lib + `eqsat-synth-calibrate`
binary).

The original §8.8 design (three inverses: `?x → Ln(Exp(?x))`,
`?x → Exp(Ln(?x))`, `(Ln (Mul ?a (Recip ?b))) → (Sub (Ln ?a) (Ln ?b))`)
is **insufficient on its own** — those rules don't introduce `Sub`,
which the EML fold pattern needs as the outermost constructor. They
needed augmenting with three additional sound inverses to unlock
K=3/K=5 (`rev_sub_x_zero_from_exp`, `rev_ln_one`, `rev_exp_neginf`),
plus one to unlock K=7 (`rev_sub_x_sub_x_y_for_ln`).

| Target | K-ref | Min B that succeeds | E-graph size at success | Wall time at success |
|--------|-------|---------------------|-------------------------|----------------------|
| exp    | 3     | 1,000               | 16 tuples               | 10 ms                |
| neg    | 5     | 1,000               | 2,209 tuples            | 20 ms                |
| ln     | 7     | 5,000               | 38 tuples               | 5 ms                 |
| sub    | 11    | FAILS at 1,000,000  | 58 tuples (plateau)     | 6 ms                 |

K=3, K=5, K=7 each match the `bases/eml/reductions.csv` reference EML
form exactly (modulo `(One)` ↔ `(Rat (bigrat 1 1))` syntactic
conversion). **K=11 plateaus at 58 tuples after 7 iterations** — not
budget exhaustion. The fold rule needs `Sub(Exp(?a), Ln(?b))`, which
requires both an Exp-headed LHS and a Ln-headed RHS simultaneously in
one Sub. With `Var0` and `Var1` as bare leaves, the gated reverse
rules don't generate the cross-product "wrap Var0 with Exp" × "wrap
Var1 with Ln" × "merge into Sub". The general inverse `?x → Sub(?x, 0)`
on *any* `?x` would unlock it at the cost of unbounded e-graph growth
— at which point the technique reverts to branch-and-prune SyGuS,
not calibrated reverse saturation.

**Two engineering findings worth recording for any future egglog work:**
- **Empty-LHS rule pattern `(rule () (...))` panics egglog's scheduler**
  (divide by zero in `scheduler.rs:76`). Workaround: gate on a
  known-existing e-class (e.g., `(= z (Rat 0/1))`). Worth an upstream
  bug report.
- **The `:cost N :unextractable` combination at the variant level
  fails to parse.** Egglog's variant parser accepts only one of
  `:cost` or `:unextractable`. Workaround: mark leaves bare-cost
  (default 0) and only mark *composite* constructors `:unextractable`.
  This means extraction returns a bare leaf rather than `EXTRACT_FAILED`
  on degenerate inputs — acceptable here.

**Implications:**

- §8.8's projection "K ≤ 9-11 at 10⁶ budget; cliff beyond" stands
  `SUPERSEDED — partial: K≤7 reachable at <10⁴ tuples, K=11 fails
  at 10⁶ tuples not because of budget but because of structural
  insufficiency of the rule set`. Magnitude wrong but direction right.
- §8.10's "don't promote above SAT/CP-SAT/e-boost" stance is
  confirmed: the K≤7 reach is genuine but covered by the existing
  GPU pipeline; K=11+ is where the technique would add value, and
  that's exactly where it fails.
- Reusable artifacts: the `BoundedScheduler`, `HasFp` propagation
  analysis, and reverse-rule gating pattern in
  `crates/eqsat-synth-spike/src/lib.rs` are templates for any future
  reverse-rule experiment.

### 8.9 Revised top-line recommendation (round 8)

The strategy has converged substantially. From the round-7 list:

1. **SAT prototype scaling — KEEP and PROGRESSED.** K=3 works,
   K=5 works (round 8 §8.1). Next: K=7 via the same case-split
   pattern (Option 1) given the canonical-collapse-ratio finding.
   K ≤ 11 is realistically reachable; K ≥ 15 needs CNF arithmetic
   (Option 2).
2. **e-boost — REFRAMED to 1-day measurement spike** (§8.4). Land
   `egraph_serialize` JSON dump first; compare e-boost heuristic vs
   `(extract)`.
3. **CP-SAT via Pumpkin — KEEP** (parallel prototype, not yet run).
4. **Neural-guided e-graph extraction — DROPPED** (§8.5).
5. **Searchformer — DROPPED** (§8.5).
6. **MITM with corrected operator — DEMOTED FURTHER** (§8.6 round-8
   analysis: realistic K=25-35, not K=100). Watch IJCAI 2025 #999.
7. **AlphaEvolve / AlphaTensor-style RL — KEEP as long-horizon hedge.**

**Newly added in round 8:**
- **dReal4 SMT spike** (1 day) — round-7-missed transcendental SMT
  path with Rust bindings
- **Reverse equality saturation calibration spike** (2-3 days, §8.8)
- **Restricted-target enumeration extension** to 30-40 standard
  functions — the K~100 ambition's honest answer per §8.6

**Permanently dropped in round 8:**
- SAT Modulo Symmetries (orbit size at most 2 for EML targets)
- All 5 neural-guided e-graph extraction techniques (problem-shape
  mismatch)
- Searchformer (5 independent failure modes)

### 8.10 Net effect

Round 8's biggest finding is **subtractive**: the strategy has shed
SMS, all 5 ML-extraction techniques, the partial-tree OE optimization,
and the K~100 ambition (renegotiated). What remains is a tight set:

- **SAT prototype** (working, scaling to K=11 plausibly)
- **dReal4** (1-day spike on transcendental SMT)
- **e-boost** (1-day spike on extraction)
- **CP-SAT Pumpkin** (parallel prototype)
- **Reverse equality saturation** (2-3 day calibration)
- **Restricted-target enumeration** (production answer for catalog)

Plus 6 papers from 2025-26 to track.

The "ambition" reframing is the most important non-technical finding:
K~100 was set without a falsifiable path; round 8 makes that explicit
and proposes "K ≤ 25-30 arbitrary + K-minimum 30-40 catalog" as the
defensible target.

---

## 9. Round 9 — Parallel spikes + round-9 research (6 streams)

**Date:** 2026-05-23. Six streams dispatched in parallel:

- **A:** SAT K=7 implementation (extending `crates/sat-explore`)
- **B:** e-boost spike + `egraph_serialize` JSON dump (per §8.4)
- **C:** Pumpkin CP-SAT at K=5 (per §8.9 #3)
- **D:** dReal4 K=7 ln verification spike (per §8.9 new-item)
- **E:** Reverse equality saturation calibration (per §8.8)
- **F:** Round-9 deep-read research (Oatlog, arXiv 2504.18943,
  IJCAI 2025 #999, restricted-target catalog plan)

Round 9 is **subtractive in 4 of 6 streams** and **promotes 1
direction to primary**. The net effect on the strategy is the
tightest convergence so far: SAT scaling proven through K=7 with no
new rules; Oatlog promoted to primary on per-form audit cost; e-boost,
Pumpkin (at K=5), dReal4, MEET, GPU semantic enumeration, and reverse
saturation (at K=11) all dropped.

### 9.1 Stream A: SAT K=7 ln — WORKS, zero new rules needed

#### Follow-up: K=9 enumeration — WORKS, no new rules — 2026-05-23

After round-9 §9.1 landed, the same forward-compatible k5 rule set
was tested at K=9 by adding `crates/sat-explore/src/k9.rs` (~330 LoC)
+ `tests/k9_enumeration.rs` (5 tests). The k9 module enumerates the
14 Catalan shapes for 4 internal EML nodes and reuses `k5::canonical_eml`
verbatim. No rule changes; `lib.rs` gained one `pub mod k9;` line.

**CNF stats:**

| Metric | K=3 | K=5 | K=7 | K=9 |
|---|---|---|---|---|
| Variables | 37 | 41 | 48 | **60** |
| Clauses | 328 | 1732 | 12,641 | **105,602** |
| Cardinality `Exactly(1)` | 2 | 3 | 5 | **6** |

**Solve wall-clock** (release, this aarch64-linux host):

| Test | Wall-clock |
|---|---|
| K=3 exp | 116 µs |
| K=5 neg | 357 µs |
| K=5 recip | 1.14 ms |
| K=7 ln | 4.5 ms |
| **K=9 SAT (3 sample probes)** | **43-55 ms** |
| **K=9 UNSAT** | **43 ms** |

About 10× slower than K=7 — well under the predicted 50 ms target,
and the clause-count growth (8.4× K=7→K=9) maps closely to the
candidate-count growth (3402/405 = 8.4×).

**Canonical-collapse ratio: 36.1%.** 3402 K=9 trees collapse to 1227
distinct canonical hashes — inside the [20%, 80%] sanity window, but
**lower than K=7's 44.7%**. The collapse is more aggressive at K=9
because the deeper tree gives more opportunities for the Sub/Ln/Exp
rules to fire. Trend: K=7 → K=9 retention drops 8.6 percentage points
(~19% relative decrease). Extrapolating naively, K=11 retention would
land around 27-30%.

**`Ln(Var0)` is NOT in R_9.** The K=7 canonical form `Ln(Var0)` does
not appear in the K=9 canonical-hash set. This is the first concrete
demonstration of R_k non-monotonicity in this prototype: a canonical
form reachable at K=7 may be unreachable at K=9 (and vice versa).
This matters for SAT scaling — we cannot use "K=k SAT inherits K=k-2
solutions as padding" as a shortcut. Each K-layer must be solved on
its own canonical-hash set.

**Implications confirmed:**

- The "zero new rules" pattern from K=7 continues at K=9. k5's rule
  set is provably saturated for 2-level local patterns at K ≤ 9.
- The case-split encoding scales linearly in candidate count
  (8.4× clauses for 8.4× candidates), as theory predicts.
- CaDiCaL wall-clock scales ~10× per K-step in this regime, **better
  than the candidate-count growth.** The solver finds the right
  shape × leaves combination faster than the linear extrapolation
  suggests, presumably via early propagation on the leaf cardinality
  constraints.

**Forward look to K=11:**

- 42 Catalan shapes × 3^6 leaves = 30,618 candidates → ~950k clauses
  with current 3-leaf alphabet. Still tractable for CaDiCaL.
- But **K=11 sub (the K-resolved target in `reductions.csv`) uses
  TWO variables (`Var0`, `Var1`).** Current `LeafKind` enum has only
  one variable — extending to `{One, Var0, Var1, NegInf}` multiplies
  the K=11 candidate count to 42 × 4^6 = 172,032 (5.3M clauses).
- Either approach is still within CaDiCaL's comfort zone, but the
  refactor cascades: k3/k5/k7/k9 all need re-enumeration over the
  4-leaf alphabet (or LeafKind needs to be parametrized by K-layer
  alphabet size, which is cleaner).

#### Follow-up: K=11 sub — WORKS in 5.7 s — 2026-05-23

After the K=9 follow-up landed, K=11 was implemented in
`crates/sat-explore/src/k11.rs` (~280 LoC) + `tests/k11_sub.rs` (4
tests). Three structural extensions were needed beyond k9:

1. **`LeafKind` gained `Var1`** (with `DISC_VAR1 = 4`) and a new
   `LeafKind::ALL_WITH_VAR1` constant. k3/k5/k7/k9 continue to use
   the 3-element `LeafKind::ALL`; k11+ uses the 4-element variant.
   `Canon` also gained a `Var1` arm (with the matching `hash()` /
   `leaf_canon()` updates). Zero canonicalization-rule changes were
   needed — every existing rule treats variables opaquely.
2. **Recursive Catalan unranking replaced hand-rolled shape enums.**
   42 hardcoded variants for `K11Shape` would have been unworkable;
   `build_tree_from_id(internal, shape_id, leaves)` decodes a
   `u8` shape ID lexicographically on
   `(left_internal_count, left_subshape_id, right_subshape_id)`,
   recursing into the sub-trees with `canonical_eml` at each EML
   node. This pattern generalizes cleanly to K=13+ (132 shapes),
   K=15 (429 shapes), etc.
3. **6 leaf positions × 4-element alphabet** — the encoding builds
   clauses via an "odometer" counter rather than 6 nested `for`
   loops, since the k9 nested-loop pattern doesn't generalize.

**CNF stats** (predicted match):

| Metric | K=7 | K=9 | K=11 |
|---|---|---|---|
| Variables | 48 | 60 | **97** |
| Clauses | 12,641 | 105,602 | **5,333,311** |
| Cardinality `Exactly(1)` | 5 | 6 | **7** |

The 50× clause growth from K=9 matches the 50× candidate growth
(172,032 / 3402 = 50.6×).

**Solve wall-clock (release, this host):**

| Test | Wall-clock |
|---|---|
| K=3 exp | 116 µs |
| K=5 neg | 357 µs |
| K=5 recip | 1.14 ms |
| K=7 ln | 4.5 ms |
| K=9 SAT/UNSAT | 43-55 ms |
| **K=11 sub SAT** | **5.7 s** |

K=11 took 6.52 s of test wall-clock (CNF construction + CaDiCaL
solve). The growth ratio K=9 → K=11 is ~100×, larger than the K=7
→ K=9 ratio of ~10×, but still within the 5-min budget by a factor
of 50×.

**SAT-chosen tree.** Like at K=5/K=7, SAT found a structurally
different but canonically equivalent tree:

- **Reference** (from `reductions.csv`): `shape_id=24`, leaves
  `[One, One, Var0, One, Var1, One]`. Tree:
  `EML(EML(One, EML(EML(One, Var0), One)), EML(Var1, One))`.
- **SAT result**: `shape_id=24`, leaves
  `[NegInf, NegInf, Var0, One, Var1, One]`. Tree:
  `EML(EML(NegInf, EML(EML(NegInf, Var0), One)), EML(Var1, One))`.

Both canonicalize to `Sub(Var0, Var1)`. The shape is identical; SAT
substituted `NegInf` for `One` at L0 and L1, which still produces
the same canonical form because the K=7 ln-sub-tree on the left
collapses the same way under `LnNegInf`/`ExpNegInf` cascades. The
test verifies via the canonicalizer (not tree identity).

**Implications:**

- The case-split approach **scales through K=11 with two variables**,
  contradicting the round-9 §9.1 forward-look prediction that K=11
  would require CNF arithmetic. 5.7 s on a 5.3M-clause instance is
  CaDiCaL working as advertised.
- Growth-rate empirics through K=11: each `K → K+2` step multiplies
  clauses by 8–50× (candidate-count-driven) and wall-clock by 10–100×.
  Extrapolation: K=13 would have 132 shapes × 4^7 = 2.16M candidates,
  ~67M clauses; wall-clock could be 1–10 minutes.
- The recursive `build_tree_from_id` infrastructure makes K=13/K=15
  scalability a matter of CaDiCaL throughput, not encoding work.
- The "wider leaf alphabet" trade-off is real: adding `Var2` (e.g.,
  for `add(Var0, Var1)` reductions at K ≥ 17 that already use both
  variables) would multiply K=11 candidate count by `5/4 = 1.25×`,
  K=13 by `5/4 = 1.25×`, etc. Worth it only when a target needs Var2.

#### Follow-up: K=13 round-trip — WORKS in 65 s — 2026-05-23

After K=11 landed, K=13 was implemented in `crates/sat-explore/src/k13.rs`
(~210 LoC) + `tests/k13_roundtrip.rs` (3 tests). The recursive Catalan
machinery from k11 was promoted to public API (`build_tree_from_id`,
`shape_id_for_split`, `CATALAN` extended to length 7 to include
`C_6 = 132`); k13 is a thin wrapper plus encoding boilerplate.

**No K=13 reference target exists** in `bases/eml/reductions.csv` (gap
K=11 sub → K=15 add), so validation uses **sample round-trip**: build a
structurally-rich seed tree, hash it, ask SAT to find any K=13 tree
with that hash, verify the returned tree canonicalizes to the same
`Canon` AST. Seed: `shape_id=60`, leaves `[Var0, One, Var1, One, Var0,
One, Var1]`.

**CNF stats:**

| Metric | K=11 | K=13 |
|---|---|---|
| Variables | 97 | **191** |
| Clauses | 5,333,311 | **67,044,111** |
| Cardinality `Exactly(1)` | 7 | **8** |
| CNF construction | inline (sub-second) | **10.0 s** |

The 12.6× clause growth from K=11 matches the 12.6× candidate growth
(2,162,688 / 172,032 = 12.57×).

**Solve wall-clock (release, this host):**

| Test | Wall-clock |
|---|---|
| K=3 exp | 116 µs |
| K=5 neg | 357 µs |
| K=5 recip | 1.14 ms |
| K=7 ln | 4.5 ms |
| K=9 SAT/UNSAT | 43-55 ms |
| K=11 sub SAT | 5.7 s |
| **K=13 round-trip SAT** | **64.9 s** |

The K=11 → K=13 ratio is **~11×**, dramatically below the K=9 → K=11
ratio of ~100×. Three plausible reasons:

1. **K=11 sub is an unusually hard SAT target.** `Sub(Var0, Var1)` has
   strong dual-variable constraints (the SAT solver must reach a tree
   that produces both variables in the canonical form). The K=13
   seed was a more structurally specific canonical AST with fewer
   equivalents.
2. **CaDiCaL's solver heuristics scale super-linearly with instance
   size**: VSIDS / learned-clause / restart policies all benefit
   from more search context.
3. **Most CNF clauses are unit-propagated quickly** because the
   8-literal implication clauses become unit-implied as soon as
   any one negated literal is true (i.e., most shape/leaf combos
   are immediately ruled out).

**SAT-chosen tree.** For this seed, SAT returned the *exact same*
`shape_id=60` + same leaves as the seed itself — i.e., this particular
canonical form has zero or near-zero K=13 equivalents in the alphabet
restriction. This contrasts with K=5 (multiple equivalent neg/recip
trees), K=7 (181 hash-classes from 405 trees), K=11 (multiple shape-24
trees collapsing to `Sub(Var0, Var1)`). Implies the **canonical-collapse
ratio is non-uniform** across canonical forms — some forms are reached
by many trees, others by exactly one.

**Implications:**

- The case-split SAT encoding **scales through K=13 in well under
  a minute of solve time**, contradicting the round-9 §9.1
  prediction even more strongly than K=11 did. The "CNF arithmetic
  required" cliff is now projected to K ≥ 17 at the earliest.
- Growth-rate empirics through K=13 are **highly variable**:
  K=3→5 4×, K=5→7 10×, K=7→9 10×, K=9→11 100×, K=11→13 11×.
  Pattern: hard targets explode (K=11 sub), easy targets sail.
- The 10-second CNF construction time at K=13 is now meaningful;
  K=15 (429 shapes × 4^8 = 28.1M candidates → ~870M clauses)
  would have ~3 min CNF build + uncertain SAT solve. Memory
  budget: 870M × ~32 B/clause ≈ **28 GB** — within the 94 GB host
  envelope but no longer trivial.
- The recursive `build_tree_from_id` machinery is **the encoding
  primitive that lets this scale generalize**; further K's are
  just `lib.rs` `pub mod k15;` + an integration test.



Spike: extended `crates/sat-explore` with `src/k7.rs` (~260 LOC) +
`tests/k7_ln.rs` (4 integration tests). `src/lib.rs` gained one line
(`pub mod k7;`); **`src/k5.rs` and `Cargo.toml` were not touched.**

**CNF stats:**

| Metric | K=3 | K=5 | K=7 |
|---|---|---|---|
| Variables | 37 | 41 | **48** |
| Clauses | 328 | 1732 | **12,641** |
| Cardinality `Exactly(1)` | 2 | 3 | **5** |

The K=7 clause count matches the §8.1 prediction: 5 shapes × 81 leaf
assignments × 31 hash bits ≈ 12,555 implication clauses, plus 31 hash
unit clauses, plus cardinality expansions.

**Solve wall-clock (release, this aarch64-linux host):**

| Test | Wall-clock |
|---|---|
| K=3 exp | 116 µs |
| K=5 neg | 357 µs |
| K=5 recip | 1.14 ms |
| **K=7 ln** | **4.5 ms** |

About 4× slower than K=5 recip — well within the §8.1 5–50 ms prediction
window and 3 orders of magnitude under the 5 s budget.

**Canonical-collapse ratio: 44.7%.** 405 K=7 trees collapse to 181
distinct canonical hashes (within the expected 40–65% window per §8.1).

**Zero new rules.** This is the key finding: audit of the GPU's
`crates/gpu-search/src/theory/common/standard_rules.cuh` against
`crates/sat-explore/src/k5.rs:229-371` confirmed all 2-level patterns
reachable at K=7 are already implemented in k5. The K=5 implementation
was forward-compatible by design (its docstring explicitly cites the
K=7 rules); the K=7 module is therefore a pure enumeration extension.

**Soundness note on the SAT-chosen tree.** For target `Ln(Var0)`, SAT
returned `(EML (Var 0) (EML (EML (Var 0) (Var 0)) (One)))` — *not*
the literal reference tree from `reductions.csv` (`[One, One, Var0,
One]`). The solver found a structurally different K=7 tree with the
same canonical hash. Hand-verification (in the test) confirms it
canonicalizes via `SubXSubXY` (`Sub(x, Sub(x, y)) → y`) at k5.rs:257.
Multiple K=7 trees share the canonical-form hash `Ln(Var0)` and SAT
just picked one; the test verifies via the canonicalizer rather than
tree identity, so soundness holds.

**Implications:**

- The case-split pattern from k5 generalizes cleanly: K=9 should be a
  ~3 day extension (same template, more shapes, ~30k clauses).
- The "no new rules at K=7" finding suggests the kernel rule set is
  *saturated* for 2-level local patterns; K=11+ will need either
  CNF-encoded arithmetic (per §8.9 item 1) or 3-level rule lookahead,
  not more 2-level rules.

### 9.2 Stream B: e-boost spike — DROPPED, zero difference on audit graphs

§8.4 budgeted a 1-day spike to compare e-boost vs egglog `(extract)`.
Stream B executed it. **Result: drop, infrastructure reusable.**

See the §8.4 MEASURED block (2026-05-23) for full table. Synthesis:
identical rooted choices and identical tree/DAG costs on 5 saturated
audit e-graphs (K=5/7/11/15/17), no extraction problem at audit
scale.

**Infrastructure landed and reusable:**

- `expr_dag::egglog_runner` split into `saturate_kernel` +
  `extract_candidate` + `reduce_kernel` (`crates/dag/src/egglog_runner.rs`).
  Public surface for any future inspector of saturated audit
  e-graphs.
- `crates/eboost-spike/` with three binaries (`dump_kernel_egraph`,
  `to_eboost_format`, `compare_extraction`) + the e-boost vendored-
  fork bridge logic.

**Compatibility caveat (recorded for any future `egraph_serialize`
work):** e-boost forks `egraph-serialize` incompatibly — its
`Node.children: Vec<ClassId>` (class-level) vs upstream's
`Vec<NodeId>` (specific child e-node) is a lossy but bridgeable
divergence. `to_eboost_format` does the rewrite.

### 9.3 Stream C: Pumpkin CP-SAT at K=5 — INSUFFICIENT (1.5–3× vs CaDiCaL)

§8.9 #3 promoted Pumpkin as a parallel prototype to compare against
`rustsat-cadical`. Stream C executed the K=5 port.

**Spike:** `crates/pumpkin-spike/` — full K=5 port (lib + 4
integration tests), 280 LoC standalone (deliberately not depending on
`sat-explore` to avoid Pumpkin's transitive `rustsat-cadical`
build-time libclang).

**Model size:**

| | Pumpkin (CP) | CaDiCaL (CNF, from §8.1) |
|---|---|---|
| Integer variables | 5 | n/a |
| Boolean variables | 0 | 41 |
| Global constraints | 1 `table` (54 rows × 5 cols) | n/a |
| Cardinality `Exactly(1)` | 0 | 3 |
| Clauses after internal lowering | ~270 | 1674 + ~9 AMO |

**33× reduction in user-visible constraint count** is real and
ergonomic — but it doesn't translate to a proportional wall-clock win.

**Solve wall-clock (10-run median, release, this host):**

| Quantity | Pumpkin | CaDiCaL |
|---|---|---|
| K=5 neg, single solve (cold) | ~280 µs | ~364 µs |
| K=5 neg, median over 10 | **119–209 µs** (jitter) | 364 µs |
| K=5 recip | ~225 µs | 1.08 ms |
| K=5 UNSAT (impossible target) | <50 µs (root infeasibility) | — |

**Conservative read: ~1.5–3× faster than CaDiCaL on this problem.**
Acceptance criteria from §8.9: <5× = drop, 10×+ = escalate. Lands
in the middle.

**Mechanical reason it's not 10×:** Pumpkin 0.3.0's `table` is
implemented as a CNF reduction internally
(`pumpkin-constraints/src/constraints/table.rs:60-118`) — it creates
`|table|` reification literals, one per row, and posts implications.
Pumpkin doesn't ship a domain-aware GAC table propagator at this
version. Same for `element` (also CNF-lowered). The speedup comes
mostly from lower per-call overhead (no `rustsat` + bindgen FFI
boundary), not better propagation.

**Side finding (worth recording):** Pumpkin reports root-level UNSAT
from `add_constraint(...).post()` as `Err(ConstraintOperationError::
Infeasible*)`, **not** from `satisfy()`. Real API papercut for "try
to solve, tell me SAT/UNSAT" workflows. Mapped explicitly in the
spike's `solve_k5_synthesis` glue.

**Implications:**

- Drop further Pumpkin work at K=5. Keep `crates/pumpkin-spike` in
  tree (~280 LoC, builds in 8 s) for K=7 re-evaluation. At K=7 the
  SAT encoding grows to ~23k+ clauses per shape; *that* is where
  Pumpkin's table-constraint ergonomics could plausibly matter — but
  only if Pumpkin's CNF reduction also wins, which the K=5 result
  doesn't predict.
- If true CP propagation strength is ever needed (K=11+ with native
  global constraints), Choco / Gecode / OR-Tools CP-SAT are the
  candidates — Pumpkin 0.3 doesn't deliver it.

### 9.4 Stream D: dReal4 K=7 ln verification spike — ABORTED

§8.9 surfaced dReal4 as a round-7-missed option, citing "`dreal4-sys`
last published 2023." Stream D investigated. **Result: ABORT.**

See the §8.2 SUPERSEDED banner (added 2026-05-23) for the chain.
Three independent stop conditions:

1. **`dreal4-sys` does NOT exist on crates.io.** §8.2's claim
   was wrong. The crates.io API responds `crate "dreal4-sys" does
   not exist`; broader search returns no Rust binding to dReal at
   all. Round-8 missed a verification step.
2. **dReal4's only Linux artifact is amd64** (`dreal_4.21.06.2_amd64.deb`,
   June 2021, ~5 years stale). Host is aarch64; no qemu-user
   installed and the amd64 dep closure (`coinor-libclp-dev`,
   `libbz2-dev`, `libibex-dev`, `libnlopt-dev`) is non-trivial to
   stage under binfmt.
3. **Source build is blocked by IBEX.** IBEX is dReal4's mandatory
   interval-arithmetic engine and is **not in nixpkgs aarch64-linux**.
   IBEX itself requires Gaol or FILIB++ (also not in nixpkgs).
   Multi-day packaging work, well above the 2-hour environment-issue
   stop.

**Files:** `crates/dreal4-spike/src/lib.rs` (full diagnostic chain in
module-level docs), `crates/dreal4-spike/Cargo.toml` (documented
abort, keeps the workspace member buildable). `nix develop --command
cargo check -p dreal4-spike` passes.

**Substantive question remaining open:** "Does dReal4 verify the
K=7 ln identity in < 60 s, where cvc5 timed out?" The mathematics
is unchanged; only the toolchain is blocked on this host. Re-runnable
on an amd64 Linux box or once IBEX lands in nixpkgs.

### 9.5 Stream E: Reverse equality saturation calibration — CLIFF AT K=11

See the §8.8 MEASURED block (2026-05-23) for the full K*(B) table.
Synthesis: K=3 / K=5 / K=7 all succeed at < 10⁴ tuples with augmented
rules (the original §8.8 three-inverse design was insufficient by
itself — needed three more sound inverses to bridge `Sub`, plus one
to unlock K=7); K=11 plateaus at 58 tuples after 7 iterations.

**§8.8's "K ≤ 9-11 at 10⁶ budget; cliff beyond" projection:**
direction right, magnitude wrong. The cliff is at K=11, not beyond
it, and it's structural (rule-set generative breadth tops out), not
budget-driven.

**Two egglog engineering findings worth filing upstream:**
- Empty-LHS rule pattern `(rule () (...))` panics the scheduler
  (divide-by-zero in `scheduler.rs:76`).
- The variant-level `:cost N :unextractable` combination fails to
  parse (the parser accepts only one of `:cost` or `:unextractable`).

Both have local workarounds (gate the empty-LHS rule on an existing
e-class; mark only composite constructors as `:unextractable`, leave
leaves bare-cost).

### 9.6 Stream F: Round-9 research deep reads

Four directions investigated. One promotion to primary, one drop with
"useful as reference," two drops with caveats.

#### 9.6.1 Oatlog (EGRAPHS 2025) — PROMOTE to primary

Gustafsson & Magnusson (Chalmers). Egglog-compatible engine
implemented as a Rust **procedural macro**:
`oatlog::compile_egraph_relaxed!(...)` / `compile_egraph_strict!(...)`
expands an egglog source literal into a generated relational DB with
semi-naive evaluation, invariant-permutation indexing, and trie
query planning at Rust build time.

**Reported performance (master's thesis):** **~100× on small e-graphs
(<10³ nodes), decaying to ~2× at 10⁶ nodes, parity at 10⁷.** Our
audit workload at K=11/13/15 is dominated by host-egglog cost per
form, with typically < 100 nodes after `kernel-faithful` saturation
per form — squarely in Oatlog's high-speedup regime.

**Critical gap:** Oatlog **doesn't support BigRat, containers
(Vec/Set/Map), `UnstableFn`, or `push`/`pop`.** All three are used in
the current `egglog_runner.rs` audit pipeline:
- BigRat by the `im-pi-coeff` lattice analysis
- Containers by some audit passes
- `push`/`pop` by scoped `principal-strip` reasoning

**But** `kernel-faithful` (per `crates/dag/src/egglog_runner.rs`) uses
*none* of them. So a `--feature oatlog-backend` flag restricted to
`kernel-faithful` saturation would be safe. If per-form `kernel-faithful`
saturation drops from ~50 ms to < 5 ms, port `kernel-approximate` too
(it also doesn't use BigRat); keep the egglog backend for
`reduce`/`generate` workflows that genuinely need BigRat.

**Rough impact:** Audit dominates wall-clock at K=13/15. Even ~5–10×
on the audit phase (well below the 100× ceiling) would knock hours
off a K=15 audit.

**Promotion criteria:**
- Cost is bounded (1-week spike, 2-week production port if spike
  validates).
- Reversible behind a feature flag.
- Hits an existing critical-path workload, not a speculative ambition.

Sources: `github.com/oatlog/oatlog`,
`pldi25.sigplan.org/details/egraphs-2025-papers/8/`,
`github.com/oatlog/oatlog/releases/download/masters-thesis/oatlog_thesis.pdf`.

#### 9.6.2 arXiv 2504.18943 (Berger/Fijalkow/Valizadeh, April 2025) — DROP, keep as reference

*GPU accelerated program synthesis: Enumerate semantics, not syntax!*
Synthesizes LTLf formulae from positive/negative trace examples;
size-16 LTLf formula found after constructing 681M candidates in
~1 second on a GPU.

**The "characteristic matrix" (CM) trick:** represent each candidate
by `cm[trace][i] = 1` iff the formula holds at suffix position `i`
of trace. LTLf operators become *branch-free bitwise operations on
the CM* — `F` is a logarithmic chain of `cs |= cs << 2^k` shifts; `X`
is `cs << 1`. Two formulae with the same CM are observationally
equivalent and can be deduplicated.

**Why it doesn't transfer to EML:** The trick uses the structure of
**Boolean logic over discrete bit-positions** to make operations
branch-free in fingerprint space itself. Our operators (`Exp`, `Ln`,
`Add`, `Mul`, ...) act on the *underlying f64 values*, not on the
fingerprint. There's no analogue of "`F` = log-chain of left-shifts"
— `Exp(x)` is just `exp(x)` and only collapses to a bit-pattern when
re-hashed.

The semantic-dedup angle (avoid generating syntactic duplicates of
the same I/O behaviour) is *exactly* what `R_k` already implements
via FNV-128 fingerprint dedup in `launch_frontier.rs`. The paper's
"we don't generate redundant programs" is implemented by enumerating
the CM space directly; the EML analogue would be enumerating
fingerprint space, which has no exploitable structure (a u128 is
just 2¹²⁸ bits).

**Recommendation:** Drop as a primary direction. Keep as reference
in `streaming_frontier.md` §Background and `radix_partitioning.md`
§1 — the §"Amortising data movement" (matrix-multiply-style loading)
and §"Divide-and-conquer" (split P,N then recombine) sections map
onto our existing radix-partitioning brief and could inform a future
scatter-kernel pass.

#### 9.6.3 IJCAI 2025 #999 — MEET termination conditions — DROP

Wang, Weiss, Mu & Salzman. Bidirectional best-first search with four
termination conditions (TC1–TC4) that preserve MM-optimality and the
meet-in-the-middle property from Holte 2016, but are O(1) per
node-generation event rather than O(|OPEN_F| + |OPEN_B|). Empirical
≥100× speedup over MM on grid maps and Pancake.

**Why it doesn't apply to EML:** MEET's TC3 explicitly requires
iterating over `nbr(s)` for every generated node — i.e., **finite
backward branching**. Our backward operator is unbounded: given
target `f`, the set of one-step pre-images `{(g, h) : f = Add(g, h)}`
is countably infinite — for any `g ∈ R_k`, `Add(g, f-g)` is a valid
pre-image regardless of whether `f-g` is in `R_*`.

With unbounded backward branching, TC3/TC4 are uncomputable;
algorithm reduces to TC1 + TC2, both of which require admissible
heuristic from the goal side (i.e., from the unbounded direction).
The TC2 saving over MM (avoiding O(|OPEN|) iteration) still holds,
but asymptotic improvement collapses: we'd run MM-with-cheaper-TC,
not MEET.

The round-5 §5.3 / round-7 falsification of bounded backward
branching stands. MEET doesn't rescue pure MITM for EML.

**Narrow exception worth tracking:** a *bounded-backward* variant
restricted to "constructors whose inverses are deterministic" — `Exp`
(inverse `Ln`), `Ln` (inverse `Exp`), `Neg` (self-inverse) — would
have constant backward branching. For targets dominated by
`Exp`/`Log`/`Sub` chains in `reductions.csv` (`mul`, `div`, `half`),
this could be productive. Add to STATUS.md as "TRACK: MEET with
deterministic-inverse backward operator, blocked on prototyping."

#### 9.6.4 Restricted-target catalog expansion — PURSUE

Concrete 20-target list grouped by EML-expressibility class. Effort
estimate: ~3 days for the K≤19 batch (15 targets); 5 K≥21 targets
blocked on Scheme A + radix-256.

**Class A (trivially expressible, K ≤ 19):** `cube` (K≈19),
`recip_sqr` (K≈19), `expm1` (K≈13, libm hot path), `log1p` (K≈13,
libm hot path), `log2` (K≈19), `log10` (K≈19), `exp2` (K≈17),
`exp10` (K≈17), `pow_xy` (K≈19).

**Class B (via Euler / real-only, K ≤ 17):** `softplus` (K≈17, ML
hot path), `sigmoid` (K≈17, ML hot path).

**Class A++ (K ≤ 19 with light infra):** `recip_sqrt` (K≈21 —
borderline), `pow_third` (K≈23 — borderline), `geomean` (K≈21).

**Highest-value libm/ML hot paths (priority targets):** `expm1`,
`log1p`, `softplus`, `sigmoid` — all at K ≤ 17.

**Class C (drop — not EML-expressible):** `erf`, `erfc`, `gamma`,
`lgamma`, `Li2`, `bessel_j0`, `pi_const`. Per Stachowiak monodromy
criterion — not closed-form in `{1, e, ln, +, -, ×, ÷}`.

**Class D (drop — trivial):** `e_const = Exp(One)` (K=3, already
implicit), `sqrt2 = Sqrt(Add(One, One))` (K≈11).

**Infra prerequisites for the K ≥ 21 batch** (`hypot`, `dist3`,
`sinh`, `cosh`, `tanh`):
1. **Scheme A** (`smaller_fingerprints.md` Exp 2/3/6) — halves
   frontier output bandwidth.
2. **Radix partitioning P=256** (`radix_partitioning.md` Exp E1/E2)
   — required for K≥19 sort step.
3. **Witness arena zstd-3 compression** (`witness_arena_streaming.md`,
   already MEASURED 3.24× ratio) — K=21 arena drops to ~4.6 GB.

K=19 needs only #3 (cheap). K=21 needs #1 + #2 + #3.

**Action:** Implementation work, not "primary research." Status row
added to STATUS.md.

### 9.7 Net effect of round 9

Round 9 is **subtractive in 4 of 6 streams** and **promotive in 2**:

- **Promote to primary:** Oatlog backend for `equiv-audit`
- **Promote to execution:** restricted-target catalog (15 K≤19
  entries, ~3 days)
- **Drop (with infrastructure preserved):** e-boost, Pumpkin (at
  K=5), dReal4, GPU semantic enumeration, MEET, reverse eqsat (at
  K=11)
- **Keep and scaling:** SAT prototype (now K=3/5/7 with K=9 next)

**The surviving primary set is now:**
1. SAT prototype scaling (working through K=7; next K=9, K=11)
2. Oatlog backend for `equiv-audit` (new; ~1-week spike)
3. Restricted-target catalog (15 targets at K≤19; ~3 days)

Plus AlphaEvolve-style RL as long-horizon hedge, and MITM
demoted-further (MEET doesn't rescue it; bounded-inverse variant
worth speculative tracking only).

**The round-9 strategy has converged.** From the round-1 set of
15 directions, six rounds of investigation, and 26 concrete
experiments, the surviving primary set is **three execution items**
(SAT scaling, Oatlog spike, catalog expansion) plus one long-horizon
hedge. Most subsequent rounds should be *execution* on these three
rather than *more research* — round 10+ would only be productive if
one of these three hits a wall.

---

## 10. Round 10 — Soufflé positioning

**Date:** 2026-05-23. Originally written as a single-question
"can Soufflé replace egglog EqSat?" round (DROP). User pointed out
that framing was too narrow: the right question is **"which
subproblems of K-minimal EML synthesis would Soufflé excel at,
even if EqSat is not one of them?"** This round is the re-analysis.

**SUPERSEDED by §10.7–§10.14 below** — the earlier §10.5 verdict
("DROP without further investigation") was scoped to EqSat-on-
Soufflé. The broader workload-mapping verdict (§10.14) keeps the
EqSat-replacement DROP but **PROMOTES Mapping 1 (R_k construction
as Datalog) for a contained one-week measurement spike** because
the Soufflé-vs-CUDA frontier crossover at K=13–17 is genuinely
unknown and cheap to test. The §10.7–§10.13 re-scope written
earlier in this session was a first pass; this revision tightens
the functor-cost reasoning, addresses the seven user questions in
order, and removes the projections that conflated "persist the
registry" wins with Soufflé wins.

### 10.1 What Soufflé is — and isn't

Soufflé (Scholz/Jordan/Subotic, CAV'16 + CC'16) is a *pure-Datalog-to-
parallel-C++ compiler*. Its claim to fame is large-fact-set whole-
program static analysis (Doop points-to, Java bytecode taint, etc.),
where it routinely handles 10⁷–10⁹ tuples by lowering Horn clauses to
specialized C++ with relation-specific index selection (VLDB'18).
Feature surface from its own README, confirmed against the local
checkout:

- subsumption, aggregation, choice construct (APLAS'21), user-defined
  functors, ADTs/records, components, SQLite I/O, provenance/debugging
  (TOPLAS'20) — the full Datalog+ toolkit.
- **`eqrel` native equivalence relations** backed by a union-find —
  confirmed at `~/Packages/souffle/src/include/souffle/datastructure/EqRel.h`
  and `EquivalenceRelation.h`. This is the closest thing to e-class
  merging Soufflé has natively.
- **Numeric types:** `RamDomain = int64_t` (or `int32_t` in narrow
  builds), `RamFloat = float`. See
  `~/Packages/souffle/src/include/souffle/RamTypes.h:44-62`. **No
  BigInt, no BigRat, no arbitrary-precision arithmetic.** That alone
  disqualifies it from replacing `egglog_runner.rs` for
  `kernel-approximate` audits, which depend on BigRat for
  `im-pi-coeff` propagation (per CLAUDE.md "Egglog reference").
- **No native equality saturation.** As Philip Zucker observed in
  "Encoding E-graphs to Souffle Datalog"
  (`philipzucker.com/egraph-datalog`), congruence has to be manually
  encoded with reflexive/symmetric/transitive axioms; *new e-class
  generation on the RHS destroys Datalog's termination guarantee.*
  The `eqrel` data structure helps but doesn't give you e-matching,
  congruence closure of arbitrary function symbols, or extraction.

So Soufflé is **Datalog plus equivalence relations**, not an e-graph
engine. To do EqSat on it you re-implement Zhang's relational
e-matching by hand and lose extraction.

### 10.2 Performance regime

Soufflé's benchmark domains
(`souffle-lang.github.io/benchmarks`) are *whole-program* static
analyses: `doop/antlr`, `doop/xalan`, `doop/eclipse`, and synthetic
family/tak/cprog scaling sets. Reported numbers (CAV'16, CC'16,
"Building a Join Optimizer for Soufflé," SAS'22) are minutes to
hours over millions–billions of tuples, with Soufflé's win measured
against LogicBlox / bddbddb / Z3 on the same scale.

**There is no published Soufflé number for sub-millisecond,
thousands-of-invocations workloads.** The `d2c` (Datalog→C++) compile
step alone takes seconds; you cannot recompile per audit. You'd ship
a single compiled binary and call `runAll()` (per
`SouffleInterface.h:796`) repeatedly with fact-table mutations —
exactly the workload Soufflé's specialized-index architecture is
*not* tuned for. The CC'16 paper's headline numbers compare
*compiled* Soufflé against *interpreted* alternatives; for a tight
inner loop the right comparand is Oatlog, not Soufflé-interpreted.

Our per-form audit cost is 50–200 ms × thousands of forms × dozens
of K-layers. That's exactly the regime where Oatlog's measured
"100× at <10³ nodes, 2× at 10⁶ nodes, parity at 10⁷"
(github.com/oatlog/oatlog) curve dominates. Soufflé would have to
amortize fact-load + index-build + `runAll()` per call, against
Oatlog's zero-overhead AOT-generated `step()` function.

### 10.3 EqSat on Datalog — academic landscape

Three distinct projects, all relevant:

1. **egglog itself** (`egraphs-good/egglog`, Zhang et al., PLDI'23
   "Better Together: Unifying Datalog and Equality Saturation,"
   arXiv:2304.04332). egglog is *built from scratch in Rust*; **it is
   not built on Soufflé.** The Datalog primitives it uses (relational
   tables, semi-naive evaluation, generic-join via relational
   e-matching, union-find canonicalization) are reimplemented
   internally. The Datalog↔EqSat boundary lives at the join planner:
   e-matching is compiled to a conjunctive query, evaluated with
   worst-case-optimal generic join, then the union-find rebuilds
   canonical forms after each iteration.

2. **eqlog** (`github.com/eqlog/eqlog`, Martin Bidlingmaier + Jakob
   Nielsen) — *Datalog-with-equality compiled to Rust*, much like
   Oatlog. Standalone, not on Soufflé. Targets essentially-algebraic
   theories (e.g. type-checking), uses union-find for congruence,
   generates a Rust module via the `eqlog_mod!` macro. Same
   architectural niche as Oatlog but oriented toward formal-
   verification surface syntax, not egglog compatibility. Mentioned
   here only for completeness; it doesn't replace Oatlog for our
   workload because it has no path to share rule files with the
   in-tree `egglog_runner.rs`.

3. **Zhang's "Relational E-matching"** (POPL'22, arXiv:2108.02290) —
   the conceptual bridge. The technique is implemented inside egg in
   ~80 lines of Rust + a 500-line generic-join lib; *Soufflé is
   never in the loop.* This paper is the reason egglog exists at
   all, and it's also why neither egglog nor Oatlog wants Soufflé as
   a substrate: relational e-matching wants a custom join planner
   that knows about e-class IDs and union-find canonicalization,
   which Soufflé's general-purpose planner doesn't.

**There is no production "EqSat-on-Soufflé" project.** Zucker's blog
post is a prototype that, in his own words, "gets the pants slapped
off it by an actual egraph implementation."

### 10.4 Rust binding reality

**There is no Rust binding to Soufflé.** Confirmed by crates.io
search (only `treeedb-souffle` — a tree-sitter→Datalog fact emitter,
unrelated to programmatic Soufflé use) and by Soufflé's own SWIG docs
(`souffle-lang.github.io/swig`): SWIG supports Java and Python only.

Cost to write one (rough, UNMEASURED):

- C++ ABI surface is `SouffleProgram` (`SouffleInterface.h:697`) with
  `run()` / `runAll(input_dir, output_dir)` / `loadAll` / `printAll`
  / `getRelation(name) → Relation*`. `Relation` exposes
  `insert(tuple)` and iterator-based reading.
- Cleanest path: `cxx` crate (not `bindgen` — the headers are heavy
  on templates, virtual classes, and `std::optional`/`std::string`).
  Estimate 1–2 weeks for a usable but minimal binding (tuple
  insert/iterate over fixed `RamDomain` schemas), 1–2 months for one
  that ergonomically handles symbol tables, ADTs, and the provenance
  debug API.
- Soufflé's per-program compile model (you generate a `.so` per
  Datalog spec) means the Rust binding also has to drive the
  `souffle` CLI as a build-script step, similar to how
  `crates/gpu-search/build.rs` drives `nvcc`.

This is not a small investment, and the destination would be a
runtime *less* expressive than what we already have (no BigRat, no
congruence closure for arbitrary functors).

### 10.5 Verdict

**DROP without further investigation.** Soufflé is dominated by
Oatlog for our problem shape on three independent axes:

- **Expressiveness:** Soufflé has no native EqSat, no BigRat, no
  e-matching. Oatlog inherits egglog's full surface (modulo
  containers/UnstableFn/BigInt — same gap egglog has at the
  relational substrate).
- **Performance regime:** Soufflé is tuned for 10⁶–10⁹-fact
  workloads; Oatlog's 100× win is documented exactly at our <10³-node
  audit-graph size.
- **Integration cost:** Oatlog is *already* a Rust proc macro that
  consumes egglog source. Soufflé needs a from-scratch Rust binding
  (~weeks) and per-audit C++ recompile orchestration.

Three sub-questions about partial use, answered:

- **"Can Soufflé replace analysis-only passes like `im-pi-coeff`
  propagation?"** Technically yes — it's pure Datalog over int64.
  Practically no — `im-pi-coeff` needs BigRat (per
  `crates/dag/src/egglog_runner.rs` and CLAUDE.md "Egglog reference:
  BigRat sort"). Lowering to int64 would force a separate rational
  representation in Datalog, reinventing what egglog ships natively.
  Net: more code for slower outcome.
- **"Would Soufflé as a benchmark calibrate Oatlog's expected
  speedup?"** No — the Chalmers EGRAPHS'25 paper already benchmarks
  Oatlog vs egglog on the `egraphs-good/egglog-benchmarks` suite. A
  Soufflé baseline would measure Soufflé's compile-and-load
  overhead, not anything actionable.
- **"Drop entirely?"** Yes. Re-evaluate only if Oatlog's BigRat gap
  ever forces us to externalize `kernel-approximate` audits — and in
  that hypothetical, the right comparand is still egglog (which has
  BigRat), not Soufflé.

### 10.6 Cross-references and anchors

§9.6.1 (Oatlog promotion) already covers Oatlog's BigRat gap and the
`kernel-faithful`-only port plan; no changes needed there.

| Claim | Source | Status |
|---|---|---|
| Soufflé `RamDomain = int64_t`, no BigRat | `~/Packages/souffle/src/include/souffle/RamTypes.h:44-62` | MEASURED (local checkout, v2.5+27) |
| Soufflé `eqrel` native | `~/Packages/souffle/src/include/souffle/datastructure/EqRel.h` | MEASURED |
| Soufflé SWIG = Java + Python only | `souffle-lang.github.io/swig` | MEASURED |
| Oatlog 100× at <10³ nodes, 2× at 10⁶, parity at 10⁷ | github.com/oatlog/oatlog + Chalmers thesis | MEASURED (their paper) |
| egglog built from scratch in Rust, not on Soufflé | docs.rs/egglog_core_relations; github.com/egraphs-good/egglog | MEASURED |
| No production Rust binding to Soufflé | crates.io search; Soufflé SWIG docs | MEASURED |
| Soufflé in nixpkgs at v2.5 | `nix-instantiate --eval -E 'with import <nixpkgs> {}; souffle.version'` | MEASURED 2026-05-23 |

Primary sources:

- Soufflé README + features: `github.com/souffle-lang/souffle`
- Soufflé benchmarks: `souffle-lang.github.io/benchmarks`
- Soufflé SWIG (Java + Python only): `souffle-lang.github.io/swig`
- "Encoding E-graphs to Souffle Datalog" (Zucker):
  `philipzucker.com/egraph-datalog`
- Oatlog GitHub: `github.com/oatlog/oatlog`
- Oatlog thesis (Chalmers ODR):
  `odr.chalmers.se/items/a5d65db4-2cb8-4b18-a780-89feadcefa60`
- egglog GitHub: `github.com/egraphs-good/egglog`
- "Better Together: Unifying Datalog and Equality Saturation"
  (Zhang et al., PLDI'23): arXiv 2304.04332
- "Relational E-matching" (Zhang & Wang, POPL'22): arXiv 2108.02290
- eqlog GitHub: `github.com/eqlog/eqlog`
- "Building a Join Optimizer for Soufflé" (SAS'22)

### 10.7 Round 10 re-scope — workload mapping, not "EqSat or not"

The previous framing asked "can Soufflé replace egglog?" and
correctly answered no. The right question is the inverse: given
the workloads we *already do* (frontier enumeration, K-minimum
search, catalog batch, cross-target subtree mining, SAT
pre-filtering), which one — if any — is shaped like Soufflé's
sweet spot and worth a one-week measurement spike?

Soufflé's actual selling points, re-verified against the local
checkout (v2.5+27 at `~/Packages/souffle/`):

- **Bulk parallel relational evaluation.** Compiled C++ via
  `souffle -c`, OpenMP-parallelized semi-naive, B-tree-indexed
  relations with cost-based index selection (Subotic et al.,
  VLDB'18). Published throughput on whole-program-analysis
  benchmarks lands ~2–8 M tuples/sec/core on `doop/antlr`-class
  workloads (CC'16 §7 table 2; SAS'22 §5 join-planner figures);
  i9-13900K-class hosts (32 logical cores) project ~60–250 M
  tuples/sec for the joined step.
- **Subsumption** (`A(x) <= B(x) :- guard.`) over `btree_delete`
  relations (`tests/semantic/subsumption/subsumption.dl`).
  Natural primitive for "keep the smallest-K entry per
  canonical-form class."
- **Aggregation** (`min`/`max`/`count`/`sum`) and **choice**
  construct (APLAS'21) — `tests/semantic/{agg_*,choice}/`.
- **User-defined C++ functors.** Declared as
  `.functor name(args):ret [stateful]`, called as `@name(x)` in
  rules. Stateful variants receive `SymbolTable&` and
  `RecordTable&` so they can mint fresh records and symbols
  (`SouffleFunctor.h`, `tests/interface/functors/functors.dl`
  with `factorial`, `rnd`, `mycat`, `myappend`, `my_to_number_fun`).
  **This is the structural lever the previous round missed:
  canonicalize + FNV-1a can live in C++ and be called from
  Datalog rules.**
- **SQLite I/O** —
  `src/include/souffle/io/{Read,Write}StreamSQLite.h`.

What it still lacks (per §10.1–§10.4): native EqSat, BigRat,
arbitrary-functor congruence closure, a Rust binding. BigRat is
required by `kernel-approximate` audits only; every mapping
below is `kernel-faithful`-or-coarser, so that gap is
non-binding.

### 10.8 Mapping 1 — R_k frontier construction as Datalog

**Question 1: Datalog rules + functor registration + crossover.**

```souffle
.type FormId <: number
.functor canon_compose(left:FormId, right:FormId): FormId stateful
.functor fp_lo(id:FormId): number
.functor fp_hi(id:FormId): number

.decl Form(id:FormId, k:number)
.decl Composed(id:FormId, k:number)
.decl Frontier(id:FormId, k:number) btree_delete

// Catalan join: for k = ka + kb + 1, ka, kb >= 0
Composed(@canon_compose(a, b), ka + kb + 1) :-
    Form(a, ka), Form(b, kb), ka + kb + 1 <= 17.

// Insert into frontier; subsumption keeps the smallest k per FormId
Frontier(id, k) :- Composed(id, k).
Frontier(id, k1) <= Frontier(id, k2) :- k2 <= k1.
```

`canon_compose` is a **stateful C++ functor** registered with
`extern "C" RamDomain canon_compose(SymbolTable&, RecordTable&,
RamDomain left, RamDomain right)` (per `SouffleFunctor.h`
calling convention; `tests/interface/functors/functors.cpp`
shows the pattern for `myappend` / `my_to_number_fun`). The
body calls the existing `kernel-faithful` C++ canonicalize +
FNV-1a code from `crates/gpu-search/src/rewrite/` mirrored
into a host library, and **interns** the result into a global
form-id table so the returned `RamDomain` is a stable canonical
FormId. The fingerprint becomes a B-tree key by exposing
`fp_lo` / `fp_hi` as pure stateless functors that index the
same table.

**Critically: subsumption alone does not deduplicate by
fingerprint.** It deduplicates by tuple identity. Dedup comes
from the functor's intern step: same canonical witness ⇒ same
returned FormId. The B-tree on `Frontier(id, k)` then collapses
duplicates trivially.

**Expected wall-clock vs CUDA frontier** (anchors from
`streaming_frontier.md` §3.1, RTX 4090, mul target):

| K  | Pairs emitted | GPU kernel | GPU dedup | GPU total | Soufflé projection |
|----|---------------|-----------|-----------|-----------|--------------------|
| 11 | 6.8×10⁴       |   0 ms    |    0 ms   |    0 ms   | ~50–200 ms (compile + index build floor) |
| 13 | 7.3×10⁵       |   1 ms    |   20 ms   |   45 ms   | ~150–400 ms |
| 15 | 8.1×10⁶       |  25 ms    |  271 ms   |  477 ms   | ~400 ms – 1.5 s |
| 17 | 9.25×10⁷      | 598 ms    | 4 245 ms  | 6 961 ms  | ~2.5–8 s |

The Soufflé column is **bounded above** by `pair_count /
(60–250 M tuples/sec)` for the join step, and **bounded below**
by `pair_count × functor_cost`. The functor cost is the
binding constraint: each call walks a small DAG (≤17 nodes at
K=17), applies kernel-faithful rewrites, and hashes the result.
The CPU canonicalize mirror in `crates/dag` is not measured;
extrapolating from the gungraun `bench_intern_8 = 1875
instructions / 8 calls = ~234 instructions/intern` baseline
plus ~5–15× for the rewrite walk gives **~1–3 µs/call**
amortized on a 5+ GHz core. At K=17 that is `9.25×10⁷ × 2 µs ≈
185 s single-core`, or **~6–12 s on 16–32 cores** — squarely
in the same band as GPU, possibly slightly slower because
Soufflé's per-tuple overhead (B-tree probe + symbol-table
synchronization for stateful functors) competes with that
budget.

**Crossover.** GPU wins decisively for K ≤ 11 (kernel launch
overhead is sub-millisecond but Soufflé's compile-and-load
floor is ~100 ms). GPU wins for K ≥ 19 (host RAM ceiling 94 GB
hits both engines, but GPU has the radix-partitioning design
in `radix_partitioning.md`; Soufflé would need an analogous
SQLite-streaming partition scheme not yet sketched). The only
plausible Soufflé win is the **K=15–17 dedup-bound window** if
the functor amortizes below ~1.5 µs/call. **UNMEASURED;** the
gungraun-extrapolated functor cost is the load-bearing
assumption.

**Mapping 1 verdict: PROMOTE for a one-week measurement spike.**
The crossover is genuinely unknown and the spike has a clean
abort condition (functor microbenchmark > 5 µs ⇒ kill before
writing the Datalog). See §10.13.

### 10.9 Mapping 2 — K-minimum search via subsumption

**Question 2: subsumption rule + replacement scope + scale.**

The subsumption rule is the same one-liner shown above:

```souffle
Frontier(id, k1) <= Frontier(id, k2) :- k2 <= k1.
```

Soufflé's `btree_delete` storage interprets this as "after each
semi-naive iteration, delete any `Frontier(id, k1)` tuple for
which a `Frontier(id, k2)` tuple exists with `k2 ≤ k1`." Per
`tests/semantic/subsumption/subsumption.dl`, the rule fires
during the same fixpoint, not as a post-pass.

**Does this replace `tree-search generate`'s post-processing
pass?** Partially. `tree-search generate` does two things:
(a) walk the frontier registry and find K-minimum per
canonical fingerprint, (b) emit `reductions.csv` rows tagged
with the active basis + ruleset hash. Subsumption covers (a);
(b) is bookkeeping that has to live in Rust regardless.

**At what scale does it pay off?** It is not a standalone
optimization on the current pipeline. `tree-search generate`'s
linear scan over `|R_17| = 9.14×10⁷` keyed by fingerprint runs
in O(N) ~~1 s and is dwarfed by frontier construction itself
(~7 s GPU). Subsumption only pays its keep when **fused with
Mapping 1** — it eliminates the separate post-pass step,
saving ~1 s of bookkeeping at K=17. **Marginal as a
standalone case.**

**Mapping 2 verdict: TRACK as a Mapping-1 sub-feature, not
worth standalone implementation.**

### 10.10 Mapping 3 — Catalog target batch evaluation

**Question 3: schema sketch + speedup vs serial + does it
generalize?**

```souffle
.decl Target(name:symbol, fp_lo:number, fp_hi:number)
.decl Hit(name:symbol, id:FormId, k:number)
.decl Best(name:symbol, k:number)

// Approx. 30 ground facts, one per catalog function
Target("expm1",    0x...A, 0x...B).
Target("log1p",    0x...C, 0x...D).
Target("softplus", 0x...E, 0x...F).
// ...

Hit(name, id, k) :- Target(name, lo, hi),
                    Frontier(id, k),
                    @fp_lo(id) = lo, @fp_hi(id) = hi.

Best(name, min_k) :- min_k = min k : Hit(name, _, k).
.output Best
```

**Speedup vs serial.** Current `tree-search generate` runs the
GPU frontier once per target, paying ~7 s at K=17 each time. For
30 catalog targets, the serial cost is `30 × 7 s = 210 s` of
frontier reconstruction plus thirty O(N) scans. Batched: one
frontier (7 s) + 30 hash probes (microseconds each). **~30×
wall-clock speedup,** modulo the bookkeeping pass.

**Does this generalize to "for each T, find smallest K such
that T ∈ R_K"?** Yes — that is exactly `Best(name, min_k)`
above. The fingerprint check `@fp_lo(id) = lo, @fp_hi(id) =
hi` is the membership predicate.

**But this is not a Soufflé win — it is a persist-the-registry
win.** The same speedup is reachable by writing
`tree-search frontier --dump-registry foo.sqlite` once and
having all 30 `generate` invocations probe the same SQLite via
`rusqlite`. Soufflé buys nothing over `rusqlite` here:
the join is a hash-table lookup, the aggregation is `MIN(k)
GROUP BY name`, and there is no recursion.

**Mapping 3 verdict: PROMOTE the persistence work as a
non-Soufflé item.** Implement `tree-search frontier
--dump-registry`. This unblocks round-9 §9.6.4 regardless of
engine choice and does not justify Soufflé.

### 10.11 Mapping 4 — Cross-target subtree-sharing analysis

**Question 4: pairs whose K-minimum trees share a subtree of
size ≥ 3.**

```souffle
.decl Subtree(parent:FormId, child:FormId, depth:number)
.decl Reachable(parent:FormId, descendant:FormId)
.decl SharedSubtree(t1:symbol, t2:symbol, sub:FormId, size:number)

Reachable(p, c) :- Subtree(p, c, _).
Reachable(p, c) :- Reachable(p, m), Subtree(m, c, _).

SharedSubtree(t1, t2, sub, sz) :-
    Best(t1, k1), Hit(t1, root1, k1),
    Best(t2, k2), Hit(t2, root2, k2),
    t1 < t2,
    Reachable(root1, sub), Reachable(root2, sub),
    Form(sub, sz), sz >= 3.
.output SharedSubtree
```

Transitive closure over ~5×10⁸ subtree edges + a join with
itself is exactly Soufflé's habitat (CC'16 §7 reports DOOP
points-to closures of similar size in 10–60 seconds; SAS'22
join-planner optimizes this exact join shape).

**Useful for basis-explore?** Marginal as currently scoped.
`CLAUDE.md`'s "subtree-sharing density at K=13/15/17 = 100.00%
EXACT" already says every K=15 subtree appears in some K=17
form — the *interesting* mining query is restricted to
K-minimum witnesses of distinct catalog targets, which means
the input set is the ~30 winning roots, not all 9.14×10⁷
forms. With 30 root forms × ~16 internal nodes each = ~480
subtrees to compare against R_17, this collapses to a
Rust+`FxHashMap` join over 480 keys. **Soufflé wins on
terseness, not capability.**

**Mapping 4 verdict: TRACK as a Soufflé candidate only if
Mapping 1 lands first** (same toolchain investment amortizes).
Standalone: Rust+HashMap is the right tool.

### 10.12 Mapping 5 — SAT-Datalog hybrid pre-filter

**Question 5: shape-prefilter Datalog pre-pass for SAT.**

The SAT prototype (`crates/sat-explore/`) currently encodes
both (a) the Catalan shape selector and (b) the leaf-assignment
+ canonical-hash check as a single CNF. At K=11 sub it takes
5.7 s; K=13 round-trip takes 64.9 s (round-9 §9.1.3).

A Datalog pre-pass would compute, for each target, the set of
Catalan shape ids whose top-3-level structural fingerprint
matches the target's. That set replaces the shape-cardinality
constraint in the CNF.

**Would this beat plain SAT at K=15/17?** Almost certainly
not in any way that matters. Round-9 §9.1.3 explicitly
identified the K=13→K=15 cost jump as **case-split depth on
leaf assignments**, not shape enumeration. K=13 has C_6 = 132
shapes; K=15 has C_7 = 429; K=17 has C_8 = 1430. Even if a
prefilter cuts to 50 candidate shapes per target, the
per-shape solve cost — not the shape multiplicity — is what
explodes at K=15+. A Datalog prefilter is **at best a 5–15%
saving** on K=13 and **does not address the K=17 cliff**.

**Mapping 5 verdict: DROP.** The right tool for the SAT cliff
is encoding refactors (round-9 §9.1.3's pending recursive
Catalan-unranking variants), not a Datalog prefilter.

### 10.13 Integration cost — the one-week spike

**Question 6: build-time Soufflé as a parallel path.**

Concrete plan for the *minimum* Mapping-1 spike — just enough
to measure whether the K=15/17 crossover exists, with a clean
kill condition:

1. **Day 1.** Microbenchmark the CPU canonicalize+FNV-1a
   functor in isolation (extracted into a `criterion` bench
   inside `crates/dag`). **Kill condition: > 5 µs/call
   amortized at K=17 inputs.** Above that, Soufflé loses to
   GPU at every K and the rest of the spike is moot.
2. **Day 2.** Emit a minimal `.dl` for the EML basis from
   `kernel_basis_registry.rs` — Catalan-join rule, two
   functors, one subsumption rule. The registry struct is
   already Rust; this is a string template.
3. **Day 3.** Wrap the canonicalize functor as
   `extern "C" RamDomain canon_compose(SymbolTable&,
   RecordTable&, RamDomain, RamDomain)` and link against
   `souffle -c`'s output. Per `SouffleFunctor.h` the stateful
   ABI is fixed.
4. **Day 4.** Build script: invoke `souffle -c`, link the
   functor library, produce a standalone binary. No Rust
   binding needed — Soufflé's binary loads its own facts and
   writes SQLite output.
5. **Day 5.** Run K=11/13/15/17 against the existing
   `streaming_frontier.md` §3.1 timing baselines.
6. **Half-day buffer** for build-system and CSV-cache
   reconciliation if results are favorable.

**Total: 1 week (~5 working days) for the measurement spike.**
The §10.13 estimate previously written as ~10 days included
Mappings 3 + 4 productization; this revision strips it back to
the minimum required to answer "does Soufflé win in the
K=13–17 window."

The plan **deliberately omits** a Rust binding (Soufflé runs
standalone; downstream reads SQLite via `rusqlite`), end-to-end
`tree-search` integration, and any work on Mappings 3–5. If
the spike says "yes Soufflé wins at K=15/17," then the
follow-up productization is a separate decision.

### 10.14 Verdict revisited — per-subproblem rating

**Question 7: PROMOTE / TRACK / DROP each mapping.**

| Subproblem | vs. CUDA frontier | vs. Oatlog | vs. SAT | Verdict |
|---|---|---|---|---|
| Mapping 1 — R_k construction | UNMEASURED; projection ranges from ~2× win to ~2× loss at K=15/17 entirely contingent on functor cost; loses K≤11 (compile-floor) and K≥19 (RAM ceiling) | N/A (different workload) | N/A | **PROMOTE** — measurement spike worth 1 week with a hard kill condition (Day 1 microbench > 5 µs ⇒ stop) |
| Mapping 2 — K-minimum via subsumption | Redundant standalone — current scan is sub-second | N/A | N/A | **TRACK** — folded into Mapping 1, no standalone value |
| Mapping 3 — Catalog batch | 30× speedup over serial, but engine-independent | N/A | N/A | **PROMOTE** as `--dump-registry` + rusqlite; **DROP** as a Soufflé use-case |
| Mapping 4 — Cross-target subtree mining | Marginal — restricted query has ~480 keys, Rust+HashMap covers it | N/A | N/A | **TRACK** — only if Mapping 1 lands first; standalone DROP |
| Mapping 5 — SAT pre-filter | N/A | N/A | At best 5–15% on K=13, doesn't address K=15+ case-split depth | **DROP** |

**Aggregate.** The user's framing was correct: the previous
"can Soufflé replace EqSat?" answer was too narrow. The
honest answer to "which subproblems would Soufflé excel at"
is **one** — R_k construction at K=13–17 — **and even there
the answer is contingent on a single microbenchmark we have
not run**. The other four mappings either reduce to
"persist the registry" (Mapping 3 — engine-independent), are
covered by simpler Rust code at the restricted scales we
actually need (Mappings 2, 4), or fail to address the real
bottleneck (Mapping 5).

**Action.** Concrete steps, ordered by independence and ROI:

1. **Run the Day-1 functor microbench** (`crates/dag` +
   `criterion`) — half a day of work, settles whether the
   week-long spike is worth running. If functor > 5 µs/call,
   stop. If < 2 µs/call, run the spike. In between, judgment
   call.
2. **Implement `tree-search frontier --dump-registry`**
   (3–5 days) — engine-independent, unblocks round-9 §9.6.4
   regardless of Soufflé verdict.
3. **Conditional on Day-1 passing:** run §10.13 days 2–5,
   land a MEASURED row in the table below.
4. **Drop Soufflé from `equiv-audit` consideration** — §10.5
   verdict stands; Oatlog is the right tool there.

| Anchor | Source | Status |
|---|---|---|
| Soufflé `.functor` stateful ABI | `~/Packages/souffle/src/include/souffle/SouffleFunctor.h` + `tests/interface/functors/functors.{dl,cpp}` | MEASURED 2026-05-23 |
| Soufflé subsumption (`<=`) over `btree_delete` | `~/Packages/souffle/tests/semantic/subsumption/subsumption.dl` | MEASURED 2026-05-23 |
| Soufflé `choice` construct (APLAS'21) | `~/Packages/souffle/tests/semantic/choice/choice.dl` | MEASURED 2026-05-23 |
| Soufflé SQLite I/O streams | `~/Packages/souffle/src/include/souffle/io/{Read,Write}StreamSQLite.h` | MEASURED 2026-05-23 |
| `\|R_17\|` = 9.14×10⁷; GPU K=17 dedup = 4.25 s; kernel = 598 ms | `streaming_frontier.md` §3.1 + CLAUDE.md anchor | MEASURED 2026-04-22 |
| Soufflé throughput 2–8 M tuples/sec/core on Doop suite | CC'16 §7 table 2; SAS'22 §5 | MEASURED (their papers) |
| `bench_intern_8 = 1875 instructions / 8 calls` baseline | `crates/search/benches/search_bench.rs` (CLAUDE.md "Optimization history") | MEASURED |
| CPU canonicalize+FNV-1a functor cost | derived projection (~1–3 µs/call) | UNMEASURED — Day-1 spike target |
| Mapping 1 K=15/17 wall-clock | derived from functor projection | UNMEASURED — full-spike target |
| SAT K=11 sub = 5.7 s, K=13 round-trip = 64.9 s | round-9 §9.1.3 | MEASURED 2026-05-23 |

---

## 11. Round 11 — Re-examination of round-6 dismissals (5 streams)

**Date:** 2026-05-23. Prompted by the observation that the round-10
Soufflé positioning had been framed as "can it replace egglog?"
rather than "what subproblems could be reformulated for Soufflé to
excel at?" The user flagged this as a broader pattern: round 6
§6.6–§6.8 had drop-listed BDD/ZDD/SDD, FTA, ASP, ILP, Prolog,
MaxSAT, QBF, CEGAR, GP, SLS, rejection sampling, differentiable
AST, and cvc5-Trans in **single sentences**, without per-tool
problem-domain mapping. This round re-examines each with the
"what subproblem fits" lens that should have been applied
originally.

Five parallel investigations:

- **Stream A — BDD/ZDD/SDD (§11.1–§11.6)** for R_k compression
  and symbolic set operations.
- **Stream B — FTA intersection (§11.7)** for K-minimum decision.
- **Stream C — ASP / clingo (§11.8)** for K-minimum optimization
  and multi-target batching.
- **Stream D — 10-item secondary audit (§11.9)** of ILP, Prolog,
  MaxSAT, QBF, CEGAR, GP, SLS, rejection sampling, differentiable
  AST, cvc5-Trans.
- **Soufflé re-analysis** (already integrated into §10.7–§10.14
  rather than duplicating here).

**Net effect (§11.10):** 2 PROMOTE (1 from Stream D, 1 from
Soufflé re-analysis), 3 TRACK, ~24 DROP. The dismissals were
mostly correct in conclusion but thin in reasoning; this round
replaces slogans with mappings.

### 11.1 Stream A — five subproblem mappings

For each candidate subproblem the mapping is: what's encoded as a
diagram, what are the variables, what operation is being asked
for, and whether the structural assumption that gives BDDs/ZDDs/
SDDs their leverage actually holds for our data.

#### Mapping 1 — R_k canonical-form set as a ZDD

**Encoding.** Treat each 128-bit fingerprint `fp` as the
characteristic function of a Boolean vector of 128 variables
(bit 0 … bit 127). `R_k` is the set of bit-vectors representing
fingerprints present at layer k. A ZDD over 128 variables would
encode `R_k` by sharing common suffixes.

**Structural assumption.** ZDD compression is a function of
substructure sharing: nodes ∝ N × width / log₂(N) **for
uniform-random keys**, and ∝ N when keys are correlated along
the variable order. The fp stream is **128-bit dual-channel
FNV-1a output** (per `crates/gpu-search/src/lib.rs` lines
74-87 — two independent 64-bit channels of FNV-1a).

**Does the structural assumption hold?** **NO. MEASURED.**
`radix_partitioning.md` §10 E3 (2026-04-22) measured zstd-3,
zstd-19 and gzip-9 on sorted u128 fp streams at K=11/13/15:
**all ratios 1.00-1.05×** — the streams are at near-maximum
entropy. LZ-family compressors find no byte-level patterns
because FNV-1a outputs are cryptographic-quality random.
ZDD sharing has a strictly stronger requirement than LZ
sharing (it needs bit-prefix repetition, not just substring
repetition); if zstd cannot compress 1.05×, a ZDD will compress
zero.

**Quantitative projection (PROJECTED).** For uniform-random keys
N ≪ 2^w, ZDD node count is bounded below by
`N × (w - log₂N) / O(1)` (each key contributes a unique branch
in the lower `w - log₂N` levels). At K=17:
N=9.14×10⁷, w=128, log₂N ≈ 26.4 → ≥ ~3.5×10⁹ unique-suffix
nodes after subtracting the top sharing. At a typical CUDD/
OxiDD node footprint of 24-32 B (two 8-byte child pointers + an
index + bookkeeping), this is **80-110 GB** for the K=17 layer
alone — *more than the 94 GB host RAM ceiling*, vs raw
1.46 GB for u128 packed. ZDD expansion ratio vs raw storage:
**~55-75×**. **DROP.**

**Counter-test.** Could a *different* fingerprint scheme give
ZDD-friendly structure? Only if we abandon hash-based
canonicalization. The closest existing fp scheme that has
structure is the witness-arena postfix bytecode (5-symbol
alphabet, MEASURED 3.24× zstd-3 compression — see
`witness_arena_streaming.md` §7). A trie/ZDD over the bytecode
is exactly *Candidate B (shared-suffix trie)* already covered
in `witness_arena_streaming.md` §Candidate B; round 11 does
not duplicate that work. **DROP** for the fp registry; see
the witness arena doc for the bytecode-trie analysis.

#### Mapping 2 — R_k set union as symbolic Apply

**Encoding.** Build ZDD `D_i = R_i`, `D_j = R_{k-i-1}`, perform
`union(D_i, D_j)` (symbolic Apply).

**Complexity.** BDD/ZDD `Apply` is `O(|D_1| × |D_2|)` worst
case. Our measured GPU sort-then-dedup throughput is
**4.42 GB/s u128 rayon sort** (CLAUDE.md anchor) plus a single
linear scan-unique pass. For K=15 → K=17 layer construction:
~17 GB of pair-application output, sort dominates at
~3.8 s wall-clock.

**Does the structural assumption hold?** No — because Mapping 1
already failed. If `R_k` cannot be represented as a small ZDD
to begin with (Mapping 1 result: 55-75× *expansion*), then
`|D_i|, |D_j|` are themselves O(N) in node count, and
`O(|D_1| × |D_2|)` is **O(N²)** in node operations. The
sort-then-dedup is O(N log N) data and saturates 4.42 GB/s
DDR5 bandwidth. **DROP — projected 5+ orders of magnitude
slower than the existing GPU + sort path.**

#### Mapping 3 — R_k membership query

**Encoding.** Given ZDD `D` for `R_k` and a query fingerprint
`fp`, "is `fp ∈ R_k`?" is a 128-level traversal: O(128) pointer
chases.

**Comparison to current hash lookup.** A FxHash lookup on the
audit-graph fingerprint registry is ~30-40 ns (one cache miss
into the hash table at our densities). A 128-level ZDD
traversal at random nodes is **128 cache misses** ≈ 5-6 µs at
DRAM latency, even ignoring the impossibility from Mapping 1
that the diagram fits in RAM. **DROP — ~150× slower lookup
than FxHash on a representable instance.**

#### Mapping 4 — |R_k| cardinality without materialization

**Encoding.** ZDDs natively support `count(D)` returning the
number of represented sets in O(|D|). If we incrementally
built the ZDD layer-by-layer, `pilot` could return |R_k|
without materializing the fp registry.

**Why this fails.** `count(D)` is O(|D|), not O(N): if |D| ≥ N
(Mapping 1 measured this is exactly the case for uniform-random
fp keys), there's no win. The current `pilot` implementation is
single-pass FNV-1a + parallel sort-and-count which already
gives |R_k| **without storing the registry** — and it does so
in O(N) time and O(N) memory. ZDDs cannot beat O(N) on
uniform-random keys because there's nothing to share. **DROP.**

**Sidebar.** The one case where this would have worked is if
`R_k` had algebraic structure visible at the bit level (e.g.,
"all fingerprints with a fixed low-byte"). Round 7 verified
that FNV-1a's avalanche makes per-bit conditional structure
indistinguishable from random.

#### Mapping 5 — SDD/d-DNNF for audit-graph extraction

**Encoding.** Round 8 §8.5 dropped neural-guided e-graph
extraction; ILP/MIP was previously dropped. The remaining
candidate is *compiled knowledge representation*: compile the
audit-graph constraint set (e-class memberships + acyclicity)
to an SDD, then extract the minimum-cost satisfying assignment
in O(|SDD|).

**Where this can win.** Unlike Mapping 1, the audit-graph
constraint set has **genuine Boolean structure**: each e-class
is a disjunction of e-node choices, acyclicity is a small
clause family per cycle. This is the setting `rsdd` (Holtzen,
Northeastern) was built for; round 6 §6.8 already flagged it
as "lower expected payoff than partial-tree OE" but did not
disqualify it.

**Does it beat e-boost?** Round 8 §8.4 already reframed e-boost
as a smaller spike (parallel-DAG heuristic + ILP warm-start,
558× over plain ILP). e-boost solves the same problem SDDs
would solve, with a measured 558× headline. SDDs would need
to show compile time + extraction < e-boost wall-clock on the
same audit graph. Round 9 §9.2 measured e-boost ≈ ILP on our
audit graphs (zero difference on the K ≤ 11 instances we
audit); the audit-graph extraction is **not the bottleneck**.
**DROP — chasing a non-bottleneck.**

### 11.2 Library landscape

| Library | Latest | Last commit | Types | Verdict |
|---|---|---|---|---|
| `oxidd` (TACAS '24, Husung et al.) | 0.11.0 on crates.io | actively maintained 2026 | BDD, BCDD, ZBDD, MTBDD, TDD; concurrent | Best Rust-native option; would be the pick if any mapping promoted |
| `rsdd` (Holtzen, Northeastern) | research crate, no stable release | active GitHub repo, not on crates.io | BDD, SDD, d-DNNF | The only Rust-native SDD; Mapping 5 candidate, dropped above |
| Sylvan (C, parallel) | 1.8.0 | Lace-based work-stealing | BDD, MTBDD, LDD | Reported 17× scaling on 48 cores; no Rust binding maintained |
| CUDD (C, canonical) | 3.0.0 | maintenance mode | BDD, ZDD, ADD | No first-party Rust binding; would need C FFI |
| `boolean-expression`, `dd-rs` | small crates | dormant | minimal BDD | Not competitive with `oxidd` |

The Rust DD ecosystem is real (OxiDD is competitive with CUDD
per its TACAS '24 paper) — so the dismissal of "no Rust
library" is *not* the reason to drop these. The reason is
structural (Mappings 1-4) or non-bottleneck (Mapping 5).

### 11.3 Verdict — Stream A

| Mapping | Subproblem | Verdict | Reason |
|---|---|---|---|
| 1 | R_k as ZDD | **DROP** | u128 FNV-1a fp is incompressible (E3 MEASURED 1.00-1.05× zstd); ZDD projected 55-75× *expansion* vs raw |
| 2 | R_k union via Apply | **DROP** | O(N²) on uniform-random keys vs O(N log N) sort at 4.42 GB/s |
| 3 | R_k membership | **DROP** | ~150× slower than FxHash on a representable instance |
| 4 | |R_k| cardinality | **DROP** | `count(D)` is O(|D|), which equals O(N) on incompressible keys; current pilot is already O(N) |
| 5 | SDD for audit extraction | **DROP** | Round-9 §9.2 measured audit extraction is not a bottleneck; e-boost = ILP on our graphs |

**Aggregate.** All five mappings fail, but for **different
reasons than round 6 §6.7 gave**. Round 6 said "Boolean-
encoding bit-blast"; that's the *synthesis* objection. Round
11 measures the *representation* objection separately: u128
FNV-1a output has near-maximum entropy (E3 MEASURED), so no
decision-diagram representation — ZDD, BDD, SDD, ADD —
benefits from substructure sharing. The dismissal stands, but
now for a documented, measurable reason rather than a one-line
"dead end".

### 11.4 What would change the verdict

A revisit would be warranted if and only if **the fingerprint
scheme is replaced with one that has exploitable bit-level
structure**. Two candidates:

1. **Sorted-monomial fingerprints**: if pilot/frontier
   switched from FNV-1a to a structured fingerprint
   (e.g., Schwartz-Zippel over a fixed prime field with
   sorted monomial encoding), the result would have
   non-uniform bit-distribution. This is currently
   blocked by the fact that we need *collision-resistant*
   fingerprints; structured fingerprints have higher
   collision rates by construction. **Cross-reference:
   `smaller_fingerprints.md`'s Scheme A discussion — already
   dropped from u128 to u64 with recheck, no further
   structural reduction planned.**

2. **Witness-arena bytecode trie** (already covered as
   Candidate B in `witness_arena_streaming.md`): 5-symbol
   alphabet has measurable compression (3.24× zstd MEASURED).
   A trie *is* a degenerate decision diagram. That work is
   tracked separately; round 11 does not duplicate.

### 11.5 Anchor table

| Anchor | Source | Status |
|---|---|---|
| u128 fp zstd-3/zstd-19/gzip-9 = 1.00-1.05× | `radix_partitioning.md` §10 E3 | MEASURED 2026-04-22 |
| u128 sort throughput 4.42 GB/s | CLAUDE.md cross-doc anchor | MEASURED |
| |R_17| = 9.14×10⁷, |R_19| ≈ 1.07×10⁹ | CLAUDE.md cross-doc anchor | MEASURED 2026-04-22 / PROJECTED for K=19 |
| ZDD nodes ≥ N × (w - log₂N) on uniform random keys | classical (Knuth TAOCP 4A §7.1.4) | PROJECTED — closed-form lower bound |
| OxiDD 0.11.0 on crates.io, TACAS '24 | lib.rs/crates/oxidd | MEASURED (library version) |
| rsdd: research crate, no stable release | github.com/neuppl/rsdd | MEASURED (library status) |
| Audit extraction not a bottleneck (e-boost ≈ ILP) | `k_minimal_synthesis_strategies.md` §9.2 | MEASURED 2026-05-23 |
| Witness bytecode trie / shared-suffix trie | `witness_arena_streaming.md` Candidate B | tracked separately |

### 11.6 Action (Stream A)

**No code work.** Round 6 §6.7's one-line dismissal is now
backed by Mappings 1-5 with quantitative justification. If
the fingerprint scheme ever changes structurally, re-open
Mapping 1 first (it gates Mappings 2-4).

### 11.7 Stream B — FTA intersection re-examination

Round 6 §6.7's one-liner ("FTA intersection: conceptually equivalent
to our frontier DP, no leverage") was correct in spirit but skipped
the problem-domain analysis. The five subproblems re-examined:

1. **Membership decision via FTA intersection.** Σ = kernel
   vocabulary (11 symbols), `A_K` has O(K) states. The blocker is
   `A_f`: for *semantic* targets (`mul`, `div`, `half`, `sub`), `A_f`
   must accept every tree canonicalizing to `f`, so
   **|states(A_f)| ≥ |R_K|**. At K=19 that's ≥10⁹ states. Intersection
   product is O(K · 10⁹) ≈ 10¹⁰ transitions, materialized. The
   frontier kernel produces R_K as a side effect at 18 B/entry
   (18 GB for K=19) and looks up `f` directly. **DROP** — identical
   complexity, worse constants.

2. **K-minimum via parameterized intersection.** Same blocker.
   Either `A_f` encodes only the K-minimum representative (useless —
   we want any tree with that semantic value) or it encodes the full
   equivalence class (requires knowing R_K already — circular).
   **DROP.**

3. **`reductions.csv` generation as tree-language extraction.**
   The frontier DP **is** a hand-optimized FTA bottom-up intersection
   recognizer for `A_K ∩ A_{reg}` where `A_{reg}` is the registered-
   target automaton. FTA framing is a rename, not a new algorithm.
   The cross-layer global registry in `launch_frontier.rs:1960-1966`
   already does the multi-target intersection. **DROP.**

4. **Tree-language quotient as bounded backward step.** The
   "bounded backward branching over equivalence classes" intuition
   that round-9 §9.6.3 MEET-drop suggested fails on construction:
   predecessors of `[f]` require inverting `canon ∘ combine`, which
   is NOT structurally bounded. Hits the same K=11 e-graph
   treewidth-168 hub structure that killed bounded-treewidth
   extraction in round 7 §7.4. PROJECTED quotient automaton at K=11
   has ≥219,327 states and ≥4.9M transitions. **DROP.**

5. **Counter-automata for |R_k|.** Weighted tree automata over the
   natural-number semiring count |L(A)| symbolically. Without the
   canonicalization quotient, the shape count is closed-form
   `C_{(K-1)/2} × 3^K` — no automaton needed. With the quotient,
   WTA state space = |R_K|. Circular dependency. **DROP.**

**Library landscape (MEASURED):**

- **Tata-tools** (Comon et al. 2007, INRIA): Caml, last commit ~2010,
  not Rust-callable. Demonstrative only.
- **Vata** (Holík/Lengál, Brno, C++): efficient antichain-based
  inclusion checker. Published benchmarks: |Q| ≤ ~10⁵. PROJECTED
  unusable at |R_17| = 10⁸ states.
- **MONA** (BRICS, WS1S decision procedure): encoding EML semantic
  equivalence in WS1S requires encoding Fp128 polynomial-hash
  arithmetic in monadic second-order over strings — same bit-blast
  wall as encoding (b) (Lindemann-Weierstrass, round-6 §6.3).
- **Rust:** no FTA library on crates.io as of 2026-05.

**Stream B verdict:** all 5 subproblems DROP. The dismissal in
round-6 §6.7 had the right conclusion for the wrong reason. The real
reasons are quantitative — `A_f` for semantic targets has
|states| ≥ |R_K| (so intersection never beats the frontier), the
quotient automaton inherits the round-7 treewidth-168 hub structure,
and no Rust library scales to |R_17|. The frontier DP IS the FTA
intersection algorithm we'd be reimplementing.

### 11.8 Stream C — ASP / clingo re-examination

Round 6 §6.6 dropped ASP in one sentence as "dominated by SAT/CP-SAT."
Re-examined against 5 subproblems with concrete clingo encodings:

1. **K-minimum via weak constraints (`#minimize`).** Encoding requires
   grounding `canon_hash/4` table with ~30.4M facts at K≤15 (172k +
   2.16M + 28.1M shape×leaf combinations). Clingo's grounder
   materializes this before search starts; the IJCAI-2020 grounding-
   bottleneck pathology applies. PROJECTED ASP wall-clock ≥30 minutes
   vs the SAT prototype's cumulative ~71 s through K=13 with
   first-K-found early-exit. **DROP.**

2. **Multi-target batch synthesis.** Shared propagation only on the
   target-hash unit literals (31 bits × 15 targets = 465 bits) —
   cheapest fragment of the SAT instance. PROJECTED at best 1.3× over
   running 15 incremental SAT calls with `solver.assume()`. **DROP.**

3. **Stratified canonicalization rules.** Premise fails: the
   172k/2.16M entries aren't a lookup table, they're a **hash circuit**
   opaque to the SAT solver. Encoding the rewrite rules in ASP bloats
   grounding multiplicatively — PROJECTED ≥10⁸ facts at K=11. Same
   reason Soufflé Mapping 5 was DROPPED in §10.14. **DROP.**

4. **Choice rules for shape × leaf cardinality.** MEASURED: the
   cardinality fragment is 8 constraints at K=13, lowered to ~10²
   clauses out of 67M total — **<0.001% of the CNF.** Compactness win
   doesn't exist at this scale. **DROP.**

5. **Disjunctive ASP.** Lifts the problem to Σ²ᴾ-complete, but we're
   already in Σ¹ᴾ (NP) — we want one witness. PROJECTED disjunctive
   K=11 wall-clock ≥60 s vs SAT 5.7 s. **DROP.**

**Rust binding reality (MEASURED 2026-05-23):**

- **`clingo-rs` 0.7.0** — last tag Aug 2021, targets clingo 5.6.2
  (4 years stale vs current upstream 5.7.1). `clingo-rs` 0.8.0 was
  never published. PROJECTED port-to-clingo-5.7 cost: 2-4 weeks.
- **`wasp`** — C++ only, no FFI crate exists.
- **`DLV2`** — closed-source binary distribution; not Nix-friendly.

**Stream C verdict:** all 5 subproblems DROP. The 172k/2.16M ternary
implication structure is a hash circuit opaque to any solver paradigm
— ASP doesn't change the calculus. Plus no actionable Rust binding
even if it did.

### 11.9 Stream D — Audit of 10 secondary dismissals

Round 6 §6.6/§6.8 lumped 10 techniques into single-sentence drops.
Each re-examined for hybrid use (warm-start, post-verification, etc.)
not just pure replacement. Results in summary form (full mapping
analysis in stream D's report):

| # | Technique | Verdict | Reasoning |
|---|---|---|---|
| 1 | ILP/MIP | **DROP** | Hash residues admit no useful LP bounds; ILP just reduces to "pick one SAT-satisfying row" |
| 2 | Prolog (CLP(FD)) | **DROP** | No clause learning; quadratic re-derivation on backtrack vs CaDiCaL |
| 3 | MaxSAT | **DROP** | Outer-K-loop pattern beats unified MaxSAT-over-K by ~5-10× |
| 4 | QBF (post-verification) | **TRACK** | Symbolic universal verification post-SAT — useful only if 62-bit hash collisions become load-bearing (~0.02 expected pairs at K=17, currently negligible) |
| 5 | CEGAR (adaptive hash refinement) | **TRACK** | Start with cheap 32-bit hash, refine to 62-bit on spurious solutions. PROJECTED ~2× win iff K=15 SAT turns out to be hash-clause-bound. ~200 LoC, 1-day spike |
| 6 | GP as SAT warm-start | **TRACK** | GP-found shapes as SAT decision-phase heuristics. Pure upside (failure → cold SAT). ~500 LoC, 1-2 day spike at K=15+ |
| 7 | **SLS preprocessing** | **PROMOTE** | **CaDiCaL has built-in SLS preprocessing** (`--target=force`). Single config line on existing `rustsat-cadical`. MEASURED K=11 baseline 5.7 s; cheapest-possible-win |
| 8 | Rejection sampling | **DROP** | Frontier already produces R_k exhaustively; sampling adds nothing |
| 9 | Differentiable AST | **DROP** | Round-8 SmoothE-drop reasoning extends — discontinuous fitness is fundamental to exact-match synthesis |
| 10 | cvc5-Trans | **DROP** | Egglog `kernel-faithful` + `kernel-approximate` oracle is tuned to our basis and dominates generic transcendental SMT |

**Stream D verdict:** 1 PROMOTE (#7 SLS preprocessing, cheapest
possible), 3 TRACK (#4 QBF, #5 CEGAR, #6 GP — all conditional
spikes), 6 DROP with rigorous reasoning replacing slogans.

### 11.10 Net effect of Round 11

**Subtractive on 4 of 5 streams, promotive on 2 actionable items:**

**PROMOTE (immediate execution):**

1. **SLS preprocessing in CaDiCaL** (Stream D #7) — flip
   `--target=force` on the existing `rustsat-cadical` stack, measure
   K=11/K=13 wall-clock delta. Single config line, <1 hour. Per
   Stream D this is the cheapest-possible-win in the entire round.

2. **Soufflé frontier-DP via stateful functor** (§10.7) — 1-week
   spike with explicit Day-1 kill condition (functor microbench
   >5 µs/call → abort). Per the round-10 re-analysis.

3. **Engine-independent `--dump-registry`** (§10.9) — ~30× win on
   catalog batch that's actually independent of Soufflé. Strip out as
   separate decision.

**TRACK (conditional spikes):**

- **CEGAR adaptive hash refinement** (Stream D #5) — defer until SAT
  K=15 is shown hash-clause-bound.
- **GP warm-start for SAT K=15+** (Stream D #6) — defer until K=15
  SAT lands and is measured to need help.
- **QBF post-verification** (Stream D #4) — defer until hash
  collisions become a load-bearing concern.
- **Soufflé K-minimum subsumption** (§10.11) — only fused with
  Mapping 1.
- **Soufflé catalog batch** (§10.12) — only if the working set grows
  past ~500 entries.

**DROP with quantitative reasoning (replacing round-6 slogans):**

- BDD/ZDD/SDD (Stream A, all 5 mappings) — u128 fingerprints are
  near-max entropy; ZDD would EXPAND 55-75× over raw storage at K=17.
- FTA intersection (Stream B, all 5 mappings) — `A_f` for semantic
  targets has |states| ≥ |R_K|; the frontier DP IS the FTA
  intersection algorithm.
- ASP / clingo (Stream C, all 5 mappings) — grounding cost matches
  CNF cost; hash circuit opaque to solver paradigm; binding stale by
  4 years.
- ILP/MIP, Prolog, MaxSAT, rejection sampling, differentiable AST,
  cvc5-Trans (Stream D #1, 2, 3, 8, 9, 10) — six confirmations with
  mapping-based reasoning replacing slogans.

**Lessons for future rounds:**

1. **Per-tool problem-domain mapping before dismissal.** Round 6's
   single-sentence drops were 6-of-26 wrong-but-recoverable (3 PROMOTE
   + 3 TRACK after re-examination). The original conclusion-rate is
   ~77%, but the reasoning quality was much lower.

2. **"Wrong objective" dismissals should always check hybrid use.**
   GP and SLS were drop-listed for wrong-objective; both became TRACK/
   PROMOTE once warm-start use was considered.

3. **Library staleness as a real blocker.** ASP failed not on
   technical merits but on `clingo-rs` being 4 years stale. The
   "porting cost dominates" pattern repeats: dReal4 (no Rust binding),
   Vata (10⁵ ceiling vs our 10⁸), Tata-tools (Caml, 2010). Should
   factor into early-round dismissals more aggressively.

4. **"It IS the X algorithm" finding for FTA.** The frontier DP is a
   hand-optimized FTA recognizer for `A_K ∩ A_{reg}`. We were never
   not using the technique — just not by that name. This is a
   recurring pattern (we likely already do half of what "dropped"
   tools do).

---

## 12. Round 12 — Parallel push (8 streams) + adversarial re-vet

**Date:** 2026-05-23. After round 11 surfaced the "premature dismissal"
pattern across 26 round-6 drops (6 wrong-but-recoverable), the user
asked: "Are there other tools or techniques you need to re-evaluate
because you did the same sort of dismissal?" and "What can you
investigate in parallel?"

Eight parallel streams launched:

- **Stream A — Oatlog calibration (C6).** Re-validate round-9
  §9.6.1's Oatlog promotion against measured SAT performance.
- **Stream B — Portfolio / parallel SAT (C2).** Investigate
  shape-disjoint and multi-solver portfolio strategies for K=15+.
- **Stream C — GPU SAT solvers (C1).** Re-examine "GPU SAT"
  dismissal that was a one-line build-chain note in round-5 §5.1.
- **Stream D — Bit-blasted K=17 CNF arithmetic (C3).** Spec the
  round-9 §9.1 "K=17 cliff" contingency.
- **Stream E — Round-12 candidates survey (C4).** Identify
  directions Rounds 1–11 missed entirely.
- **Stream F — Witness-arena structural information (C5).** Beyond
  compression ratio, is there exploitable structure?
- **Stream G — Outer-Sub-collapse measurement design (A2).** Spec
  the round-5 §5.11 Experiment 5 (still open) to settle the round-9
  §9.6.3 MITM-bounded-inverse TRACK item.
- **Stream H — Soufflé Day-1 microbench design (A3).** Spec the
  gating measurement for round-10 §10.7 PROMOTE.

After all 8 streams completed, an **adversarial re-vet pass**
(§12.9) challenged each verdict for premature dismissal and missed
angles, revising 5 verdicts.

### 12.1 Stream A — Oatlog calibration vs measured SAT

**Verdict: round-9 §9.6.1's Oatlog promotion was research-by-citation
for the synthesis backend framing, defensible for the audit backend.**

Three substantive criticisms:

1. **Zero measurements against our workload.** The "~100× regime"
   is the Chalmers thesis benchmark on PLDI/RV32/integer-arithmetic
   graphs — different topologies than EML audit graphs. Same risk
   shape as e-boost (which had MEASURED 0% benefit despite published
   558× wins).
2. **The audit and synthesis workloads are different problems.**
   §9.6.1 promotes Oatlog for `equiv-audit` host saturation; it
   does NOT promote Oatlog as a synthesis backend. Round-12
   conflated these.
3. **The "kernel-faithful uses no BigRat" claim is PARTIALLY
   WRONG.** `crates/dag/src/egglog_runner.rs:169,194,212` injects
   `(Rat (bigrat ...))` literals on BOTH faithful and approximate
   paths. The 1-week spike budget doesn't account for a Rat→u64
   interning bijection.

**Required correction**: STATUS.md §15 should split into "audit-only"
(defensible) vs "synthesis backend" (speculative).

**Action**: 1-hour `EGRAPH_STATS=1` anchor measurement of existing
`equiv-audit` at K=11/13. If per-form cost is actually 5 ms or
500 ms (not 50 ms), Oatlog's speedup ceiling shifts by 10×.
**Pending across 4 rounds; execution overdue.**

### 12.2 Stream B — Portfolio / parallel SAT

**Verdict: 2 PROMOTE on code-verified disjointness.**

Code audit of `crates/sat-explore/src/k13.rs:82-164` confirmed: the
K=13 CNF has exactly ONE cross-shape coupling — the shape `Exactly(1)`
cardinality. All 67M implication clauses contain exactly one shape
literal `!shape_lit`. **Pinning shape via unit clause removes the
coupling entirely; per-shape disjointness is verified by
construction.**

| # | Direction | Verdict | Effort | PROJECTED K=13 win |
|---|---|---|---|---|
| 1 | Per-shape parallel SAT (132 disjoint rayon instances) | **PROMOTE** | 1 day | 6–65× (1–10s vs 65s) |
| 2 | Multi-solver portfolio (CaDiCaL + Kissat + Glucose) | **PROMOTE** (after #1) | 2–3 days | 2–4× on top of #1 |
| 3 | Incremental assumptions per target hash | TRACK | ~100 LoC | amortize CNF build across batch |
| 4 | SAT-modulo-restarts | TRACK | — | subsumed by `Config::Sat` (Round-11 PROMOTE) |

**Combined #1 + #2 stacking**: 24-core box, 4-way portfolio × 6-way
per-shape = 24 threads. PROJECTED 50–200× K=13 speedup → K=15 in
single-minute regime. If this lands, the "K=15 needs CNF arithmetic"
cliff in round-9 §9.1 pushes from K=17 to K ≥ 19.

**Action**: execute the 1-day spike. Stop speccing.

### 12.3 Stream C — GPU SAT solvers (DROP confirmed, structurally)

**Verdict: round-6 dismissal stands, now backed by structural
reasoning rather than build-chain hand-wave.**

| Candidate | Verdict | Why |
|---|---|---|
| ParaFROST | **DROP** | PROJECTED 0.5–1× CaDiCaL on UP-dominated instances; CDCL hot loop irreducibly sequential. No sm_120a port (5–10 days for negative expected return) |
| gpu4sat / GpuShareSat | DROP | Clause-sharing across ≥4 CPU workers; we run single-threaded. MPI dep |
| CryptoMiniSat `--gpushare` | DROP | Experimental flag, no Rust exposure |
| MapleCOMSPS-GPU, GLU-CGREEN, NestorMC | DROP | Abandoned or wrong paradigm |
| ParaFROST as K=15 BCP-throughput probe | TRACK | Only if K=15 CaDiCaL profile shows BCP > 60% of solve time |
| **Pumpkin K=11+ re-bench** | **PROMOTE** (revised from TRACK by §12.9 adversarial pass) | At K=11 table-row count (172k) is CNF-comparable, not amortization-dominated. `crates/pumpkin-spike/` already in tree |

**Critical structural finding**: no GPU SAT solver has won a SAT
Competition main track. Published industrial gap is **GPU CDCL ≈
0.5–1× CaDiCaL single-thread** — *worse*, not better — because
CDCL's hot loop (BCP + 1-UIP + VSIDS) is irreducibly sequential per
branch. The GPU is correctly allocated to the frontier-DP kernel;
SAT stays on CPU.

The original round-5 §5.1 dismissal ("no Rust bindings") was a
build-chain argument; this stream upgrades it to a structural argument
that prevents future re-litigation.

### 12.4 Stream D — Bit-blasted K=17 CNF arithmetic spec

**Verdict (post-adversarial revision): immediate 1-day Bitwuzla
spike PROMOTE; hand-rolled K=17 TRACK gated on K=15 + Bitwuzla
both failing.**

Bit-blast per `poly_hash_step` (one EML node): ~3,700 vars / ~11,000
clauses (31-bit × 20-bit multiply + 31×6 mults + 4-way add + mod-M31).
Full K=17 shared-arithmetic encoding: ~33k vars / ~105k clauses
total — **~600× clause reduction** vs case-split.

| K | Direct case-split | Bit-blasted | Notes |
|---|---|---|---|
| 11 | 5.3M (MEASURED) | ~75k | case-split wins |
| 13 | 67M (MEASURED) | ~85k | case-split wins |
| 15 | 871M (PROJ) | ~95k | crossover |
| 17 | 11.4B–45.6B (PROJ) | ~105k | case-split infeasible |

**Critical adversarial finding**: round-6 §6.1 dropped Z3 for "no
exp/log" — but the polynomial hash is **pure integer-mod arithmetic,
no transcendentals**. That dismissal **doesn't apply to this
sub-problem**. Both Z3 BV and Bitwuzla should be re-promoted as
candidate K=17 backends.

**Toolchain reality**: `rustsat 0.7.5` has **no bit-vector module**.
`pb::adder` is wrong primitive (unary-output comparator, not BV
adder). Custom CNF emission required if hand-rolled — OR switch
backend to Bitwuzla / Z3 BV.

**Decision tree (post-adversarial)**:
1. **In parallel**: K=15 case-split (1–2 days, copy k13.rs template,
   extend CATALAN to length 8) **AND** Bitwuzla BV K=11 spike (1 day,
   SMT-LIB2 BV theory).
2. If both fail: commit to hand-rolled K=17 (~1,200 LoC, 1–2 weeks).

Probability of bit-blasted being needed within a month: **30%**
PROJECTED — K=11→K=13 anti-extrapolation evidence (11× not 100×)
is strong against the §6.2 K=15 cliff.

### 12.5 Stream E — Round-12 candidates survey

**Verdict (post-adversarial revision): 4 PROMOTE, 7 TRACK
(up from 4), 4 DROP (down from 4 — three reclassified).**

Original 4 PROMOTE:
1. CaDiCaL `--target=force` SLS (Round-11 PROMOTE, **<1 hour**)
2. **XGBoost canonical-form features → SAT phase hints** (3 days,
   PROJECTED 2–4×) — training data already extracted; labels free
3. **Mallob/PaInleSS portfolio SAT** (1 day, PROJECTED 5–15×)
4. **Incremental SAT (`ipasir` clause persistence across K)**
   (2 days, PROJECTED 2–4×)

TRACK (conditional):
- OR-Tools CP-SAT vs CaDiCaL at K=11 (2 days, conditional 3–5×)
- PySR/Operon warm-start (1.5 days, sibling to GP)
- Custom Catalan propagator via CaDiCaL `--ext` (2 weeks,
  PROJECTED 10–100× at K=17)
- LLM-as-proposer with local Llama-405B
- AlphaTensor-style RL (long-horizon)
- **RL for pair-prioritization (NOT pruning)** — *revised from
  DROP by §12.9 adversarial pass*: prioritize pairs likely to
  canonicalize to target, terminates single-target search faster
  without losing multi-target completeness
- **Differentiable canonicalization for K≥21 proposal-space** —
  *revised from DROP by §12.9*: only relevant when streaming
  envelope blocks at K≥21 and we can't enumerate R_21
- **Probabilistic programming for non-uniform Catalan priors** —
  *revised from DROP by §12.9*: PP can express bias toward shapes
  resembling catalog solutions, feeds GP/XGBoost warm-start

Permanent DROPs:
- RL for frontier prioritization (the pruning framing) — same
  "frontier IS the FTA recognizer" mistake from §11.7
- Quantum SAT / Grover — embedding overhead destroys quadratic
  speedup; D-Wave/AWS Braket too small
- Probabilistic programming for inference compilation (the original
  framing — see §12.5 reclassification for non-uniform priors)
- Pure-Boolean differentiable AST — discontinuous fitness is
  fundamental to exact-match (Round-11 §11.9 #9 reasoning)

### 12.6 Stream F — Witness-arena cross-target subtree mining

**Verdict (post-adversarial revision): PROMOTE contingent on Day-1
K=15 verification.**

Measured-by-inspection finding: the K=7 `ln` motif
`(EML (One) (EML (EML (One) (Var 0)) (One)))` appears in **6 of 10
catalog targets** (sub, add, mul, div, sqr — all K ≥ 11).
Catalog-level subtree sharing is ≥60% for `ln` alone.

**Concrete spike**:
1. `cargo run -p tree-search -- subtree-mine bases/eml/reductions.csv`
   emits longest shared sub-sexp + occurrence count per (T1, T2) pair.
2. List which lower-K targets' witnesses occur as subtrees of higher-K
   targets.
3. Wire the mined subtree library into `tree-search search` as a
   search-frontier seed.
4. Benchmark `mul` K=17 wall-clock with/without seeding. Acceptance:
   ≥1.5× wall-clock improvement.

**Adversarial caveat**: the 60% sharing was measured on the 10-entry
catalog, not at K=15 frontier scale. Day-1 of the spike must measure
cross-target subtree sharing at K=15 (sample 100 distinct targets via
random witness extraction); if <40%, the optimization doesn't
generalize beyond the catalog and stays PROMOTE only for catalog
batch.

**Other witness-arena questions DROP** (Q1: DSP fingerprint exploiting
bytecode structure; Q3: SAT warm-start from witness features — pipeline
broken at "featurize target before search"). Q2 (motif analysis for
basis candidates) and Q4 (streaming-without-arena via re-derivation)
**TRACK**.

### 12.7 Stream G — Outer-Sub-collapse measurement design

**Verdict (post-adversarial revision): run BOTH Option A and
Option B in parallel.**

The existing kernel already plumbs form-class histograms to host
(`FrontierLevel::form_classes` at `launch_frontier.rs:398`). The gap
is resolution: COMPOUND lumps Sub/Exp/Ln/Recip/Add/Mul together;
need per-kind discriminant.

**Three options**:

- **Option A (revised PROMOTE)**: GPU instrumentation, ~3 lines of
  CUDA adding `__device__ unsigned long long collapse_hist[11]` in
  `frontier_emit_result`. Half-day. Scales to K=15–17.
- **Option B (parallel PROMOTE)**: CPU-only iteration of `R_a × R_b`
  pairs through CPU recheck. ~150 LoC, 1 day. Feasible at K ≤ 11.
- **Option C**: `--log-outer-collapse-rate` flag — trivial glue on
  top of Option A.

Original spec recommended only B "to avoid GPU code touch", but
adversarial pass: Option A is actually cheaper (half-day vs 1 day)
and scales to higher K. Run both.

**Verdict criteria** (round-9 §9.6.3 MITM bounded-inverse TRACK
ramp):
- <10% collapse → MITM-by-narrowing salvageable; PROMOTE round-9
  §9.6.3 with fallback-to-enumerated-preimage
- 10–50% → mixed; spec hybrid SAT-for-collapsing + narrowing-for-rest
- >50% → MITM permanently dead; SUPERSEDED banner

**Pending across 2 rounds.**

### 12.8 Stream H — Soufflé Day-1 microbench spec

**Verdict: spec solid, just execute.**

- **FFI from Rust, not C++ port.** `crates/dag/src/lib.rs:484-1104`
  is the production canonicalizer (7.8× cumulative speedup history
  per CLAUDE.md). Wrap as `#[no_mangle] extern "C" fn eml_canon(left:
  u32, right: u32) -> u32` linked as `cdylib`.
- **Build path**: `crates/dag/examples/souffle_functor_bench.rs` —
  first-class Cargo target, ~150 LoC, zero workspace plumbing.
- **Seed**: K=7 frontier (~181 distinct forms, in L2 not L1; mirrors
  K=15/17 per-call access pattern). Secondary K=11 sample (~7.6k
  forms) if Day-1 mean ≤ 2 µs.
- **Refined kill criteria**:

| Outcome | Decision |
|---|---|
| mean ≤ 2 µs, p99 ≤ 5 µs | **PROCEED** to §10.13 days 2–5 |
| 2 < mean ≤ 3 µs, p99 ≤ 8 µs | PROCEED, flag upper-end of projection |
| mean ≤ 3 µs, p99 > 10 µs | PARTIAL — run K=11 secondary |
| 3 < mean ≤ 5 µs | PARTIAL — decompose into walk/intern/hash |
| mean > 5 µs | **ABORT** §10.7 spike; round-10 §10.14 → DROP |

**Effort**: 150 LoC, 0.5 day write + 1–2 hr run + report.

### 12.9 Adversarial re-vet pass

After all 8 streams completed, each verdict was challenged for
premature dismissal and missed angles. Five verdicts revised:

| Stream | Original | Revised | Reason |
|---|---|---|---|
| C1 Pumpkin K=11 | TRACK | **PROMOTE** | Crate already in tree, 2-day spike effectively free |
| C3 Bitwuzla/Z3 BV | TRACK gated on K=15 failure | **PROMOTE immediate** | 1-day independent test; Z3 dropped in round 6 for "no exp/log" but polynomial hash is pure int arithmetic |
| C4 RL pair-prioritization | DROP | TRACK | Original DROP conflated pruning with prioritization |
| C4 Differentiable canon (K≥21) | DROP | TRACK | Original DROP missed the streaming regime where we can't enumerate R_K |
| C4 PP non-uniform priors | DROP | TRACK | Original DROP attacked inference compilation use; missed the prior-encoding use |
| A2 Option A vs B | B only | **Both in parallel** | Option A is cheaper (½ day vs 1 day) and scales further |

### 12.10 Meta-finding — the recursive failure mode

**Across the 12-round arc the dominant failure mode has shifted:**

- **Rounds 1–11**: premature dismissal (single-sentence drops) —
  surfaced by round 11 audit (6-of-26 wrong)
- **Round 12**: premature *speccing* — we keep designing measurements
  we don't run

Concrete evidence of the new pattern:

- CaDiCaL `--target=force` flag (Round 11 PROMOTE, **<1 hour**) —
  still unmeasured
- 1-hour Oatlog `EGRAPH_STATS=1` anchor (Round 12 stream A) —
  pending
- Soufflé Day-1 microbench (0.5 day spec'd, never run) — pending
- Per-shape parallel SAT (1 day, code-verified disjointness) —
  pending
- Pumpkin K=11 re-bench (crate already in tree) — pending across
  3 rounds
- Outer-Sub-collapse measurement (specs in 2 rounds, no measurement
  run) — pending
- K=15 add SAT execution (case-split template ready since K=13
  landed) — pending

**Round 13 MUST be execution-only**, no new research streams. The
backlog of unrun measurements is now too high; further streams
without execution would compound the deferral pattern.

### 12.11 Round 13 plan — EXECUTION-ONLY

Execute the round-12 measurement backlog in order of cost-per-resolution:

1. **CaDiCaL `--target=force` SLS** (<1 hour) — flip the flag in
   `sat-explore`, measure K=11 wall-clock delta vs 5.7s baseline.
2. **1-hour Oatlog audit-cost anchor** — `EGRAPH_STATS=1` on
   existing `equiv-audit` at K=11/13. Resolves Stream A.
3. **Pumpkin K=11 re-bench** (2-3 hours) — `crates/pumpkin-spike/`
   already in tree; just port the K=11 sub encoding.
4. **Soufflé Day-1 microbench** (0.5 day) — FFI wrapper around
   `ExprDag` + K=7 seed + timing loop. Gates the 1-week Soufflé
   spike per §10.7.
5. **Outer-Sub-collapse Option A + B** (1 day combined) — settles
   the round-9 §9.6.3 MITM-bounded-inverse TRACK ramp.
6. **Per-shape parallel SAT spike** (1 day) — `rayon` over disjoint
   shape literals. If 6–65× win, K=15 falls in minutes.
7. **Bitwuzla/Z3 BV K=11 spike** (1 day) — SMT-LIB2 BV theory.
   Could obviate the 1,200 LoC hand-rolled K=17 spec.
8. **K=15 add SAT execution** (1 day prep + 10 min–2 hr solve) —
   add k15.rs + integration test, launch in background.

**Combined effort**: ~5-6 working days. After this backlog clears,
~80% of round-12's PROMOTE / TRACK items have measured anchors and
the strategy can be re-prioritized empirically.

---

## 13. Round 13 — Execution of 8-item measurement backlog

**Date:** 2026-05-23. Execution-only round per §12.11 plan. The
goal: stop speccing, run the measurements. Results revised 5 of
6 measured verdicts from earlier rounds.

### 13.1 Item 1 — CaDiCaL SLS preprocessing

K=11 sub measured (3-run median, release, aarch64-linux):

| Config | K=11 median | Speedup | K=13 single-run | Speedup |
|---|---|---|---|---|
| Default | 4.428 s | 1.00× | 45.85 s | 1.00× |
| Plain | 1.898 s | 2.33× | 325.8 s | **0.14×** ⚠️ |
| Sat | 2.463 s | 1.80× | 39.97 s | 1.15× |
| Unsat | 1.389 s | **3.19×** | 368.2 s | **0.12×** ⚠️ |

**Finding**: Config::Unsat is 3.19× at K=11 but **8× SLOWER at K=13**.
**Only Config::Sat generalizes positively** across both K values.

Round-11 Stream D #7 PROMOTE survives only for `Config::Sat`.

### 13.2 Item 2 — Oatlog audit-cost anchor

`tree-search equiv-audit --base eml --max-k 11` ran through K=7;
K=9 audit hit a stack overflow (separate bug). Per-K wall-clock:

| K | Forms | Audit wall-clock | Per-form cost |
|---|---|---|---|
| 5 | 80 | 0.2 s | 2.5 ms/form |
| 7 | 671 | 2.5 s | **3.7 ms/form** |
| 9 | 6,464 | stack overflow | — |

**Round-9 §9.6.1 cited "50-200 ms per form"** — never measured.
Actual is **3.7 ms/form at K=7**, 10-50× lower. The Oatlog 100×
speedup ceiling shifts: projected savings drops from "tens of minutes"
to "tens of seconds" at K=13 audit. **Audit-only PROMOTE retained**
but at much smaller absolute savings.

### 13.3 Item 3 — Pumpkin K=11 re-bench — REVIVED PROMOTE

Ported K=11 sub to `crates/pumpkin-spike/` via `k11-rebench` feature.

| Solver | K=11 sub median |
|---|---|
| CaDiCaL Config::Default | 4.428 s |
| CaDiCaL Config::Unsat | 1.389 s |
| **Pumpkin** | **0.898 s** |

- Pumpkin vs CaDiCaL::Default: **4.93×**
- Pumpkin vs CaDiCaL::Unsat:    1.55×

Round-9 §9.3 dropped Pumpkin at K=5 (1.5-3× vs CaDiCaL). At K=11
Pumpkin is 4.93× — well above the round-9 threshold. Pumpkin's
table propagator amortizes its CNF-lowering overhead when the table
is much smaller than the equivalent CNF (172k rows vs 5.3M clauses
≈ 30× gap).

**Revised verdict: PROMOTE Pumpkin for K=11+.** Round-9 DROP was
correct for K=5 but **wrong as a general dismissal**.

**Pumpkin K=13 follow-on (added 2026-05-23):**

| Solver | K=13 wall-clock | Speedup |
|---|---|---|
| CaDiCaL monolithic (round-9) | 64.9 s | 1.00× |
| **Pumpkin K=13** | **15.74 s** | **4.12×** |
| CaDiCaL per-shape parallel (§13.6) | 6.7 s | 9.7× |

**Pumpkin K=13 LOSES to CaDiCaL per-shape parallel** (15.7 vs 6.7 s,
**Pumpkin 0.43× of parallel CaDiCaL**). Pumpkin grows ~17.5× from
K=11 (0.898 s) to K=13 (15.7 s); CaDiCaL only ~10× over the same
range. **Pumpkin's K=11 advantage narrows as K grows.**

**Practical implication**: Pumpkin is the best *single-thread*
solver at K=11, but parallelizable workloads at K=13+ prefer CaDiCaL
per-shape. Round-14 candidate: can Pumpkin also be parallelized
per-shape? If yes, the comparison reopens.

### 13.4 Item 4 — Soufflé Day-1 microbench — ABORT (DROP)

`crates/dag/examples/souffle_functor_bench.rs`, K=7-derived 200-form
seed, 10^7 calls:

- **Mean: 7.194 µs/call**
- **p99:  7.283 µs/call**

Round-10 §10.7 kill condition: **mean > 5 µs → ABORT**. Exceeds by
1.4×.

Root cause: `ExprDag` uses linear-scan intern (CLAUDE.md
"Optimization history" — linear scan beat FxHashMap 7.8× at K≤17
where DAGs have ≤30 entries/type). At K=7 with 200-form seed, intern
table is in thousands → O(N) scan dominates.

**The 1-week Soufflé spike is PERMANENTLY DROPPED.** Round-10
§10.7 PROMOTE → DROP. **Mapping 3 (`--dump-registry` SQLite)
survives** — engine-independent.

### 13.5 Item 5 — Outer-Sub-collapse rate — MITM permanently dead

CPU-side enumeration via `build_k*_canon` + root classification:

| K | Total tuples | Sub-rooted | Collapsed % | Undef % |
|---|---|---|---|---|
| 5 | 54 | 21 | **61.11%** | 44.44% |
| 7 | 405 | 123 | **69.63%** | 54.07% |
| 9 | 3,402 | 924 | **72.84%** | 62.08% |
| 11 | 172,032 | 60,465 | **64.85%** | 56.65% |

All four K values are **>50% verdict band** → **MITM-by-narrowing
PERMANENTLY DEAD**. Round-9 §9.6.3 MITM-bounded-inverse TRACK item
closed.

**Caveat**: 44-62% of collapses are Undef. Among non-Undef tuples,
K=11 collapse rate is **19%** — if the search restricts to
non-degenerate forms upfront, bounded-inverse *could* work. But
that's a different problem statement.

### 13.6 Item 6 — Per-shape parallel K=13 SAT — CONFIRMED PROMOTE

`rayon::par_iter::find_map_any` over 132 disjoint per-shape CNFs:

| Config | K=13 per-shape median | vs monolithic 64.9 s |
|---|---|---|
| Default | 6.701 s | **9.7×** |
| Unsat | 8.902 s | 7.3× |

Round-12 §12.2 PROJECTED 6-65×; measured **9.7×** lands in
lower-middle. **PROMOTE confirmed.** Combined with multi-solver
portfolio (untested) the projection is 50-200×.

### 13.7 Item 7 deferred, Item 8 — K=15 add via per-shape parallel

- **Item 7 Bitwuzla BV K=11**: deferred. Z3 available in nixpkgs;
  lower priority given Pumpkin's K=11 win supersedes the case for
  BV-theory backend at K=11.

- **Item 8 K=15 add SAT**: **MEASURED 2026-05-23, i9-13900K + DDR5**.

The original monolithic encoding (`encode_k15_synthesis` →
`solve_k15_synthesis`) **OOMed**. CNF construction completed
(871,565,546 clauses in 130.95 s) but peaked at ~68 GB of `SatInstance`
storage. The subsequent re-encode in the solve path doubled the
footprint and crossed the 121 GB host envelope. The CLAUDE.md
projection of "~28 GB CNF storage" understated `SatInstance`
overhead by ~2.4×.

**Fix (committed)**: extend the K=13 per-shape parallel pattern
(§13.6) to K=15 via `encode_k15_for_shape` + `tests/k15_add_per_shape_parallel.rs`.
Each shape's CNF is ~2 M clauses (~100 MB CaDiCaL footprint); 20
rayon threads cap total memory at ~5 GB. Marked the monolithic test
ignored with an OOM warning so the trap doesn't bite again.

**Result**:

| Solver | K=15 add wall-clock | Memory peak |
|---|---|---|
| Monolithic CaDiCaL (predicted) | OOM (~68 GB partial) | >121 GB |
| **Per-shape parallel CaDiCaL** | **341.0 s** | **~5 GB** |

- SAT, shape_id=210 (matches `reference_add_shape_id()`)
- Leaves `[One, One, Var0, One, NegInf, Var1, One, One]` (matches reference)
- Verification PASS — canonicalizes to `Add(Var0, Var1)`
- Aggregate throughput 1.26 shapes/s; per-thread ~16 s/shape; near-
  ideal 20× parallel speedup (429 × 16 / 341 ≈ 20.1× thread-time
  utilization).

**Per-shape parallel scaling vs K**:

| K | Per-shape parallel wall-clock | K→K+2 ratio |
|---|---|---|
| K=11 (Pumpkin baseline, single-thread) | 0.898 s | — |
| K=13 (rayon 20-thread, §13.6) | 6.701 s | (×7.5 from K=11 single-thread) |
| **K=15 (rayon 20-thread)** | **341.0 s** | **×51 from K=13** |

The K=11→K=13 ratio was the surprise 11× growth that round-9 §9.1
got wrong (predicted 100×); K=13→K=15 is back in the 50× regime,
matching the original expectation. **CNF arithmetic threshold pushes
out to K ≥ 17 at the earliest** — K=15 is tractable in <6 minutes
without resorting to BV theory or radix-partitioned solvers.

**Memory anchor revision**: SatInstance per-clause overhead is ~78 B
(68 GB / 871 M clauses), not 32 B as projected. The per-shape
parallel pattern is the only currently-known scaling path to K=15
on this host; monolithic encoding is now considered untenable at
K ≥ 15 unless `SatInstance` is bypassed entirely (stream clauses
into the solver).

### 13.8 Net effect

**Round-13 execution: 7 of 8 items measured (item 7 deferred). Six
of seven measurements shifted a prior verdict.**

| Item | Prior verdict | Measurement | Revised verdict |
|---|---|---|---|
| SLS preprocessing | Round-11 PROMOTE | K=11 3.19×/K=13 0.14× | PROMOTE only `Config::Sat` |
| Oatlog audit cost | Round-9 50-200 ms/form | 3.7 ms/form actual | Audit-only PROMOTE, magnitude shrunk 10-50× |
| Pumpkin K=11 | Round-9 DROP at K=5 | 4.93× vs CaDiCaL::Default | **REVIVED — PROMOTE** |
| Soufflé Day-1 | Round-10 PROMOTE | 7.194 µs/call kill condition | **DROPPED** |
| MITM bounded-inverse | Round-9 §9.6.3 TRACK | 61-73% collapse all K | **PERMANENTLY DEAD** |
| Per-shape parallel K=13 | Round-12 §12.2 PROMOTE (6-65× projected) | **9.7× measured** | **CONFIRMED** |
| Per-shape parallel K=15 | Round-9 §9.1 "K=15 cliff needs CNF arithmetic" | **341 s solved; monolithic OOM** | **CLIFF DEFERRED to K ≥ 17**; SatInstance overhead 78 B/clause (2.4× projection) |

**Meta-finding**: every measured verdict moved. **Four of seven
revisions contradicted the prior promotion direction**. Round-12's
"premature speccing" lesson reinforced — execution reveals truth
that no amount of analysis could. Notable surprise: the K=15 cliff
prediction from round-9 was wrong on the encoding axis (per-shape
parallel scales), but right on the resource axis (monolithic
`SatInstance` does OOM, just at a different stage than predicted).

### 13.9 Round 14 plan

**Continue execution.** Round-14 candidates:

1. **Bench Pumpkin at K=15** — Pumpkin K=11 was 4.93× over CaDiCaL
   monolithic; K=13 only 4.12× and lost to per-shape parallel
   CaDiCaL. Does Pumpkin's table propagator help or hurt at K=15?
   Pumpkin 0.3's `table` is CNF under the hood (round-9 finding);
   monolithic Pumpkin K=15 likely also OOM-prone unless per-shape.
2. **Fix K=9 audit stack overflow** — blocks per-form anchor at K=11.
   Hypothesis: rayon's default 2 MB worker stack is too small for
   egglog's recursive parser/extractor on deep K=9 forms. Try
   `rayon::ThreadPoolBuilder::stack_size(64 << 20)` in
   `audit_layer_with_mapper` (`crates/gpu-search/src/equiv_audit.rs:407`).
3. **Multi-solver portfolio on top of per-shape parallel** —
   round-12 §12.2 PROMOTE #2 unmeasured. Per-shape parallel K=15
   gives a 341 s baseline; portfolio could close more.
4. **Stream-into-CaDiCaL encoding** — bypass `SatInstance` and
   stream clauses directly via `Solve::add_clause_ref`. K=15
   monolithic showed `SatInstance` per-clause overhead is 78 B
   (2.4× the projected 32 B); a streaming encoding would cap peak
   at the solver's own ~50 B/clause and re-open monolithic K=15
   without per-shape work-stealing. Cheap (~½ day) and unblocks K=17
   monolithic estimation.
5. **Bitwuzla BV K=11 spike** (1 day) — round-12 §12.4 deferred,
   now lower priority since Pumpkin K=11 + per-shape parallel both
   beat the BV-theory case for the K=11–15 range.
6. **Re-investigate ExprDag intern at K≥9** — the linear-scan-beats-
   FxHashMap optimization (CLAUDE.md history) was measured at K≤17
   audit graphs; the Soufflé Day-1 hit shows it doesn't scale to
   bigger working sets. May warrant a feature-flagged FxHashMap
   intern for the proposed K=15-19 enumeration.
7. **`|R_k|` / `|M_k|` inventory measurement** — **DONE** via §13.11.6
   MEASURED. K=11 subtree-min% = 50.0%, K=13 = 43.0%.
8. **Subtree K-minimality pruning in `encode_k15_for_shape`**
   (added by §13.11, design refined by §13.11.9 lever 2) —
   Rust-side structural pre-filter (option (a)): walk
   `build_tree_from_id`'s recursive unranking and skip emitting
   clauses for (shape, leaves) tuples whose any subtree's canonical
   form is *not* in `M_{slot_K}`. ~80 LoC including memoization.
   Predicted: per-shape solve 16 s → ~6 s, K=15 add 341 s → ~125 s.
9. **Form-pair GPU enumeration via `frontier --dump-registry`**
   (added by §13.11.9 lever 1; supersedes "lever 1 PROMOTE in
   parallel" from §13.11.6 verdict) — `tree-search frontier
   --dump-registry` (§10.13) writes per-K `R_k` to disk; consume
   from `sat-explore` as the lever-1 form-pair generator, then run
   forward-`canonical_eml` on each pair and filter by target hash.
   Drops SAT entirely for the form-pair stage because the encoding
   would emit independent clauses with no cross-clause structure for
   CDCL to exploit (Boolean Equi-Propagation, Metodi et al.
   arXiv:1402.0568). Precedent: Smith & Albarghouthi, "Program
   Synthesis with Equivalence Reduction," VMCAI 2019.
10. **Add/Mul commutativity coverage probe** — **DONE 2026-05-23**
    via `tests/add_commute_probe.rs`. Confirmed: hash distinguishes
    `Add(Var0, Var1)` (88,661,007) from `Add(Var1, Var0)` (87,874,575);
    same for `Mul`. Plus: `standard_rules.cuh:418–509` review confirms
    kernel rules are deliberately positional (no commutativity rule
    for `Add`/`Mul`). So *not* unsound, but *not* exhaustive for
    SAT search targets — a tree canonicalizing to the swapped
    ordering would be missed. Vacuity at K=15 add is unknown (no
    such tree currently observed but never enumerated). Mitigation
    deferred to item 9 form-pair vacuity check. See §13.11.9 Lever
    4 Part A MEASURED block.
11. **Lex-leader symmetry-breaking clauses for swap-symmetric
    targets** (added by §13.11.9 lever 4 Part B; deferred behind
    items 8 + 9) — for `Add(Var0, Var1)` / `Mul(Var0, Var1)` /
    similar targets, add ~24 chained ternary clauses (Walsh
    "Breaking Value Symmetry" single-generator chain encoding;
    NOT C(8,2)=28 binary). Halves the search; expected K=15 add
    341 s → ~170 s standalone, compounding with item 8.

**Dropped from followup**: lever 3 (zipper / non-root MITM) per
§13.11.9 lever-3 verdict — see §13.11.4 SUPERSEDED banner.

Execution-only discipline holds: no new research streams until the
above land.

### 13.10 Round-14 progress (2026-05-23)

**Item 2 — K=9 audit stack overflow: FIXED.** Hypothesis confirmed:
rayon's default 2 MB worker stack was too small for egglog's
recursive extraction. One-line fix at
`crates/gpu-search/src/equiv_audit.rs:407`:

```rust
.stack_size(64 * 1024 * 1024)
```

Verified with `nixglhost -- target/release/tree-search equiv-audit
--base eml --max-k 9`. **K=9: 6464 forms → 6464 classes
(0 missed merges, 0 failed) in 29.8 s.** No stack overflow.

**Bonus finding**: the K=9 audit compression ratio is **1.0** —
every one of the 6464 EML canonical forms at K=9 is also distinct
under the generated `kernel-faithful` + `kernel-approximate`
rulesets. This is consistent with K=1/3/5/7 (all 1.0 in the same
run) and contradicts the round-9 expectation that "approximate
rules find dozens of additional merges at K=7+". Either:
- The kernel rule generation is already finding every merge egglog
  can find at K ≤ 9 (i.e. kernel rules are complete for this range),
  or
- Both passes are missing the same merges (correlated incompleteness),
  in which case the audit is not actually probing kernel coverage
  at this K.

The K=11 audit (next runnable layer, ~50-60k forms expected)
should disambiguate. Now that the K=9 crash is fixed, K=11 audit
is runnable subject to the `max_forms` cap.

### 13.11 Structural reductions for the K=15 SAT encoding — analysis

**Context.** §13.7 measured the K=15 add target at 341 s wall-clock /
~5 GB RAM via per-shape parallel CaDiCaL; the monolithic encoding
OOMed at ~68 GB because every shape is encoded independently as a
flat lookup table (871 M implication clauses, ~78 B/clause). §13.9
item 4 (stream-into-CaDiCaL) tackles the **constant factor** —
~50 B/clause instead of 78 — but does not change the asymptotic
cost. The 871 M figure is itself derived from `C_7 · 4^8 · 31 =
28,114,944 · 31` and represents every (shape, leaf assignment, hash
bit) triple **without any pruning by canonical-form structure**.

This subsection inventories the structural levers that the leaf-
level encoding currently ignores. None of them are new theory — they
are direct consequences of how `canonical_eml` already works in
`crates/sat-explore/src/k5.rs:173`. The point is to make the levers
visible and quantify their expected reductions before committing
implementation effort.

#### 13.11.1 Diagnosis — why 871 M clauses is wasteful

The current encoding has three properties that prevent the SAT
solver from doing anything beyond table lookup:

1. **Leaf-level enumeration.** Variables are per-(leaf-position,
   alphabet-symbol). The 4^8 = 65,536 leaf assignments per shape are
   enumerated as 65,536 disjoint implications, even when many produce
   the same canonical form. The solver gains no compositional
   structure.
2. **Flat per-bit lookup.** Each (shape, leaves) tuple emits 31
   independent unit-like implications, one per hash bit. The solver
   sees 871 M small clauses, not 28 M structured constraints.
3. **No subtree-level deduplication.** A subtree that canonicalizes
   to a smaller-K form (e.g. `EML(0, 1) → 1`) is a *guaranteed
   redundant subtree*: any K-tree containing it has a strictly
   smaller K-tree with the same canonical form. The encoding emits
   clauses for these redundant tuples anyway.

The redundancy compounds because **K-minimality is recursive**: a
K-tree is K-minimal iff every recursive subtree is K-minimal for
its own size. The leaf-level encoding throws this invariant away.

#### 13.11.2 Lever 1 — bottom-up canonical-form compositionality

`canonical_eml(L, R)` at `k5.rs:173` is bottom-up: it consumes two
already-canonicalized `Canon` ASTs and returns the canonical form
of `EML(L, R)`. Crucially, **its output depends only on the
canonical forms of its arguments**, not on the raw shapes/leaves
that produced them. So for any K = 1 + K_L + K_R split:

```
canon(EML(L_raw, R_raw)) = canonical_eml(canon(L_raw), canon(R_raw))
```

This is a true compositional identity at the basis level. It is
**not** affected by the §13.5 outer-Sub-collapse measurement: that
killed MITM-by-narrowing at the `Sub(Exp(·), Ln(·))` level (61–73%
of outer Subs collapse), which would have required *inverting*
canonicalization. Lever 1 only requires *forward* composition,
which is unconditional.

**Consequence.** The K=15 search space at the canonical-form level
is exactly

  ⋃_{a+b=6} { canonical_eml(L, R) : L ∈ R_{2a+1}, R ∈ R_{2b+1} }

The number of distinct (L, R) pairs is Σ_{a+b=6} |R_{2a+1}| · |R_{2b+1}|.
The §13.10 K=9 audit (no missed merges, 6,464 distinct canonical
forms at K=9) and the §9.1 K=11 enumeration (172k raw → ~50–60k
distinct, per the round-9 stream A measurement) both confirm |R_k|
grows much slower than C_{(k-1)/2} · 4^{(k+1)/2}. Pre-computed |R_k|
tables would cap the K=15 candidate count at roughly
|R_13| · |R_1| · 2 + |R_11| · |R_3| · 2 + |R_9| · |R_5| · 2 + |R_7|² —
projected one to two orders of magnitude below 28 M, **subject to
the §13.11.6 measurement** that lands the actual numbers.

#### 13.11.3 Lever 2 — subtree K-minimality

A canonical form `c` reachable at K is **K-minimal** iff there is no
K' < K such that `c` is also reachable at K'. The K-minimal subset
of R_k is M_k := R_k ∖ (R_1 ∪ R_3 ∪ ⋯ ∪ R_{k-2}).

**Invariant.** A K-tree is K-minimal iff every recursive proper
subtree is K'-minimal for its own size K'. The contrapositive: if
any subtree's canonical form lives in some smaller R_{k'}, you can
replace that subtree with the smaller K'-tree witnessing it, getting
a strictly smaller K-tree for the same target canonical form.

**Connection to §13.5.** §13.5 measured K=11 outer-Sub collapse at
**64.85% total / 19.0% non-Undef**. The 19% is *exactly* the
fraction of K=11 *outer-roots* whose canonical form would have been
reachable at smaller K — i.e., 19% of K=11 (shape, leaves) tuples
are *non-K-minimal at the root*. Subtree K-minimality is the
recursive generalization: at every internal node of a K=15 tree,
the subtree there must be K'-minimal. The pruning compounds across
all 7 internal nodes.

**Consequence.** Replace the 28 M raw candidates with the subset
where every recursive subtree's canonical form is in M_{subtree_size}.
Lower bound on the surviving fraction (very loose, ignores
correlations): if 19% of K=11 outer-roots collapse, an independent
~19% collapse at each of the 7 internal nodes would prune to roughly
0.81^7 ≈ 22% of candidates. Empirically it will be lower because
collapses correlate (an Undef subtree forces a non-minimal outer),
so this is an upper bound on the *surviving* fraction. Subject to
§13.11.6 measurement.

#### 13.11.4 Lever 3 — zipper / one-hole context formulation

**SUPERSEDED — DROPPED 2026-05-23.** See §13.11.9 lever-3 verdict:
the d-fold composition of `canonical_eml` does not factor through a
finite-state transducer on an unbounded `Canon` alphabet, so χ_C
gains no compression at non-root cuts. The same canonicalization
collapse §13.5 measured backward applies forward at deeper cuts —
lever 3 spends the same constant at depth d instead of d=1.

**SUPERSEDED AGAIN — REVIVED 2026-05-23.** Both prior dismissals
relied on "Canon is unbounded so no finite-state transducer."
That argument is operationally false at any fixed K_max. Fixing
K_max ⇒ `Canon` is a finite ranked alphabet ⇒ R_K_max is recognized
by a bottom-up tree automaton over that alphabet ⇒ minimization
and suffix-sharing apply directly. See §13.11.13 for the corrected
framing (Lever 3-rev: offline-built FST/SFT registry of R_K_max,
queried in O(\|target\|) at search time).

A K-tree is equivalently a **context** `C[•]` with one hole at some
internal position `p` plus a **subtree** filling the hole. The
derivative ∂T of binary trees is well-known: T × ∂T enumerates
(filler, context) pairs. For our problem:

  K-tree at size K  ⇔  (C of size K − k_s with hole of size k_s,
                        S of size k_s)

where k_s ranges over odd sizes ≤ K. The root cut (p = root)
specializes to lever 1: C = `EML(•, R)` or `EML(L, •)` and S is
the chosen child.

**Why this is more than restating lever 1.** Pivoting at *any*
internal node, not just the root, lets meet-in-the-middle work
*deeper*. For each context shape, the partial canonicalization
"how does C[S] reduce as a function of S" is itself a precomputable
function — call it χ_C : Canon → Canon — because C's traversal
applies a fixed sequence of `canonical_eml` calls along the spine
from root to hole, with side-subtrees materialized. χ_C is **not**
generally invertible (that's what §13.5 killed), but it *can* be
forward-applied to enumerate `{χ_C(S) : S ∈ R_{k_s}}` for a single
C and look up the target in the resulting set.

**Consequence (constrained).** The depth-aware cut is only a win
over lever 1 when |R_{k_s}| and |contexts of size K − k_s| are
both small relative to the leaf-level enumeration. For K=15 with
k_s near K/2, the cut roughly balances both sides — projected
work ≈ √(28 M) ≈ 5 k pairs per context shape, times the count of
context shapes. Quantifying needs precomputed R_k *and* a context
enumeration; §13.11.6 covers the prerequisites.

#### 13.11.5 Lever 4 — symmetry breaking for symmetric targets

`EML` itself is non-commutative, so child-swap symmetry does not
apply to the SAT encoding directly. But the canonical vocabulary
introduces `Add` and `Mul` (both commutative) at K=7+, and many
reference targets (the K=15 `add` target `Add(Var0, Var1)`, the
K=17 `mul` target `Mul(Var0, Var1)`) are invariant under
`Var0 ↔ Var1` renaming.

**Two symmetry-breaking clauses, both safe:**

1. **Variable-rename symmetry.** For symmetric targets (statically
   detected), assert "Var0 appears at a position ≤ Var1's first
   position in tree-traversal order" via clauses over the
   `leaf_choice` literals. Halves the candidate count for these
   targets at zero algorithmic cost.
2. **Commutative-subtree ordering.** Inside the canonicalizer
   (not the SAT encoding): when `Add(a, b)` or `Mul(a, b)` is
   constructed, order children by canonical hash. Already true if
   `Canon` derives `Ord`; verify and pin in the `canonical_add` /
   `canonical_mul` paths.

These are independent of levers 1–3 and additive.

#### 13.11.6 Acceptance criteria & measurement plan

**Single measurement, four numbers.** Land
`crates/sat-explore/tests/r_k_inventory.rs` that enumerates K ∈ {1,
3, 5, 7, 9, 11} over the 4-element `ALL_WITH_VAR1` alphabet via
`build_tree_from_id` and reports per-K:

- **`raw_k`** = `C_{(k-1)/2} · 4^{(k+1)/2}` — the candidate count.
- **`|R_k|`** = distinct canonical forms at this K.
- **`|M_k|`** = `|R_k|` minus forms already in `R_{k-2} ∪ ⋯ ∪ R_1`
  (the K-minimal subset).
- **`subtree_minimal_k`** = fraction of (shape, leaves) tuples
  where *every* recursive proper subtree's canonical form is in
  `M_{subtree_size}`. This is the surviving fraction under lever 2
  pruning.

**Verdict bands** (apply to the K=11 row, which is the deepest
fast-to-enumerate K):

| `subtree_minimal_11` | Decision |
|---|---|
| > 0.5 | Lever 2 not worth the implementation cost; ship stream-into-CaDiCaL only |
| 0.1–0.5 | Lever 2 PROMOTE; implement as part of `encode_k15_for_shape` |
| < 0.1 | Levers 1 + 2 jointly PROMOTE; rewrite the K=15 SAT encoding form-level |

**Projection to K=15.** If `subtree_minimal_11 ≤ x`, the
expected reduction at K=15 is roughly `x^{(depth)}` where depth is
the number of recursive subtree positions (≈ 4 for K=15 trees
with mid-balanced shapes, up to 7 for fully-skewed). A
`subtree_minimal_11 = 0.25` would project to 28 M · 0.25^4 ≈
110 k candidates at K=15 — three orders of magnitude below the
current encoding.

**Effort.** Measurement: ~120 LoC + a few seconds runtime (K=11
enumeration is < 1 s, K=9 is < 100 ms). Reuses `build_tree_from_id`,
`Canon`, and `canonical_eml` verbatim — no new code in the
canonicalizer.

**Why not just enumerate at K=15.** 28 M candidates × 7-node
`Canon` ASTs ≈ ~3 GB of `Canon` storage if naively built. The
inventory test caps at K=11 (172 k candidates, ~10 MB) and projects
to K=15 via the subtree-minimal fraction. A K=15 confirmation
measurement is a follow-on once levers 1+2 are implemented.

#### 13.11.7 What this is NOT

- **Not MITM-by-narrowing** (§13.5 killed; this proposal never
  inverts canonicalization).
- **Not CNF-arithmetic encoding** (§12.4; that bit-blasts the hash
  recurrence into the solver — orthogonal and more expensive).
- **Not an attack on per-shape parallelism** (§13.6/§13.7; per-shape
  parallel still wins by 9.7× — 20×; levers 1+2 *compose* with per-
  shape parallel by reducing each shape's clause count).

#### 13.11.8 Round 14 additions

Two items added to §13.9 below:

- **Item 7 (added) — `|R_k|`/`|M_k|` inventory measurement** (cheap;
  blocks levers 1+2 sizing).
- **Item 8 (added) — Subtree K-minimality pruning in
  `encode_k15_for_shape`** (gated on item 7's `subtree_minimal_11`
  band).

Levers 3 (zipper) and 4 (symmetry) are not on the Round 14 plan;
they are followups once 1+2 land. See §13.11.9 for the parallel
deep-dive verdicts that revise lever 3 to DROP and split lever 4
into a soundness probe (immediate) + lex-leader clauses (deferred).

#### 13.11.9 Parallel deep-dive synthesis (2026-05-23)

Four research agents ran in parallel — one per lever — surveying the
2019–2025 program-synthesis, equality-saturation, and SAT-symmetry-
breaking literature plus this codebase. Three of four verdicts moved.

**Lever 1 — REFRAMED.** The 2.8× form-pair reduction is *enumeration*
speedup, not SAT-solver speedup. CDCL gains from cross-clause unit
propagation; the form-level encoding still emits ~10 M independent
`(form_id_L, form_id_R) → hash_bit_i` implications. Cf. Boolean
Equi-Propagation (Metodi et al., arXiv:1402.0568) — structural
sharing across clauses is what gives SAT leverage. **Recommendation:
drop SAT for the form-pair stage entirely; use the frontier-DP
infrastructure (§10.13 `--dump-registry`) to do pure GPU enumeration.**
SAT remains relevant only for the bit-blasted hash-arithmetic
encoding (§12.4) at K ≥ 17 where R_k overflows host RAM. Direct
precedent: **Smith & Albarghouthi, "Program Synthesis with
Equivalence Reduction," VMCAI 2019** — explicit soundness proof for
"only search programs in normal form" *without requiring confluence*,
exactly our setup with hand-written `canonical_eml`.

**Lever 2 — CONFIRMED PROMOTE; design refined.** Subtree K-minimality
is the Bellman principle of optimality specialized to size-bounded
term synthesis; its program-synthesis incarnation is **observational
equivalence reduction (OER)** as formalized in Albarghouthi/Gulwani/
Udupa (2013) and operationalized in **Probe** (Barke/Peleg/Polikarpova,
OOPSLA 2020). Our `R_k` plays the role of Probe's "bank"; `M_k`
plays the role of Probe's "novel-at-size-k" frontier. Two encoding
choices:

- **(a) Rust pre-filter**: walk `build_tree_from_id`'s recursive
  unranking, look up each subtree-canon against `M_{slot_K}`, skip
  emitting clauses for failing tuples. ~80 LoC including memoization.
- **(b) SAT auxiliary variables**: per-subtree-position auxiliaries
  with linking clauses across slots. *Adds* clauses; only beneficial
  for monolithic re-encoding with cross-shape propagation, which
  §13.7 already showed is infeasible (per-shape parallel disjoints
  shapes).

**Recommendation: option (a) strictly dominates** given per-shape
parallel is shipped. Projected per-shape solve time 16 s → ~6 s,
K=15 add total 341 s → ~125 s. The §13.5 vs §13.11 reconciliation
holds: §13.5 measured *root-only* outer-Sub-collapse (the operator
that needed *backward* inversion); lever 2 is *forward* subterm
filtering at every recursive position. Both numbers are correctly
measuring their respective targets and are not in conflict — the
within-K canonical-form collapse (|M_k|/|R_k| ≈ 0.99 *combined with*
many raw tuples mapping to the same canon) is what lever 2 prunes.

**Lever 3 — DROP (revised from "deferred follow-on").** The agent's
structural argument: for χ_C to compress over non-root cuts, the
d-fold composition of `canonical_eml` would need to factor through
a finite-state transducer on `Canon`. But |R_k| grows ~10× per K and
side-subtrees recurse into the same enumeration; closure-under-
composition for tree transducers (Comon et al., *Tree Automata
Techniques and Applications*, §6) does not deliver compression
over an unbounded ranked alphabet. The same canonicalization collapse
that §13.5 measured backward applies forward at deeper cuts —
lever 3 just spends the same constant at depth d instead of d=1.
**No published precedent** for exact MITM at non-root cut points in
tree synthesis. **Verdict: DROP and remove from §13.11.4 followup
list. Add SUPERSEDED banner in §13.11.4.**

**Lever 4 — SPLIT.** Two distinct subcases:

- **Part A — Child-sort in `canonical_add` / `canonical_mul`.** The
  current canonicalizer constructs `Canon::Add(Box::new(a),
  Box::new(b))` preserving argument order. Since `Add`/`Mul` are
  mathematically commutative but no kernel rule enforces it, the
  polynomial hash distinguishes `Add(Var0, Var1)` from
  `Add(Var1, Var0)` — a possible coverage gap for symmetric targets.

  **MEASURED — 2026-05-23, i9-13900K** (`tests/add_commute_probe.rs`):

  | Pair | Canon hash (left) | Canon hash (right) | Equal? |
  |---|---|---|---|
  | `Add(Var0, Var1)` vs `Add(Var1, Var0)` | 88,661,007 | 87,874,575 | NO |
  | `Mul(Var0, Var1)` vs `Mul(Var1, Var0)` | 88,005,647 | 87,219,215 | NO |

  Plus: `standard_rules.cuh:418–509` review confirms **no commutativity
  rule** for `Add`/`Mul` — all `Add*` rules are positional patterns
  (`AddIdentity` matches `Add(0, x)` only, `AddNegInfX` matches
  `Add(-∞, x)` only, etc.). The kernel theory is *deliberately
  positional*: argument ordering is determined by which kernel
  rewrite produced the `Add` node, not by a child-sort
  normalization. So this is **not** an unsoundness — it's a
  semantic choice. **But** for SAT synthesis whose target is one
  specific canonical form, the choice is consequential: SAT
  targeting `Add(Var0, Var1)` cannot find a tree that canonicalizes
  to `Add(Var1, Var0)`.

  **Vacuity check (PENDING).** For the K=15 add reference target,
  the only K=15-witness path is the `SubXSubZeroY` rewrite firing
  on a specific structural pattern, which determines the resulting
  `Add` ordering. Whether *any other* K=15 tree canonicalizes to
  `Add(Var1, Var0)` is unknown — answering needs the form-pair
  enumeration (item 9). If no such tree exists, the coverage gap
  is vacuous at K=15; the same question reopens at K=17 for `mul`.

  **Three mitigation options:**

  1. **Child-sort in `canonical_add` / `canonical_mul`** (sort by
     `(a.hash(), b.hash())`). Pros: closes the gap; shrinks |R_k|.
     Cons: changes target hashes everywhere, requires re-running
     the §13.11.6 inventory (cheap) AND the GPU frontier-DP
     measurements that anchor `|R_17|` (expensive). Forces a
     coordinated bump across `sat-explore`, `gpu-search`'s kernel
     vocabulary, and the egglog audit oracle.
  2. **SAT-side dual-target.** For symmetric targets, OR together
     the constraint `tree_hash == hash(Add(Var0, Var1))` with
     `tree_hash == hash(Add(Var1, Var0))` via a Tseitin disjunction.
     Doubles the unit-clause count for the target (62 hash-bit
     units instead of 31). Localized to the SAT encoding; doesn't
     touch the canonicalizer.
  3. **Document and gate on the vacuity check.** Wait until item 9
     (form-pair enumeration) tells us whether any K=15 tree
     produces the swapped ordering. If none, skip mitigation; if
     some, choose between (1) and (2) based on whether the
     project's other consumers (gpu-search kernels, audit oracle)
     can absorb the canonical-vocabulary change.

  **Recommendation: option 3.** The fix is not blocking — the K=15
  add measurement already succeeded — and the right answer
  depends on the form-pair enumeration's empirical findings.
  Re-evaluate after item 9 lands.
- **Part B — Lex-leader clauses for swap-symmetric targets.** For
  targets in the symmetric group's orbit (`Add(Var0, Var1)`,
  `Mul(Var0, Var1)`), the symmetry group is S₂ acting via
  Var0↔Var1. Per Walsh "Breaking Value Symmetry" / Crawford-Ginsberg,
  a *single-generator-of-order-2* lex-leader chain costs ~24 ternary
  clauses (NOT C(8,2)=28 binary), removing half the search space.
  **Do NOT integrate BreakID / Satsuma / saucy** — those tools
  target structured row/column groups of size 10⁶+, and the FFI
  overhead would dwarf the win on an S₂ symmetry. Hand-roll the
  ~24 clauses against `leaf_choice[pos][Var0_idx]` and
  `leaf_choice[pos][Var1_idx]` literals. Expected K=15 add wall-
  clock 341 s → ~170 s on its own; defer until items 8 + 9 land
  so the wall-clock contribution is measurable in isolation.

**Revised Round 14 plan** (updates §13.9 below):

- **Item 7** (`R_k` inventory) — **DONE** via §13.11.6 MEASURED.
- **Item 8** (subtree K-minimality pre-filter) — **PROMOTE, design
  per §13.11.9 lever 2 (a)**.
- **NEW Item 9 — Form-pair GPU enumeration via `frontier
  --dump-registry`.** Reuse the §10.13 dump-registry plan but
  consume it from `crates/sat-explore` to side-step the SAT-leverage
  trap identified by the lever-1 agent. Cite Smith/Albarghouthi
  VMCAI 2019 as methodological precedent.
- **NEW Item 10 — Add/Mul commutativity coverage probe.** Lever 4
  Part A; cheap (~20 LoC test) and gates everything downstream.
- **NEW Item 11 — Lex-leader clauses for swap-symmetric targets.**
  Lever 4 Part B; deferred behind items 8 + 9 so its 1.5–2× win is
  attributable.

Lever 3 (zipper) is **dropped** from the followup list.

#### MEASURED — 2026-05-23, i9-13900K (release-profile test)

Inventory landed at `crates/sat-explore/tests/r_k_inventory.rs`,
runtime 3.9 s on the i9-13900K (K=13 dominates).

| K  | raw_k       | \|R_k\|   | \|M_k\|   | collapse | subtree-min% |
|----|-------------|-----------|-----------|----------|--------------|
| 1  | 4           | 4         | 4         | 0        | 100.0% |
| 3  | 16          | 13        | 13        | 0        | 100.0% |
| 5  | 128         | 85        | 83        | 2        | 100.0% |
| 7  | 1,280       | 722       | 715       | 7        |  71.9% |
| 9  | 14,336      | 7,010     | 6,952     | 58       |  58.8% |
| 11 | 172,032     | 72,950    | 72,407    | 543      |  50.0% |
| 13 | 2,162,688   | 795,672   | 789,919   | 5,753    |  43.0% |

**Subtree-min% trend**: 71.9% (K=7) → 58.8% (K=9) → 50.0% (K=11) →
43.0% (K=13). The decline is slowing — 13.1pp from K=7→9, 8.8pp
K=9→11, 7.0pp K=11→13. **Geometric extrapolation projects K=15
≈ 37%**, i.e. ~63% of K=15 (shape, leaves) tuples would be pruned
by lever 2, a 2.7× clause-count reduction (871 M → ~320 M monolithic;
per-shape parallel preserved).

**|R_k| growth** measured: 4 → 13 → 85 → 722 → 7,010 → 72,950 →
795,672. The per-K ratio drops 6.5× → 8.5× → 10.9× → 10.4× → 10.9×,
implying |R_15| ≈ ~8 M projected. The lever-1 form-level enumeration
count at K=15 is then

  Σ_{K_L+K_R=14, both odd} \|R_{K_L}\| · \|R_{K_R}\|
  ≈ 2 · 4 · 795,672 + 2 · 13 · 72,950 + 2 · 85 · 7,010 + 722²
  ≈ 6.37 M + 1.90 M + 1.19 M + 0.52 M
  ≈ **9.98 M form-pairs**

vs 28 M raw tuples — a 2.8× reduction at form level alone. Combined
with lever 2 (subtree K-minimality at the form-pair level, expected
~63% prune via the K=15 projection): **~3.7 M form-pairs at K=15**,
a 7.6× total reduction from raw.

**|M_k| / |R_k| ≈ 0.99** at every measured K: nearly every canonical
form first observed at K is *not* reachable at any K' < K. This means
**most of lever 2's pruning value comes from within-K redundancy
(many raw tuples collapsing to the same canonical form), not from
forms appearing at lower K**. The §13.5 outer-Sub-collapse rate
(19% non-Undef at K=11) is consistent: it measures a different
slice — the *root* of each tuple — whereas subtree-min% measures
all 4 internal non-root positions in a K=11 tree.

**Verdict revision (§13.11.6 bands):**
- K=11 measured `subtree_minimal_11 = 50.0%` sits exactly at the
  band boundary; K=13 measured `subtree_minimal_13 = 43.0%` lands
  inside the PROMOTE band, and projected K=15 ≈ 37% confirms
  "lever 1+2 jointly PROMOTE" — the projection is no longer
  load-bearing because K=13 already cleared the band on its own.
- **lever 2 PROMOTE for K ≥ 13.** Implement via a structural pre-
  filter in `encode_k15_for_shape` that walks the shape's recursive
  unranking and skips emitting clauses for any (shape, leaves) tuple
  whose recursive subtree-K-minimality fails. Memoize the per-(slot
  K, subtree raw signature) decision.
- **lever 1 PROMOTE in parallel**: surface frontier-DP's `R_k`
  hash tables to `sat-explore` as a one-shot precomputation step
  (or recompute via `enumerate_at`). The form-level enumeration
  reduces the candidate pool 3× before any SAT machinery runs.
- **Composition is unmeasured.** Lever 1 + lever 2 likely overlap;
  the projected 10× combined reduction assumes independence. A
  follow-on measurement should land both together and report the
  actual combined clause count.

**Open question.** SAT atop a form-level encoding (lever 1) buys
unit propagation across the form-id variables only if the encoding
gives the solver structured constraints, not a flat lookup. The
naive form-level encoding still emits 31 clauses per form-pair —
just fewer form-pairs. Genuine SAT-side leverage requires the lever-3
zipper formulation or the §12.4 bit-blasted hash arithmetic, both
deferred.

#### 13.11.10 Adversarial verification round (2026-05-23)

Four verification agents re-checked §13.11.9 adversarially. Findings:

**Lever 1 corrections.**

- **REFUTED**: "Smith & Albarghouthi VMCAI 2019 proves soundness
  *without* confluence." The paper explicitly *constructs* a
  confluent, terminating TRS via Knuth-Bendix-style completion and
  proves soundness *given* confluence. Our use is still defensible
  (`canonical_eml` is a confluent function by construction — it
  returns a single `Canon` for any inputs), but the framing should
  be "Smith/Albarghouthi 2019 establishes the methodology; our
  hand-written canonicalizer provides the confluent-canonicalizer
  assumption directly rather than via completion."
- **MISSED**: Pumpkin's K=11 4.93× win (§13.3) is from **Lazy
  Clause Generation** (Stuckey, CP 2007) + table-propagator GAC
  explanations (Compact-Table, Demeulenaere et al. 2016), *not*
  generic CDCL. So the "drop SAT for form-pair stage" recommendation
  is overbroad: drop pure CDCL but **keep Pumpkin (and other LCG
  CP solvers) under evaluation** — their table propagators may
  extract leverage from form-level structure that CDCL cannot.
- **MISSED**: Albarghouthi/Udupa 2013 is the original observational-
  equivalence prior art (predates EUSolver and Probe); Park et al.
  POPL 2021 "Combining Top-Down Propagation and Bottom-Up
  Enumeration" and Lee et al. PACMPL 2024 "Automating Pruning in
  Top-Down Enumeration ... Monotonic Semantics" are more direct
  precedent than the agent cited.
- **CONFIRMED**: Probe OOPSLA 2020, SmoothE ASPLOS 2025 Best Paper,
  EUSolver TACAS 2017, Boolean Equi-Propagation arXiv:1402.0568
  (citation defensible in spirit if not exact phrasing).
- **CONFIRMED**: `egg::EClass.nodes` and egglog `(extract :variants
  N)` *do* enumerate variants per e-class, but neither is scalable
  to our |R_13| = 795 k. "No scalable enumeration" survives.

**Lever 2 corrections.**

- **REFUTED**: Same Smith/Albarghouthi confluence issue as lever 1.
- **REFUTED**: "~80 LoC" implementation estimate is low-balled.
  Realistic: **~150–200 LoC** including `M_k` precomputation,
  memoization keyed on `(slot_K, subtree_raw_signature)`, and
  wiring into `encode_k15_for_shape`. `r_k_inventory.rs` is already
  ~115 LoC for just the measurement.
- **CONFIRMED**: §13.5 (root-only outer-Sub collapse) vs §13.11
  (every recursive non-root position) reconciliation. Numerical
  sanity at K=11: 60,465 Sub-rooted × 0.65 ≈ 39 k collapsed roots;
  172 k tuples × 0.50 = 86 k non-subtree-minimal total. The latter
  strictly contains the former (root non-minimality implies tuple
  non-minimality), 86 k > 39 k holds.
- **CONFIRMED**: Bellman framing acceptable (cited in optimal-
  synthesis-via-AI literature); Probe's bank maps to our R_k when
  costs = sizes (qualified mapping, not literal identity).
- **MISSED**: BUSTLE (Odena et al. arXiv:2007.14381, 2020); Ji et
  al. POPL 2024 "Efficient Bottom-Up Synthesis with Local
  Variables"; Ameen-Lelis 2023 "Best-First Bottom-Up Search"
  (arXiv:2310.04327) — the last generalizes Probe's cost-indexed
  bank and is directly relevant.

**Lever 3 corrections.**

- **REFUTED**: "TATA §6 proves impossibility." Comon et al. treat
  *finite ranked alphabets*; the |R_k| unboundedness argument is
  information-theoretic, not tree-transducer-theoretic. TATA
  citation is **decorative, not load-bearing**.
- **WEAKENED**: "No published precedent for non-root MITM" is too
  strong. **Bansal-Aiken 2006** superoptimizer uses a fingerprint
  hashtable for instruction-sequence MITM — a close cousin at a
  different granularity. The accurate claim is "no precedent for
  *tree-shaped* synthesis at non-root cuts".
- **REFUTED**: "~150 LoC + 30 s" experiment cost. Honest: **~400
  LoC + multi-GB RAM + 5–15 min** to tabulate χ_C(context, subtree)
  at d=2.
- **CONFIRMED**: Amy-Maslov cuts strictly at root. Lever 1 already
  exploits forward χ_C via subtree-K-minimality. **DROP survives,
  but for *redundancy with lever 1*, not for structural
  impossibility.**

**Lever 4 corrections — MAJOR REVISION.**

The original lever 4 agent only inspected `standard_rules.cuh`.
Code re-read of the GPU kernel intern path shows:

```cpp
// crates/gpu-search/build.rs:876-877  (generated)
struct Add : BinaryKind<finite_t, commutative_t> { ... };
struct Mul : BinaryKind<finite_t, commutative_t> { ... };

// crates/gpu-search/src/backend/gpu/pool_machine.cuh:141-149
if constexpr (K::is_commutative) {
    if (Policy::commutative_needs_swap(c1.disc(), a, c2.disc(), b)) {
        uint8_t t = a; a = b; b = t;
    }
}

// build.rs:916-921  (generated)
constexpr bool commutative_needs_swap(uint8_t a_disc, uint8_t a_idx,
                                       uint8_t b_disc, uint8_t b_idx) {
    const uint8_t a_pri = priority_of_disc(a_disc);
    const uint8_t b_pri = priority_of_disc(b_disc);
    return (a_pri > b_pri) || (a_pri == b_pri && a_idx > b_idx);
}
```

The GPU kernel **does child-sort `Add`/`Mul` at intern time** by
`(priority, pool_idx)`. Var0 (pool idx low) < Var1 (pool idx
higher) within the priority-2 band, so both `Add(Var0, Var1)` and
`Add(Var1, Var0)` canonicalize to **the same** form: `Add(Var0,
Var1)`.

**The sat-explore Rust mirror in `canonical_add` (`k5.rs:344`) /
`canonical_mul` (`k5.rs:306`) does NOT replicate this.** Both
construct `Canon::Add(Box::new(a), Box::new(b))` preserving caller
order. **This is a mirror/kernel drift bug**, not the "deliberate
semantic choice" that §13.11.9 lever 4 Part A claimed.

**The §13.11.9 lever 4 Part A MEASURED block's claim "not unsoundness
— semantic choice" is SUPERSEDED. The real status: confirmed
mirror/kernel drift; fix is a one-shot mirror update.**

The fix is small: add `if commutative_needs_swap_canon(&a, &b) {
std::mem::swap(&mut a, &mut b); }` at the start of
`canonical_add`/`canonical_mul`. The Rust `commutative_needs_swap_canon`
mirrors the kernel's priority table over `Canon` variants. Plus
a deterministic tiebreaker within the priority-3 compound band —
the canonical hash is the natural choice (the kernel uses pool idx
which is insertion-order; the mirror can use hash because it gives
a stable comparator).

**Effort**: 10–20 LoC + re-run of `r_k_inventory.rs` (numbers will
shrink) + re-run of the K=15 add test (target hash unchanged because
`Add(Var0, Var1)` is already the canonical ordering, but the
canonicalization path covers more inputs after the fix).

**Other lever 4 corrections.**

- **REFUTED**: "~24 chained ternary clauses for single-generator-
  order-2 lex-leader" was hand-waved. Walsh CP 2007 §3's derivation
  was not actually checked; the exact clause count for our
  `leaf_choice[pos][·]` literal layout (8 positions × 4-element
  alphabet) needs rigorous derivation before commitment.
- **CONFIRMED**: Crawford-Ginsberg-Luks-Roy KR'96 (4 authors); Walsh
  CP 2007 / arXiv:0903.0465; BreakID Devriendt et al. 2016; Satsuma
  SAT 2024.
- **MISSED**: Sakallah, "Symmetry and Satisfiability", *Handbook of
  Satisfiability* 2nd ed. ch. 13 (2021) is the standard reference.
  Cohen/Jefferson/Jeavons/Petrie/Smith CP 2005 "Symmetry Definitions
  for CSPs" distinguishes solution- vs constraint-symmetry.

#### 13.11.11 Final round-14 plan revision (post-verification)

Item 12 added; items renumbered as below. Item 12 is now the
binding next step because every downstream lever sits on top of
the canonicalizer mirror.

| # | Item | Status | Effort | Reason |
|---|------|--------|--------|--------|
| 7 | `R_k`/`M_k`/subtree-min% inventory | **DONE** (§13.11.6) | (done) | (done) |
| 10 | Add/Mul commutativity probe | **DONE — BUG CONFIRMED** (§13.11.10) | (done) | identifies drift |
| **12** | **Mirror Add/Mul child-sort fix** (per §13.11.10 lever 4 Part A revised) | **PROMOTE — DO FIRST** | 10–20 LoC + test re-run | soundness; blocks 8 |
| 8 | Subtree K-minimality pre-filter (revised LoC) | PROMOTE | ~150–200 LoC | depends on 12; –2.7× clauses |
| 9 | Form-pair GPU enumeration via `frontier --dump-registry` | PROMOTE | larger spike | drops pure CDCL; **add Pumpkin to bench-set** |
| 11 | Lex-leader clauses for swap-symmetric targets | PROMOTE-but-gated | small | 1.5–2× standalone; behind 8+9 |
| — | Pumpkin K=15 bench (§13.9 item 1) | **expand**: run both leaf-level AND form-level | small | LCG/table-propagator may exploit form-level structure |
| — | Stream-into-CaDiCaL encoding (§13.9 item 4) | unchanged | half-day | constant-factor win |
| — | Lever 3 (zipper / non-root MITM) | **DROPPED** | — | redundant with lever 1; not impossibility |

#### 13.11.12 Item 12 implementation result — MEASURED 2026-05-23

Landed `commutative_needs_swap` mirror in `crates/sat-explore/src/k5.rs`
(~30 LoC including helpers + comments; pre-swap added to both
`canonical_add` and `canonical_mul`). Test updates:
`tests/add_commute_probe.rs` flipped its "does-not-sort-children"
assertions to "sorts-children-post-fix" and added
`canonical_add_compound_vs_atom_priority` regression coverage.

**Post-fix inventory** (`tests/r_k_inventory.rs`, 4.0 s):

| K  | raw_k       | \|R_k\| pre → post  | \|M_k\| pre → post  | subtree-min% |
|----|-------------|---------------------|---------------------|--------------|
| 1  | 4           | 4         (=)       | 4         (=)       | 100.0% (=)   |
| 3  | 16          | 13        (=)       | 13        (=)       | 100.0% (=)   |
| 5  | 128         | 85        (=)       | 83        (=)       | 100.0% (=)   |
| 7  | 1,280       | 722       (=)       | 715       (=)       |  71.9% (=)   |
| 9  | 14,336      | 7,010     (=)       | 6,952     (=)       |  58.8% (=)   |
| 11 | 172,032     | 72,950 → **72,946** | 72,407 → **72,403** |  50.0% (=)   |
| 13 | 2,162,688   | 795,672 → **795,592** | 789,919 → **789,839** |  43.0% (=) |

**Finding 1 — change is real but tiny.** |R_11| shrinks by 4 forms,
|R_13| by 80. Lever-4 agent's "~10–15%" projection was off by two
orders of magnitude. **Reason**: `Add`/`Mul` nodes only enter the
canonical vocabulary at K≥7 via specific rewrites (`SubXSubZeroY`
for `Add`, `SubLnLn` for `Mul`), and most K=11/13 canonical forms
don't contain a top-level `Add`/`Mul` whose children both have
priority ≥ 1. The structural fix is correct; its observable
side-effect on |R_k| is just small.

**Finding 2 — subtree-min% unchanged.** 50.0% at K=11 and 43.0% at
K=13 hold to the displayed precision. Lever-2 pruning estimates
(§13.11.6) are not affected by the mirror fix.

**Finding 3 — K=15 add reference still canonicalizes correctly.**
`tests/k15_add.rs::k15_add_reference_canonicalizes` passes
unchanged. The `target_add_hash()` value is unaffected because
`Add(Var0, Var1)` is already in canonical order (Var0 has lower
polynomial hash in the priority-2 band, so `commutative_needs_swap`
returns false for that input).

**Finding 4 — form-pair count at K=15 essentially unchanged.**
Recomputed:
- (1,13)/(13,1): 4·795,592 ≈ 3.18 M each
- (3,11)/(11,3): 13·72,946 ≈ 948 k each
- (5,9)/(9,5):   85·7,010 ≈ 596 k each
- (7,7):         722² = 521 k
- Total **9.97 M form-pairs** (was 9.98 M); the 7.6× reduction-from-
  raw projection holds.

**Status of remaining items.** With item 12 closed, lever 2 (item
8) is unblocked. The next concrete work is the structural pre-filter
in `encode_k15_for_shape` per §13.11.9 lever 2 design (option (a)
Rust pre-filter; ~150–200 LoC).

**Finding 5 — K=15 add post-fix: validates the coverage analysis
empirically.** Background re-run of
`tests/k15_add_per_shape_parallel.rs` after the mirror fix:

| Metric | Pre-fix (§13.7) | Post-fix (§13.11.12) | Δ |
|---|---|---|---|
| Wall-clock | 341.0 s | **266.96 s** | **–22%** |
| Shape id | 210 | 210 | (same) |
| Leaves | `[One, One, Var0, One, NegInf, Var1, One, One]` | **`[One, One, Var1, One, NegInf, Var0, One, One]`** | **Var0/Var1 swapped at positions 2 and 5** |
| Verification | PASS | PASS | (same) |

The returned tree's leaf assignment **differs from the reference**
at positions 2 and 5 (Var0↔Var1 swapped); the canonical form is
still `Add(Var0, Var1)`. **Pre-fix, this branch of the search space
would have hashed to `Add(Var1, Var0)` and been rejected; post-fix,
the child-sort in `canonical_add` normalizes both branches to the
same target hash.** The 22% wall-clock improvement is consistent
with the SAT solver finding *some* satisfying assignment earlier
because the satisfying-set is now larger (multiple Var0/Var1
assignments at internal leaves now produce the target hash, where
previously only the reference's specific assignment did).

This is concrete empirical evidence that **the §13.11.10 coverage
gap was non-vacuous at K=15**, not a hypothetical concern. The
mirror fix (item 12) is correctness-load-bearing, not just
defensive.

#### 13.11.13 Lever 3-rev — FST / Symbolic-Automaton registry (REVIVED)

**Both prior dismissals (§13.11.9 Lever 3, §13.11.10 Lever-3
correction) were wrong on the load-bearing premise.** Three pointers
make this clear:

- **BurntSushi's `fst` crate** (the lobsters "3 GB SQLite → 10 MB
  FST" thread): byte-keyed FST/DAWG with shared prefixes and
  suffixes, built offline once, queried in O(\|key\|) at runtime,
  zero-copy. Compression source is purely *structural sharing in
  the data*, not algorithmic cleverness.
- **Simon Tatham, "Aperiodic tilings: follow-up"** (chiark.greenend
  blog): bounded-context tree transducers built via
  "equivalence-class-based state-machine construction" — symbolic,
  not geometric. Handles previously-intractable tilings (P3 whole-
  tile Penrose system the author "gave up on trying to make a state
  machine for at all"). Iterative construction with completeness
  check.
- **Veanes et al., "Automata Modulo Theories"** (CACM,
  symbolic-finite-automaton / symbolic-finite-transducer line of
  work): transition predicates over rich alphabets via a decidable
  background theory; preserves composition closure, intersection
  closure, decidable equivalence.

These converge on the same operational claim: **for any FIXED
K_max, `Canon` is a finite ranked alphabet**. `R_{K_max} := ∪_{k ≤
K_max} R_k` is a finite tree language. A bottom-up tree automaton
recognizes it, minimization is well-defined, and the resulting
state graph admits the same suffix-sharing compression an FST
exploits. The "Canon is unbounded ⇒ no transducer" argument I
relied on in §13.11.9/10 holds only asymptotically; it does not
constrain any fixed-K build.

**The correct framing.**

**Lever 3-rev — Offline-built FST registry of R_K_max.**

- *Build phase* (one-shot, offline). Enumerate R_1, R_3, …, R_K_max
  via the existing frontier-DP/inventory machinery. For each
  canonical form, emit a deterministic byte serialization (post-
  order traversal with operator discriminants and leaf indices).
  Feed to BurntSushi's `fst::MapBuilder` or apply a tree-automaton
  minimization (Brainerd 1969; Kanellakis-Smolka bisimulation) to
  produce a minimal FST. Compression source: subtree sharing
  (CLAUDE.md anchor: "Subtree-sharing density at K=13/15/17: 100%
  EXACT") — every canonical form at K shares subtrees with
  smaller-K canonical forms, so the FST's state graph reuses these
  aggressively.
- *Query phase* (per-target, fast). Given a target canonical form
  T, walk the FST in O(\|T\|) bytes. If accepted, the stored value
  yields the smallest-K witness. **Replaces SAT search entirely**
  for any target in R_K_max.
- *Per-target operator-class filtering.* For rare-root targets
  (Add: 0.07% of K=13, Mul: 3 forms at K=13, Recip: 0.79%), the
  FST naturally segregates these subsets and returns hits in O(1)
  after the O(\|T\|) walk. The §13.11.12 "hardness gradient" stops
  mattering at query time because *every* target is O(\|T\|).

**Why this is NOT the same as §10.13's `--dump-registry` plan.**
§10.13 specifies SQLite as the registry's storage format. The
3 GB → 10 MB lobsters result demonstrates that *FST is the right
storage format*, not SQLite — 300× compression for typical sharing
densities, more for our setting (100% subtree sharing at K=13+).
Lever 3-rev = §10.13 dump-registry **with FST as the storage and
query layer**. Treat §10.13 as superseded by Lever 3-rev for the
storage axis.

**Why this is NOT redundant with Lever 1.** Lever 1's form-pair
enumeration is *one-shot per target* — every search re-walks the
form-pair table. Lever 3-rev *amortizes the enumeration across all
future queries*: pay O(\|R_K_max\|) once, then O(\|T\|) per query
forever. For the 20+ reductions.csv targets, this is a
20+×-amortized win on top of any per-target speedup.

**Relationship to Tatham's equivalence-class construction.**
Tatham's algorithm for aperiodic-tiling FSTs:
1. Generate a corpus of finite adjacency-pair strings.
2. Find state equivalences by checking that pairs behave
   identically under the transition relation.
3. Iterate the corpus depth until a completeness check passes.

The direct analog for our problem:
1. Generate the corpus of canonical-form pairs
   `(L, R, canonical_eml(L, R))` for L, R ∈ R_{k} at small k.
2. Merge tree-automaton states whose right-quotients under
   `canonical_eml` are equal.
3. Iterate k until the per-K state count stabilizes.

The "completeness check" is whether all required reductions.csv
targets are recognized. Per CLAUDE.md, only 8 reference targets are
in the registry today; covering them at K ≤ 17 is the de facto
goal.

**Acceptance criteria / Round-14 Item 15 prototype.**

`fst` crate added to `crates/sat-explore/Cargo.toml`. Build an
`fst_registry_prototype` test that:

1. Reuses `enumerate_at` from `r_k_inventory.rs` to enumerate
   R_1 ∪ R_3 ∪ … ∪ R_11 (870k forms total — already measured in
   §13.11.6).
2. Serializes each Canon AST to a byte string (post-order: leaf
   indices and operator discriminants).
3. Sorts the byte strings (FST construction requires lex-sorted
   keys).
4. Builds an `fst::MapBuilder<Vec<u8>>` mapping `byte_serialization
   → witness_index`. Witness index = enumeration-order ID; the
   witness arena can be a second file or be built later.
5. Reports byte size of the FST, the byte size of the naive
   serialization (sum of all keys), and the compression ratio.
6. Spot-checks query latency: 1000 random target lookups,
   wall-clock per query.

**Verdict bands:**

| FST size / naive size | Decision |
|---|---|
| < 0.05 (>20× compression) | **LEVER 3-rev PROMOTE — primary K=15+ scaling path** |
| 0.05–0.20 (5–20×) | PROMOTE, but budget K=17 RAM separately |
| 0.20–0.50 (2–5×) | TRACK; FST alone insufficient, need additional structural compression |
| > 0.50 | DROP again (this time for real) |

**Effort.** ~100 LoC prototype on top of existing `r_k_inventory.rs`.
Build time ~seconds for R_11. If verdict band lands in the top two
slots, scope the K=13 build (estimate: ~30 s build, low MB output)
as the next milestone, then K=15 (estimate: ~10 min build,
projected <500 MB output).

**Honest acknowledgment.** The §13.11.9 first-round agent's TATA
§6 citation, §13.11.10 verification-round agent's "Bansal-Aiken
fingerprint is the closest counter-precedent, but no precedent for
tree-shaped synthesis," and my own framing of "redundant with
Lever 1" all missed the FST construction. The dismissals were
internally consistent but rested on the wrong question — "can we
compress χ_C compositionally?" — when the right question was
"can we amortize the enumeration via an offline-built lookup
structure?" That FSTs do this *for byte sequences* is well-known
(the lobsters result is famous in the Rust ecosystem); the
*tree-shaped* analog for canonical-form registries is the direct
generalization.

Round 14 plan addition:

| # | Item | Status |
|---|------|--------|
| 15 | FST-registry prototype for R_11 (per §13.11.13) | **DONE — see MEASURED block below** |

Item 15 takes precedence over item 9 (form-pair GPU enumeration
via `frontier --dump-registry`) because if the FST compression
ratio is favorable, item 9's value collapses into "use FST as the
storage format" rather than requiring a separate dump-registry
implementation.

#### MEASURED — 2026-05-23, i9-13900K (`tests/fst_registry_prototype.rs`)

| K_max | distinct forms | naive bytes | FST bytes | compression | query |
|---|---|---|---|---|---|
| 11 | 80,170 | 1.17 MB | **6.5 KB** | **187.8×** | 186 ns/query |
| 13 | 870,009 | 15.22 MB | **17.8 KB** | **894.5×** | 307 ns/query |

**Compression ratio *improves* with K** — from 187× (K=11) to 894×
(K=13). The mechanism is the 100% subtree sharing anchor: as K
grows, each new canonical form is mostly composed of subtrees
already present at smaller K, so the FST's existing state graph
absorbs new entries with very few additional bytes. The R_1..R_13
FST is **17.8 KB total** for 870,009 distinct canonical forms — an
average of **20 bits per form**, including the lookup-index value.

**Query latency** is ~300 ns at R_13 scale — six to seven orders
of magnitude faster than the 267 s K=15 SAT solve. For all 20
`reductions.csv` targets combined, total query time would be ~6 µs.

**Both measurements blow past the §13.11.13 PROMOTE-primary band
(>20×).** The ratio at K=13 is ~45× past the band threshold.

**Projection to K=15 and K=17.** If compression continues to
improve sub-linearly:

| K_max | projected \|R_K_max\| | naive bytes | FST bytes (proj.) |
|---|---|---|---|
| 15 | ~8 M | ~250 MB | ~200 KB |
| 17 | 91.4 M (measured per CLAUDE.md anchor) | ~3 GB | ~1–2 MB |
| 19 | ~1 B (projected) | ~50 GB | ~10–50 MB |

The K=19 row is speculative but suggests the FST registry stays
under the 94 GB host envelope by orders of magnitude *and* under
typical L2 cache size at K=15. The streaming-frontier briefs
(`streaming_frontier.md`, `radix_partitioning.md`,
`witness_arena_streaming.md`, `smaller_fingerprints.md`) were all
solving the per-layer enumeration RAM-cap problem **for raw u128
fingerprint arrays**. The FST registry sidesteps the problem
entirely by storing the *finished* compressed lookup, not the
intermediate enumeration arrays. Whether the streaming-frontier
infrastructure is still needed *for the build phase* (to produce
the FST without materializing all of R_19 in RAM) is a downstream
question.

**Honest caveats.**

1. **The FST stores keys → indices**, not keys → witnesses. To
   recover a K-minimal raw tree for a hit, a separate witness
   table indexed by the FST's u64 output is needed. The witness
   arena (`witness_arena_streaming.md` §1) provides this; zstd-3
   on the 5-symbol witness alphabet gave 3.24× compression in
   that brief. Combined storage at K=17:
   FST (~2 MB) + zstd-witness-arena (~tens of MB) = order of 50 MB.
2. **Build cost was not measured for K=15+.** Enumerating R_15
   requires either form-pair build (Lever 1) or a GPU-driven
   frontier-DP run. Estimated 10–30 min at K=15 single-threaded
   from the §13.11.6 inventory scaling.
3. **The prototype uses BurntSushi `fst` v0.4** which is byte-keyed.
   Our serialization is post-order discriminant + payload bytes;
   round-trip fidelity is asserted by the deep-Exp sanity check.
4. **Symbolic-FST framing (Veanes-style AMT)** would let us write
   the transition predicates over the Canon algebra directly,
   potentially saving the byte-serialization step. The current
   prototype takes the BurntSushi byte-FST route because it's
   immediately runnable; the symbolic-FST framing would be the
   right way to scale to K=21+ where the byte-serialization could
   itself become a bottleneck.

**Updated Round 14 plan**:

| # | Item | Status |
|---|------|--------|
| 7 | R_k/M_k inventory | DONE (§13.11.6, §13.11.12) |
| 10 | Add/Mul commutativity probe | DONE (§13.11.10) |
| 12 | Mirror Add/Mul child-sort fix | DONE (§13.11.12) |
| 13 | Operator profile + root-op distribution | DONE (§13.11.12 ext.) |
| 15 | FST-registry prototype R_11/R_13 | DONE (this block) |
| 8 | Subtree K-minimality pre-filter | PROMOTE — still relevant as a build-phase filter for Lever 3-rev |
| **16** | **R_15 FST build + K=15 query benchmark** | **PROMOTE — next concrete milestone** |
| 14 | Hash widening (62-bit / 128-bit) | PROMOTE-but-deferred — needed only for SAT-on-K-15+ path; the FST path bypasses the hash collision issue entirely |
| 9 | `frontier --dump-registry` SQLite | **SUPERSEDED by FST registry**; recast as "use FST as the on-disk format for the dump" |
| 11 | Lex-leader symmetry clauses | **DROPPED** (§13.11.10 net-negative for SAT find-any) |
| — | Lever 3 (zipper / non-root MITM) | DROPPED, then **REVIVED as Lever 3-rev** (this section) |

The next concrete milestone is **Item 16**: enumerate R_15 (build
phase), export to FST, measure compression ratio at K=15 scale, and
benchmark all 8 `reductions.csv` targets against the FST. If R_15
FST stays under ~500 KB and query latency stays sub-microsecond,
Lever 3-rev becomes the production K=15+ pipeline and the SAT-based
machinery becomes diagnostic / build-time tooling rather than the
search path itself.

#### 13.11.14 Parallel re-exploration round (2026-05-23)

After the §13.11.13 FST result, six adversarial web-search agents
reran the rounds-of-prior-dismissals corpus to find work the earlier
rounds missed. **Headline: five 2024–2025 directions previously
absent from this doc**. Several invalidate or refine prior verdicts.

**NEW techniques with Rust integration paths:**

| Technique | Origin | Why it matters | Effort |
|---|---|---|---|
| **PTHash / PtrHash MPHF** | SEA 2025, arXiv:2502.15539, `pthash-rs`/`ph` crate | ~1.5 bits/key, sub-100 ns query — **may beat 894× FST** for pure membership lookup | 1 day measurement |
| **CARAMEL static-function lookup** | USENIX 2024, arXiv:2305.16545 | 1.25–16× compression over MPHF — the only realistic 10× lead beyond FST. C++ ref impl. | 4–7 day Rust port |
| **Top-DAG / Singleton Tree Grammars** | Lohrey/Reh/Sieber 2017–19, arXiv:1712.05822 | 2–5× additional compression on top of hashcons — projected 1800–4500× combined with FST | 3–4 day measurement |
| **cvc5 `--sygus-rcons`** | FMCAD 2023 Mohamed et al.; `cvc5-rs` 0.3.2 (Mar 2026) | Designed for synthesizing terms equivalent under user-supplied rewrite rules — **exactly our problem**. Round-7's DEAD-END predates this. | 2–3 day K=11 spike |
| **`hashconsing` Rust crate** | Champion/Conchon/Filiâtre, docs.rs/hashconsing | Cuts byte-key length 2–4× before FST sees it. Pure additive win. | 0.5 day |
| **Oatlog AOT egglog dialect** | Gustafsson/Magnusson, Chalmers MSc 2025 | 100×+ vs egglog on small e-graphs (our audit regime) | 1–2 day re-spike |
| **`graph-canon` + `nauty-Traces-sys`** | crates.io | AOT Catalan shape orbit precompute — reduces 429 K=15 shapes to distinct equivalence classes | ~50 LoC |
| **SMS for composed symmetries** | Kirchweger/Peitl/Szeider TOCL 2024, arXiv:2502.15078 | Round-8 "EML orbit ≤ 2" missed composed symmetries (var-rename × Add/Mul × Catalan-shape). Three independent axes. | 2–4 week C++ port |
| **Satsuma** | Anders/Brenner/Rattan SAT 2024, arXiv:2406.13557 | Asymptotically beats BreakID on Johnson / row-column structure. External binary. | 1 day probe |
| **E-Graphs Modulo Theories** | Zucker EGRAPHS 2025, arXiv:2504.14340 | Bottom-up e-matching + semantic e-ids — directly applicable to our generated kernel-rule oracle | spike |
| **Ascent Rust Datalog macro** | s-arash/ascent v0.8 | No FFI boundary — bypasses Round-13 Soufflé 7.2 µs/call kill | 1 day spike |
| **AlphaEvolve / FunSearch / Searchformer / LLM-SR** | arXiv:2506.13131; Nature 2023; arXiv:2402.14083; ICLR 2025 | Neural-guided enumeration genuinely tractable in 2025. Round-12 PROMOTE validated. | 1–2 week wrappers |
| **`rustfst`** (garvys-org) | OpenFST port | Weighted FSTs with composition/determinization/minimization — strictly more powerful than BurntSushi `fst` | tracking |

**Dismissals that SURVIVED the 2024–2025 evidence:**

- Reverse/backward eqsat at K≥11 (no published technique pierces the cliff).
- Soufflé *in-loop* use (no FFI improvements in 2.5; FFI was the Round-13 bottleneck). *Batch-AOT* framing untested but unlikely to beat FST given output-row deduplication overhead.
- ZDD / SDD / d-DNNF for our AST data (Boolean-function focus; encoding overhead negates compression).
- DDlog (archived), clingo (grounding-bound), Crepe (dormant).
- Lex-leader for SAT find-any (still net-negative for our use case).
- MONA, libVATA, Symbolic Tree Transducer C# library (no Rust path; abandoned upstream).
- Singleton Tree Grammars without Rust impl (theoretical only).
- regular-pv/tree-automata (Rust crate effectively abandoned: 7 commits, 3 stars).

**Five things the prior rounds genuinely missed:** PTHash MPHF, CARAMEL, Top-DAG, cvc5 `--sygus-rcons`, Oatlog as audit replacement. All five have concrete Rust integration paths or single-day evaluation paths.

**Updated Round 14 plan — prioritized by cost-per-resolution:**

| # | Item | Status | Effort | What it answers |
|---|------|--------|--------|-----------------|
| 17 | `hashconsing` → FST pipeline | PROMOTE — DO NEXT | 0.5 day | Does pre-hashcons before FST add another 2–4×? |
| 18 | PTHash vs FST head-to-head at R_13 | PROMOTE — parallel with 17 | 1 day | Does MPHF supplant FST for membership-only queries? |
| 19 | Top-DAG / STG on R_11/R_13 | PROMOTE | 3–4 days | Does context-DAG sharing beat subtree-DAG sharing? |
| 20 | `graph-canon` Catalan shape orbits | PROMOTE | 50 LoC | How many distinct K=15 shapes under reflection? |
| 21 | Oatlog audit-oracle re-spike | PROMOTE | 1–2 days | Does the 100× small-e-graph claim hold for our audit? |
| 22 | cvc5 `--sygus-rcons` K=11 spike | PROMOTE | 2–3 days | Does cvc5's rcons reach K=11 faster than CaDiCaL per-shape? |
| 23 | Satsuma external probe | TRACK | 1 day | Composed-symmetry detection on our CNF? |
| 24 | CARAMEL Rust port | TRACK | 4–7 days | Gated on items 17–19 outcomes |
| 25 | AlphaEvolve / FunSearch wrapper | TRACK | 1–2 weeks | Gated on items 17–22 outcomes |
| 26 | SMS C++ port | TRACK | 2–4 weeks | High-risk; gated on items 17–25 evidence |

**Items 8 (subtree K-minimality pre-filter), 14 (hash widening), 15 (FST registry K=15), 16 (R_15 FST build) remain from §13.11.13 and continue.** The new items 17–26 are additive — none of them displace the existing core plan. Several (PTHash, Top-DAG, cvc5) are *alternative* paths whose results would let us prune work on the others.

#### MEASURED — 2026-05-23, i9-13900K (parallel-agent prototypes for items 17–20)

Four parallel agents each landed a self-contained test. Three findings
contradict their own promotion: PTHash, hashcons-as-FST-preprocessor,
and Top-DAG all lose to the existing FST baseline. One — Catalan
orbit precompute (Item 20) — is a strong win.

**Item 17 — hashconsing + FST pipeline (`tests/hashcons_fst_pipeline.rs`).**

REGRESS. Pre-hashconsing the R_K DAG (1.16× sharing — subtree sharing
across R_1..R_K is sparser at our K than expected) and then
serializing each form as `(child_uid, op_disc)` post-order bytes gives
a 2× smaller byte stream than the naive structural serialization
(0.63 MB vs 1.17 MB at K=11). But feeding those uid bytes to BurntSushi
`fst` makes the **FST 154× larger** (2.75 MB vs 17.8 KB at K=13)
because dense little-endian uids defeat the prefix/suffix sharing
that the structural byte serialization gives for free. **Drop the
hashcons-as-FST-preprocessor angle.**

| K_max | naive bytes | uid bytes | structural FST | uid FST | structural FST ratio | uid FST ratio |
|---|---|---|---|---|---|---|
| 11 | 1.17 MB | 0.63 MB | 6.5 KB | 299 KB | 187.8× | 4.1× |
| 13 | 15.22 MB | 6.88 MB | 17.8 KB | 2.75 MB | **894.5×** | 5.8× |

**Item 18 — PTHash MPHF vs FST head-to-head (`tests/pthash_vs_fst.rs`).**

FST WINS. The `ph::fmph::Function` MPHF over the R_K canonical-form
set is **~2,200× larger** than the FST (39.5 MB vs 17.8 KB at K=13)
and **27% slower per query** (307 vs 225 ns). The MPHF itself is
compact (~3 bits/key), but our 31-bit polynomial hash has 91,821
collisions in R_13 (consistent with the §13.11.10 audit), forcing a
verification table that dominates. Switching to `std::hash::Hash`
SipHash u64 gives zero collisions at K≤13, **but we'd still need a
key store** since the MPHF can't recover the structural canonical
form from the hash alone — and the byte-trie FST is that key store.
**Recommendation: continue with FST as the primary membership-lookup
data structure.**

**Bonus** (the verification round's hash-collision concern, refined):
SipHash u64 of `Canon::hash()` has zero collisions at K≤13; switching
the `sat-explore` hash to u64-SipHash would refute the §13.11.10
"hash widening required at K=15+" concern at zero cost. Item 14 (hash
widening) is **closeable** with a 5-LoC switch from polynomial to
SipHash for canonical-form fingerprinting.

| K_max | distinct | MPHF bytes | MPHF ns/q | FST bytes | FST ns/q | MPHF/FST size | MPHF/FST query speedup |
|---|---|---|---|---|---|---|---|
| 11 | 80,170 | 3.73 MB | 208 | 6.5 KB | 178 | 572.5× | 0.86× (slower) |
| 13 | 870,009 | 39.5 MB | 308 | 17.8 KB | 225 | 2,216.9× | 0.73× (slower) |

**Item 19 — Top-DAG d=2 context-sharing (`tests/top_dag_compression.rs`).**

5.3× over naive, **but trails FST by ~170×**. The d=2 context-sharing
approximation (the cheap stand-in for Bille–Lohrey–Reh top-DAG)
captures the dominant EML structural motifs: `Sub[L]/Exp[·]`,
`Sub[R]/Ln[·]`, `Ln[·]/Recip[·]` (each ~73 k occurrences at K=13).
Compression: 4.0× at K=11, 5.3× at K=13. Hash-consed DAG alone is
storage-neutral (0.85–0.97× of naive — the per-node DAG record is
the same size as the average post-order AST). The top-DAG result
*is* additive over hash-consing (4.7–5.1× *additional* beyond
hash-consed) but the FST's byte-level suffix automaton captures
*global* repetition the local d=2 window cannot see. Implementing
the full Bille-Lohrey algorithm might recover a constant factor but
unlikely closes the 170× gap. **Drop top-DAG as a stand-alone
competitor to FST; potentially useful as a witness-arena compression
inside the witness store, where structural patterns dominate over
prefix/suffix patterns — re-spike then.**

| K_max | hash-consed nodes | distinct d=2 contexts | top-DAG bytes | top-DAG vs naive | top-DAG vs FST |
|---|---|---|---|---|---|
| 11 | 93,283 | 22,905 | 0.29 MB | 4.0× | ~46× worse |
| 13 | 1,007,188 | 230,768 | 2.89 MB | 5.3× | **~170× worse** |

**Item 20 — Catalan shape orbit precompute (`tests/catalan_orbit_precompute.rs`).**

STRONG WIN. Hand-rolled tree-isomorphism canonicalizer (the
`graph-canon`/`nauty-Traces-sys` Rust crates have a bindgen
regression on this host: `optionstruct` is opaque — fallback to
hand-rolled was task-authorized). Cross-validated against the
**Wedderburn-Etherington sequence A001190**: the orbit counts match
exactly.

| K  | Catalan shapes | distinct orbits | shape-space reduction | orbit-size histogram |
|---|---|---|---|---|
| 11 | 42 | 6 | 85.7% | {2:1, 4:2, 8:2, 16:1} |
| 13 | 132 | 11 | 91.7% | {4:3, 8:3, 16:4, 32:1} |
| 15 | **429** | **23** | **94.6%** | {1:1, 4:1, 8:7, 16:7, 32:6, 64:1} |

The K=15 `reductions.csv add` reference (shape_id=210) sits in an
orbit of size 16 — **15 sibling shapes are redundant under reflection
isomorphism**. Effective K=15 candidate space drops from 429 × 4⁸ ≈
28.1 M to 23 × 4⁸ ≈ 1.5 M = **19× reduction** in shape-leaf
candidates, on top of any other lever.

This composes with the §13.6 per-shape parallel SAT: instead of
running 429 per-shape solves, we run 23 per-orbit solves. Each
orbit-representative covers up to 64 sibling shapes (max orbit size
at K=15). The 341 s / 267 s post-fix wall-clock at K=15 add could
drop by another factor proportional to the orbit's redundancy ratio.

**This is the actionable win from this round.** Promote to Round-14
plan as Item 20-DONE with an Item 27 follow-on: integrate the orbit
canonicalizer into `encode_k15_for_shape` so SAT only emits CNF for
orbit representatives.

#### 13.11.14 verdict-band summary post-implementation

| Item | Verdict | Notes |
|---|---|---|
| 17 hashcons → FST | DROP | Pre-hashcons defeats FST suffix sharing |
| 18 PTHash MPHF | DROP for our problem | FST is 2,200× smaller AND faster; MPHF needs key store anyway |
| 19 Top-DAG d=2 | DROP for registry; track for witness arena | 170× behind FST for canonical-form set |
| 20 Catalan orbits | **PROMOTE** | 19× shape-space reduction at K=15; integrate into per-shape SAT |
| 14 Hash widening | **CLOSE** | SipHash u64 gives zero collisions at K≤13 (Item 18 bonus); 5-LoC switch |

**Net effect**: of the four parallel implementations, **one was a real
win** (Catalan orbits), **one closed an open item** (SipHash zero-
collision at K≤13 closes the hash-widening concern), and **two
demonstrated that the FST baseline is harder to beat than the agents
projected**. The agent-reports overstated the practical upside of
PTHash and top-DAG; the implementations refute them.

#### 13.11.15 Algebraic-structure deep dive (2026-05-23)

Four further parallel research agents searched 2018–2025 literature for
algebraic structures, equivalences, and data structures *beyond* FST
that could map onto R_K. Themes: (A) universal algebra + AC rewriting,
(B) tree compression algorithms, (C) lattice/FCA/categorical, (D)
succinct data structures + model-checking tech. Strict instruction:
*do not dismiss for non-fit; force-map the problem onto each candidate*.

**Cross-cutting findings (techniques that appeared in ≥2 agent
reports independently):**

1. **AC-aware hashing/canonicalization.** Maziarz et al.
   "Hashing Modulo Alpha-Equivalence" (arXiv:2105.02856) +
   Zucker's "Hashing Modulo Theories" (2024) + Niederhauser/Hirokawa/
   Middeldorp "Left-Linear Completion with AC Axioms" (LMCS 2025,
   arXiv:2405.17109). Replace FNV-1a in the fingerprint hot path with
   an AC-aware hash so `Add(x, y)` and `Add(y, x)` collide *before*
   canonicalization. ~1 week. Composes with §13.11.10 mirror fix.

2. **Antiunification / pattern-based compression.** Cao/Kunkel/Nandi/
   Willsey/Tatlock/Polikarpova **babble** POPL 2023 (arXiv:2212.04596)
   + Cerna-Kutsia IJCAI 2023 antiunification survey + arXiv:2504.21097
   nominal antiunification. Stores R_K as `Pattern + instances`.
   Reported 5–20× compression on structurally similar corpora.
   Re-uses egglog kernel rules. ~1 week via `babble` crate.

3. **Bisimulation minimization on R_K.** Knuutila + Bonchi-Pous +
   recent (2022+) algorithmic improvements + Zucker EGRAPHS 2024
   "E-graphs as Ground Completion". `O(n log n)` partition refinement
   gives a **behavioral-equivalence dedup** of R_K under `canonical_eml`.
   If our kernel theory misses any semantic dupes, this surfaces them.
   ~300 LoC Rust port of Hopcroft-Paige-Tarjan generalized to trees.

4. **Level-Synchronized Tree Automata (LSTAs).** Verified-quantum-
   circuit paper, POPL 2025, arXiv:2410.18540. *Critical*: LSTAs are
   **closed under union AND intersection** with decidable
   emptiness/inclusion — the composition closure FSTs structurally
   lack on trees (arXiv:1301.1514). Only structure surfaced in this
   round that offers an operation FST cannot do. C++/OCaml prototype
   only; ~3–4 week Rust port.

**IMMEDIATELY ACTIONABLE (priority order, cost-per-resolution
ascending):**

| # | Technique | Source | Effort | What it buys |
|---|-----------|--------|--------|--------------|
| 28 | **AC-aware fingerprint hash** | Maziarz arXiv:2105.02856 | 1 week | Pre-canonicalization Add/Mul collision; composes with mirror fix |
| 29 | **Babble antiunification on R_15** | POPL 2023 arXiv:2212.04596 | 1 week | 5–20× registry compression (pattern + instances) |
| 30 | **Coalgebraic bisim minimization** on R_K | Hopcroft-Paige-Tarjan generalized; Zucker EGRAPHS 2024 | 2–3 weeks | Behavioral-equivalence dedup; reveals theory gaps cheaper than egglog audit |
| 31 | **Order-sorted Undef pruning** | Meseguer/Skeirik arXiv:1802.06493 | 1 week | Sort-restricted rewriting prunes Undef-producing subtrees structurally |
| 32 | **Quad Wavelet Tree (QWT)** | `qwt` crate, DCC 2024 | 1 day | Orthogonal to FST: range-counting on opcode positions in compressed arena |
| 33 | **Roaring bitmap posting lists** | `roaring` 0.10+ | 1 day | Set algebra over canonical-form IDs (intersect-without-materialize) |
| 34 | **Binary Fuse / xorf fast-reject** | `xorf` crate | 1 day | Lower 64-bit recheck rate (composes with Scheme A) |

**PROMOTE TO MEASUREMENT (medium-cost spikes):**

| # | Technique | Source | Effort | What it buys |
|---|-----------|--------|--------|--------------|
| 35 | **Full Bille-Lohrey top-tree** | arXiv:1712.05822; `lorenzhs/toptrees` C++ | 3–4 weeks | Provable O(n/log_σ n) tree compression vs the 5.3× d=2 we measured |
| 36 | **XBW / FM-index for trees** | Ferragina et al. JACM 2009; arXiv:2508.12536 jXBW | 2–3 weeks | Substring/subtree pattern lookup inside compressed registry (FST can't) |
| 37 | **K2-tree DF for witness arena** | arXiv:2505.11302 (2024) | 2–3 weeks | Linear-time identical-subtree merger; competes with our zstd-3 3.24× witness baseline |
| 38 | **Minimal-FTA quotient of R_K** | Zucker EGRAPHS 2024 | 3 weeks | Theoretical bridge between egglog oracle and FST storage |
| 39 | **AC-FTA suffix sharing** | arXiv:2504.10864 (2025) | 6 weeks | Generalization of FST 894× to AC-equivalence; projected +2–3× on Add/Mul layers |
| 40 | **LSTA prototype** | POPL 2025 arXiv:2410.18540 | 3–4 weeks (port) | Composition closure on trees — uniquely operative |
| 41 | **FCA pattern-structure lattice** | ACM Comp. Surv. 55:11 (2023) | 3 weeks | Symbolic "forms containing subtree T" queries |
| 42 | **Polynomial-functor generating function** | Niu/Spivak CUP 2024 (arXiv:2312.00990) | 1 week | Algebraic handle on \|R_K\| count; parameterizes basis-explore variants |

**TRACK (research-grade or speculative):**

- TreeRePair/FSLP grammar compression (arXiv:1007.5406, 1802.05490)
- Block trees ESA 2023 / parallel variant arXiv:2512.23314
- MARISA recursive Patricia (A/B vs FST on R_15)
- HVM2 interaction-net runtime (post streaming-frontier)
- Stateful POR (arXiv:2211.11942 VMCAI 2023)
- PdrER / IC3-with-Extended-Resolution (arXiv:2505.18998 CAV 2025)
- ComBack backedge witness reconstruction (post Scheme A)
- Slotted e-graphs (PLDI 2025) for audit pipeline

**DROP (theory without computational content, or strictly dominated):**

- Tamarin / Maude as synthesis backend (FFI overhead dominates)
- Lean/Coq term export (proof-assistant overhead dwarfs sharing gain)
- Sheaf-Laplacian / Topos theory (no AST application exists)
- Cograph / cotree (our trees aren't P4-free)
- Profunctor / double-category presentations (no R_K handle)
- Pure-algebraic-effect representations (rebranding of equational theories)
- Combinatorial species in isolation (no operational compression)
- CDAWG for direct tree use (subsumed by XBW)
- Wavelet trees over labeled streams (already inside QWT)
- CSR / persistent finger trees (wrong shape; we don't need persistence)
- APTED tree edit distance (metric structure, not compression)
- SCIP / tree-sitter code DBs (ML embedding focus, not exact compression)
- Sourcegraph LSIF format (replaced by SCIP; wrong domain)
- Singleton Tree Grammars without Rust impl (theoretical only)

**Cross-round verdict.** Of ~50 candidate structures surveyed, **5
have immediately-actionable Rust integration paths** under 1 week
each (items 28, 29, 31, 32, 33). One (item 30, bisim minimization)
is a 2–3 week port. One (item 40, LSTAs) is genuinely novel — the
*only* structure offering an operation FST structurally lacks.
Several FST-adjacent compression candidates (items 35, 36, 37) sit
in the 2–6 week band; their value depends on whether navigational
queries or AC-equivalence dedup matter at K=17+.

**The §13.11.14 priorities are unchanged.** Items 17–20 measured. Item
27 (orbit canonicalizer integration) is in progress. The §13.11.15
items 28–42 are **additive** — they expand the surface area for the
K=17+ horizon but don't displace the items already running.

---

## 14. Hypotheses and open questions

**Updated Round-14 plan tail**:

| # | Item | Status | Effort | Notes |
|---|------|--------|--------|-------|
| 14 | Hash widening | **CLOSE** (Item 18 bonus) | 5 LoC | SipHash u64 → zero collisions at K≤13 |
| 17 | hashcons → FST | **DROP** | (done) | 154× regression on FST size |
| 18 | PTHash vs FST | **DROP** (FST wins) | (done) | 2,200× larger, 27% slower |
| 19 | Top-DAG | **DROP** (for registry) | (done) | track for witness arena instead |
| 20 | Catalan orbits | **DONE — measurement valid** | (done) | 23 orbits at K=15 (Wedderburn-Etherington); **DOES NOT translate to SAT-search reduction** — see Item 27 NEGATIVE |
| **27** | **Integrate orbit canonicalizer into per-shape parallel** | **DROP — NEGATIVE** (see below) | (reverted) | UNSAT in 20 s at K=15 add: orbits aggregate non-canon-equivalent shapes |
| 8 | Subtree K-minimality pre-filter | PROMOTE (unchanged) | 150–200 LoC | independent of Item 27 |
| 16 | R_15 FST build | PROMOTE (unchanged) | larger spike | independent of Item 27 |
| 21 | Oatlog audit re-spike | PROMOTE | 1–2 days | audit-only |
| 22 | cvc5 `--sygus-rcons` K=11 | PROMOTE | 2–3 days | parallel research path |
| 23 | Satsuma external probe | TRACK | 1 day | composed-symmetry hypothesis |
| 25 | AlphaEvolve / FunSearch wrapper | TRACK | 1–2 weeks | neural axis |

#### MEASURED — 2026-05-23 — Item 27 NEGATIVE

Integrated orbit canonicalizer (Item 20's Wedderburn-Etherington
orbits, lifted from `tests/catalan_orbit_precompute.rs` into
`crates/sat-explore/src/catalan_orbits.rs`) into
`tests/k15_add_per_shape_parallel.rs` and re-ran the K=15 add
benchmark restricted to the 23 orbit representatives.

**Result: UNSAT in 20.3 s** — counter to projection. Diagnosis:

The Wedderburn-Etherington orbits aggregate rooted binary trees up
to **reflection-at-each-internal-node** — the equivalence "shape A
can be transformed into shape B by independently swapping
left/right children at internal nodes." This is the *right*
equivalence for unordered binary trees but the **wrong**
equivalence for our canonical-form problem because **EML lowers to
`Sub(Exp(·), Ln(·))` and `Sub` is non-commutative**. Reflecting a
`Sub(a, b)` to `Sub(b, a)` produces a structurally distinct tree
with a different canonical form. Worse, the kernel-faithful rules
(`SubXSubZeroY: Sub(x, Sub(0, y)) → Add(x, y)`, `SubLnLn: Sub(Ln
a, Ln b) → Ln(Mul a (Recip b))`, etc.) are *positional*: they
match a specific argument order, and reflection breaks the match.

The K=15 add reference (shape_id=210) lives in orbit 20, whose
representative is shape 202. Shape 202 = reflected-shape-210, but
reflected at every internal node. The K=15 add canonicalization
chain depends on a `SubXSubZeroY` firing at the outer position
with `Sub(0, Var1)` on the *right*; in the reflected shape, the
zero-Sub winds up on the *left*, where no rule fires. Therefore
shape 202 cannot produce `Add(Var0, Var1)` under any leaf
assignment, and SAT correctly returns UNSAT.

**Item 20's orbit count (23 orbits at K=15) is still a correct
measurement** — it's the Wedderburn-Etherington number, the count
of unordered binary trees with 7 internal nodes. The error was in
my Item 27 reasoning: assuming this orbit count translates to a
search-space reduction for a non-commutative-operator basis.

**The correct EML-canonical orbit equivalence** is much finer
(probably trivial — each shape is its own orbit) because the
kernel-faithful rules are positional. Measuring this directly would
require enumerating each pair of shapes and checking whether their
*canonical-form sets* (under all leaf assignments) coincide — a
2-3 day measurement at K=11 (172k raw trees) that we could do but
which would likely confirm "no useful orbit structure exists".

**`crates/sat-explore/src/catalan_orbits.rs` stays in the
codebase** — its measurements (orbit counts matching A001190) are
correct and may be relevant for future commutative-basis
explorations (the TT basis, or a pure-Add/Mul basis). The test
file `tests/k15_add_per_shape_parallel.rs` is reverted to iterate
over all 429 Catalan shapes.

**Meta-lesson.** I rushed from "94.6% shape reduction is achievable
(Item 20 measurement)" to "94.6% SAT-search reduction (Item 27
projection)" without verifying that the orbit equivalence respects
canonical-form equivalence. Should have run the canonical-form
preservation check FIRST before integrating. The §13.11.10
verification-round agents would have caught this if I'd given them
the orbit-equivalence claim to vet; instead I treated it as a
sealed measurement and built on it. **Future orbit / equivalence-
class claims for our search space must include a canonical-form
preservation test before promotion to integration.**

**Round-14 status after Item 27 NEGATIVE.** Items 28-42 (§13.11.15)
remain the next promote-list. The K=15 add wall-clock baseline is
unchanged at 267 s post-mirror-fix. The 19× shape-reduction we
projected from Item 20 was wrong; the correct projection is 1×
(no shape-orbit savings under our non-commutative operator base).

#### 13.11.16 Deep-investigation round on items 28, 29, 30, 40, 41 — MEASURED 2026-05-23

Five parallel agents each implemented a working test for one item from
§13.11.15. Results: **one ADOPT, three DROPs, one TRACK**. The DROPs
are *measured*, not projected — each agent built a test that empirically
refuted (or confirmed) the projected value.

**Item 28 — AC-aware fingerprint hash. ADOPT (revised).**

`tests/ac_hash_eval.rs` (430 LoC, 6 tests). Built two AC-aware
variants:

| K  | \|R_k\| | poly-31 (status quo) | poly-AC-31 | siphash-AC-64 |
|----|----------|----------------------|------------|---------------|
| 7  | 722      | 9                    | 9          | **0** |
| 9  | 7,010    | 270                  | 270        | **0** |
| 11 | 72,946   | 5,999                | 5,999      | **0** |
| 13 | 795,592  | 114,862              | 114,862    | **0** |

The poly-AC-31 has *exactly* the same collision count as poly-31
because the §13.11.10 mirror fix already pre-sorts Add/Mul children.
**The collision win is from width+quality (SipHash u64), not from AC.**

**Revised verdict**: SipHash-AC-64 subsumes **Item 14 (hash widening)
AND Item 28 (AC property)** in a single 5-LoC swap of `Canon::hash()`.
The AC sort is defense-in-depth — useful if a future kernel rule
ships with a missing pre-swap, or if we ever hash raw
(uncanonicalized) trees. Treat Item 28 as **a no-cost rider on the
SipHash-64 switch**, not a standalone win.

Implementation: replace `poly_hash_*` in `crates/sat-explore/src/lib.rs`
with SipHash-1-3 over a post-order tagged byte serialization. ~50 LoC,
half-day.

**Item 29 — babble antiunification. DROP.**

`tests/babble_compression.rs` (414 LoC, 3 tests). Measured the *sound
hash-consing lower bound* (the minimum compression any e-graph library
learner can achieve, = zero-arity-libraries = subtree sharing):

| K  | corpus       | hashcons floor (nodes) | FST bytes baseline |
|----|--------------|------------------------|---------------------|
| 7  | 815 forms    | 7.64×                  | 12.2×              |
| 9  | 7,767 forms  | 10.40×                 | 52.3×              |
| 11 | 80,170 forms | 13.12×                 | **187.8×**         |

The hash-consing FLOOR (which babble cannot beat without unsoundness)
is already substantially worse than the FST byte baseline at every K
we measured, and the gap widens with K. babble distributes as a
binary-only crate (uses custom `dcao/egg` fork; not on crates.io);
integration cost is high (vendoring babble + egg fork) for a result
that can't beat FST on the bytes-on-disk metric. **DROP**.

Track value: the hash-consing floor computed here (7-13× node
compression) is a tighter sound lower bound than §13.11.14 Item 19's
top-DAG d=2 measurement (5.3×). Worth re-using if a future workstream
needs AST-level R_K representation.

**Item 30 — coalgebraic bisim minimization. DROP (with confirmation
value).**

`tests/bisim_minimization.rs` (468 LoC, 2 tests). Implemented
Hopcroft-Paige-Tarjan partition refinement over R_≤9 (15,764 raw
trees → 9,103 subterm-closure forms).

**Result: 9,103 bisim classes = 9,103 subterm-closure forms.** Zero
collapse beyond syntactic equality on `Canon`. Refinement wall-clock:
7.4 ms.

This is mathematically forced: `Canon` is a finite deterministic
ranked-tree algebra; two states with identical `(tag, child_classes…)`
ARE the same state by `Canon`'s derived `PartialEq`. The kernel-
faithful rule set is bisim-minimal at K≤9. **Combined with §13.10's
independent egglog result (compression ratio 1.0 over kernel-faithful
∪ kernel-approximate), this is a negative-but-load-bearing confirmation:
`canonical_eml` is already maximally collapsing under the available
theory.** Bisim refinement adds zero value on top.

**DROP** — the lever is genuinely closed.

**Item 40 — LSTAs (POPL 2025). DROP. §13.11.15 framing was wrong.**

`crates/sat-explore/docs/lsta_force_map.md` (no test; feasibility study).

The §13.11.15 claim "LSTAs are uniquely composition-closed on trees,
FSTs structurally cannot do this" was **incorrect**. The POPL 2025
paper (arXiv:2410.18540) proves LSTAs are closed under union (linear)
and intersection (product, but PSPACE-complete emptiness, EXPSPACE-hard
inclusion). They are **NOT** closed under tree substitution / rewriting
— `canonical_eml(R_a, R_b)` cannot be expressed as an LSTA operation.

Three structural mismatches:
1. **Perfect-tree restriction**: LSTAs accept only perfect binary trees.
   Our R_K is shape-heterogeneous.
2. **No composition operator**: LSTAs offer union/intersection (set
   algebra), not the tree-substitution composition we need.
3. **EXPSPACE inclusion**: worse than FST's O(1) hash-lookup.

Implementation effort estimate: 5-7 person-weeks to port the AutoQ
C++ prototype to Rust, with material design risk on a missing
composition layer.

**The right alternative target** (per the agent's deeper search) is
**Macro Tree Transducers (MTTs)** (Engelfriet-Vogler). MTTs ARE
closed under composition under restrictions, with decidable
equivalence in restricted classes. **DROP** Item 40; **TRACK** MTTs
as a 2-day literature review before any further composition-closure
work.

**Item 41 — FCA pattern-structure lattice. TRACK.**

`tests/fca_concept_lattice.rs` (548 LoC, 5+2 tests). Implemented
NextClosure (Ganter 1984) over 16 structural attributes on R_K.

| K  | \|R_K\|  | concepts | build time | Q1 (FCA) | Q1 (linear scan) |
|----|----------|----------|------------|----------|-------------------|
| 5  | 85       | 104      | 134 µs     | 720 ns   | 304 ns |
| 7  | 722      | 244      | 627 µs     | 2.6 µs   | 1.5 µs |
| 9  | 7,010    | 474      | 11 ms      | 37 µs    | 17 µs |
| 11 | 72,946   | **667**  | 84 ms      | 185 µs   | 84 µs |
| 13 | 795,592  | **854**  | 1.06 s     | 1.7 ms   | 0.79 ms |

Concept count grows **sub-linearly in \|R_K\|** (11× more forms K=11→13
but only 1.28× more concepts) — well below the 2^16 = 65 k upper
bound. The 16 attributes are highly correlated.

**Critical FCA-distinctive finding**: the concept-join operation
surfaces *implied attributes* — e.g., "Exp-at-root ∧ has-Recip
⇒ depth-ge-3" at K=9. These are **structural theorems of R_K**
derived from the data, not the attribute set. FST cannot do this.

But for the actual K-minimal search workflow ("is `canon X` in R_K?"),
FCA loses to linear scan in wall-clock (185 µs vs 84 µs at K=11)
because the predicate is cheap and FST is too dense to beat by
indexing. **TRACK, not PROMOTE**: 667-854 concepts at K=11/13 is a
positive measurement, but there's no production query today that
needs implied-attribute discovery.

Concrete TRACK follow-on: replace the 16 generic predicates with the
join-semilattice of subterms-of-size-≤3 (≈50 attrs at K=11) and look
for non-trivial implications. If any surface, they double as **proof
obligations for the GPU kernel's rewrite theory** (an audit signal
egglog wouldn't have flagged). ~3 week port; deferred.

#### 13.11.16 net verdict

Of the 5 items investigated:

| # | Item | Result | Action |
|---|------|--------|--------|
| 28 | AC-aware hash | ADOPT (combined with Item 14) | **SipHash-AC-64 swap, ~50 LoC** |
| 29 | babble antiunification | DROP | hashcons floor < FST baseline |
| 30 | Bisim minimization | DROP (with confirmation) | canonical_eml already minimal |
| 40 | LSTAs | DROP; §13.11.15 framing wrong | TRACK Macro Tree Transducers |
| 41 | FCA pattern lattice | TRACK | useful only for offline analysis |

**Updated Round-14 plan post-deep-investigation:**

| # | Item | Status | Effort |
|---|------|--------|--------|
| **28+14** | **SipHash-AC-64 swap of `Canon::hash`** | **PROMOTE — DO NEXT** | ~50 LoC |
| 8 | Subtree K-minimality pre-filter | PROMOTE (unchanged) | 150–200 LoC |
| 16 | R_15 FST build | PROMOTE (unchanged) | larger spike |
| 22 | cvc5 `--sygus-rcons` K=11 | PROMOTE (unchanged) | 2–3 days |
| 32-34 | QWT, Roaring, xorf | TRACK | 1 day each |
| 35-39 | Bille-Lohrey top-tree, XBW, K2-tree DF, minimal-FTA, AC-FTA | TRACK | 2–6 weeks each |
| 21 | Oatlog audit re-spike | TRACK | 1–2 days |
| 23 | Satsuma external probe | TRACK | 1 day |
| 25 | AlphaEvolve / FunSearch | TRACK | 1–2 weeks |
| 42 | Polynomial-functor generating function | TRACK | 1 week |
| 41-followon | FCA pattern-structure lattice (subterm attrs) | TRACK | 3 weeks |
| — | MTTs (Macro Tree Transducers) literature review | TRACK (new, from Item 40) | 2 days |
| 17, 18, 19, 20→27, 29, 30, 40 | (DROPPED, with measurements documented) | — | — |

**The single highest-leverage immediately-actionable item** is now **SipHash-AC-64 swap**: 50 LoC, half-day, closes two open items
(Item 14 hash widening + Item 28 AC property) in one change, and
gives defense-in-depth against future canonicalizer bypasses.

#### 13.11.16-implementation. `Canon::ac_hash()` LANDED 2026-05-24.

Added at `crates/sat-explore/src/k5.rs:157-218` as a new method on
`Canon` (does not replace the existing polynomial `Canon::hash()`).
Returns full u64 SipHash-1-3 over a post-order discriminant-tagged
encoding with sorted children at AC constructors (Add/Mul). The
agent's measurement on R_1..R_13 (0 collisions vs 114,862 polynomial-
hash collisions) validates the soundness. Available for any downstream
code that needs collision-free deduplication (FST registry build at
K≥17, audit-side equivalence dedup). The SAT encoding intentionally
keeps the polynomial `Canon::hash()` because Canon-equality post-check
already catches collisions and widening `HASH_BITS` would double every
SAT instance's clause count for marginal benefit.

Net: **Items 14 (hash widening) and 28 (AC property) are CLOSED** in
the sense that the collision-free AC-aware fingerprint is now
available. Production migration is per-Item (e.g., audit oracle,
streaming-frontier writer can call `ac_hash()`).

#### 13.11.17 Second deep-investigation round — items 31, 38, 42, MTTs MEASURED 2026-05-24

Four parallel agents implemented working tests/feasibility studies for
the next batch of §13.11.15 items. Item 35 (full Bille-Lohrey higher-d)
is still running in background; results in §13.11.18.

**Item 31 — Order-sorted Undef pruning. SUBSUMED-BY-LEVER-2.**

`tests/order_sorted_pruning.rs` (307 LoC, 3 tests). Measured at K=5/7/9/11/13:

| K  | total       | root-Undef % | any-subtree-Undef % | lever-2 prunes | Item 31 *unique gain* |
|----|-------------|--------------|---------------------|----------------|------------------------|
| 5  | 128         | 34.38%       | 34.38%              | 0.00%          | 34.38% |
| 7  | 1,280       | 42.81%       | 42.81%              | 28.12%         | 15.23% |
| 9  | 14,336      | 50.20%       | 50.20%              | 41.24%         |  9.66% |
| 11 | 172,032     | 56.65%       | 56.65%              | 49.98%         |  7.43% |
| 13 | 2,162,688   | 62.26%       | 62.26%              | 57.03%         |  5.98% |

K=11 root-Undef = 56.65% reproduces the §13.5 anchor exactly.

**Critical structural finding**: `root-Undef ≡ any-subtree-Undef`
at every K. Reason: Undef is a fixed point under every kernel
constructor (`SubUndefPropagation`, `MulUndefPropagation`,
`AddUndefPropagation`, `Exp/Ln/Recip(Undef)→Undef`). Once Undef
appears in *any* subtree, every ancestor canonicalises to Undef.
So the "deeper" pruning the Meseguer/Skeirik order-sorted formalism
was supposed to enable doesn't exist for this kernel-rule vocabulary.

Overlap with lever 2 (subtree K-minimality): at K=13, of 62.26%
Undef-tainted tuples, 57.03pp are pruned by lever 2 (the subtree's
canonical form is reachable at smaller K — specifically K=3 where
Undef first appears). Only **5.98pp escape lever 2 at K=13** —
those are root-position Undef (lever 2 skips root checks).

**Implementation reduces from 1-week order-sorted formalism to a
one-line `if matches!(canon, Canon::Undef) { continue; }`** in
`encode_k15_for_shape` / `encode_k13_for_shape`. The 6-pp residual
prune is the §13.5 outer-Sub-collapse number measured directly.

**Verdict: SUBSUMED-BY-LEVER-2** with residual root-Undef pre-filter.
Track only as "lever-2-root-fixup".

**Item 38 — Minimal-FTA quotient via Zucker. DROP with confirmation.**

`tests/minimal_fta_quotient.rs` (616 LoC, 3 tests). Bottom-up
deterministic FTA over R_(≤K) subterm closure for K ∈ {5, 9, 11}
with three accept-state markings (V1 all-accepting, V2 top-only,
V3 non-leaf):

| K_max | top-level R | subterm closure \|S\| | V1 classes | V2 classes | minimal-FTA bytes | FST anchor |
|-------|-------------|------------------------|------------|------------|--------------------|------------|
| 9     | 7,767       | 9,103                  | 9,103      | 9,103      | 112,995 B          | 6,656 B    |
| 11    | 80,170      | **93,283**             | 93,283     | 93,283     | 1,160,227 B        | 6,656 B    |

K=9 |S| = 9,103 reproduces Item 30's bisim measurement *exactly*.
K=11 |S| = 93,283 is a new datapoint (distinct from |R_11|=72,946:
subterm closure includes intermediate subtrees from K≤9 too).

**All three accept-markings collapse to exactly |S|.** Variant 2
(the Myhill-Nerode quotient over the language of accepting top-level
forms) gives **zero additional state collapse** beyond hash-consing.
This is mathematically forced: for deterministic position-labelled
ranked-tree FTAs, including `tag` in the partition signature is
mandatory (Comon et al. §1.5), and hash-consing already produces the
bisim-minimal quotient. The accept bit only refines, never merges.

Storage: minimal-FTA at K=11 is **174× LARGER** than the FST baseline
(1.16 MB vs 6.5 KB). FST wins because it exploits byte-level suffix
sharing of post-order serializations that the FTA transition table
cannot match without further re-compression (which collapses to
"just store the FST").

**Verdict: DROP** — Item 38 is mathematically equivalent to Item 30
at K ≤ 11, and the FTA storage representation is strictly worse than
FST. Independently corroborates the K=9 audit (§13.10) and Item 30
bisim measurement: `canonical_eml` is already maximally collapsing
under kernel-faithful rules.

**Item 42 — Polynomial-functor generating function. DROP for
prediction; TRACK for upper-bound sanity.**

`tests/polynomial_functor_gf.rs` (478 LoC, 3 tests). The
Niu-Spivak GF framework gives `T(x) = x · P(T(x))` for the initial
algebra of a polynomial functor `P`. For raw EML trees with `P_EML(y)
= 4 + y²`, the count `raw_K = C_{(K-1)/2} · 4^{(K+1)/2}` matches
exactly (cross-validated).

For canonical forms, fit a per-K survival factor:
`|R_K| ≈ α_K · Σ_{a+b=K-1, a,b odd} |R_a|·|R_b|`. Fitted α values:

| K | α_K |
|---|-----|
| 3  | 0.813 |
| 5  | 0.817 |
| 7  | 0.850 |
| 9  | 0.878 |
| 11 | 0.889 |
| 13 | 0.895 |
| 17 | **0.782** |

α_K is **non-monotonic**: K=5-13 trend is rising-toward-1, but K=17
drops back to 0.78. The K=15 anchor is missing, so this gap might
absorb a smooth trend OR (more likely) AC-equivalence in Add/Mul
(introduced at K=7) genuinely breaks the single-step convolution at
K≥15.

**Pure-mode predictions** (extrapolated α): K=11 +43% error, K=13
+52% error, K=17 +50% error vs measured 91.4M. Compounded errors at
K=19+ become order-of-magnitude.

**However**: the pure convolution at α=1 gives a +18% upper bound at
K=19 (predicted 1.26B vs measured 1.07B per CLAUDE.md anchor). That
IS useful as a sanity-check anchor for host-RAM planning, even if
useless as a point estimate.

**Verdict: DROP** for prediction. **TRACK** as upper-bound sanity
check for K=19/21 envelope planning. Polynomial-functor framing buys
nothing for basis-explore parameterization — `tree-search frontier`
already does the actual measurement.

**Item 42 followup — Operadic-Gröbner / algebraic-OGF class-change
spike. DROP. MEASURED 2026-05-24, i9-13900K + Singular 4.4.1 +
Maxima 5.47.**

`crates/eqsat-synth-spike/docs/operadic_ogf_spike.md` (~500-line
analysis + Singular letterplace reproducer + Maxima ratio diagnostic).
Tests the hypothesis from Khoroshkin-Piontkovski 2015 (arXiv:1202.5170)
that if the EML kernel-faithful rules form a finite operadic Gröbner
basis, then `|R_K|` has an algebraic OGF computable in O(K) per term.

Three independent arguments rule it out:

1. **Structural.** Six of the 56 kernel-faithful rules are non-linear
   (`SubSelf`, `SubXSubXY`, `SubSubXYSubXZ`, `SubSubXYX`,
   `MulInverseCancel`, `AddInverse`) — they use the same pattern
   variable in multiple LHS slots. Set-theoretic colored operads have
   no diagonal map, so these cannot be encoded without falling back
   to a PROP (Lawvere-style) framing for which the
   Khoroshkin-Piontkovski algebraicity theorem does not hold. Add/Mul
   AC normalization compounds the obstacle: encoding each AC orbit
   requires infinitely many shuffle-operadic relations.

2. **Empirical.** Growth ratio `R_K / R_{K-2}` rises monotonically
   6.54 → 12.29 across K=5..15 then **drops 24% to 9.35 at K=17**.
   Discrete curvature `Δ²α[K]` (where α is the polynomial-functor
   convolution survival factor) is positive and decaying through
   K=13, positive again at K=15, then **−0.539 at K=17** — three
   orders of magnitude larger than the K=13 curvature 0.037. An
   algebraic OGF over Q[x] cannot produce such an isolated sign-change
   without polynomial-coefficient oscillation visible at earlier K.

3. **Computational.** Singular letterplace shadow GB of 39
   generators (13 linear + 26 non-linear concrete instantiations) at
   depth-6 lifting completes in <30 s. The shadow GB fails to reduce
   `Sub(Add(?x, ?y), Add(?x, ?y))` to `Zero` because SubSelf was only
   encoded at the witnesses we explicitly added; every compound
   subterm shape needs a fresh binomial. This is the direct
   demonstration of the unbounded critical-pair family.

**Verdict: DROP.** No closed-form algebraic equation; the OGF is
transcendental. The class-change ambition (O(K) closed form replacing
exponential enumeration) is structurally impossible for the current
rule set. The §13.11.17 Item 42 verdict (DROP for prediction, TRACK
as upper bound) stands; this followup answers the deeper structural
question the prior measurement raised but did not resolve. The TRACK
on the linear-subset polynomial-functor approximation survives as a
loose upper bound for K=19/21 envelope planning.

Reproducers in `crates/eqsat-synth-spike/tools/`:
- `operadic_probe.sing` — linear-binary shadow GB (Singular).
- `operadic_probe_nonlin.sing` — non-linear instantiation
  explosion shadow (Singular).
- `k_ratio_check.mac` — α / Δ²α non-monotonicity diagnostic (Maxima).

**Item 40-followup — Macro Tree Transducers (MTTs). TRACK.**

`crates/sat-explore/docs/mtt_force_map.md` (~1100-word feasibility
study). Key findings:

1. **MTTs are structurally correct, unlike LSTAs.** They are
   *transducers* (input → output trees), not just recognizers.
   Engelfriet-Vogler 1985 introduces them; Maneth 2015 (arXiv:1405.5597)
   surveys decidable equivalence.

2. **Composition-closed sweet spot: deterministic MTTs of linear
   size increase (LSI)**, equivalent to **MSO-definable tree
   translations** (Engelfriet-Maneth 2006, arXiv:cs/0506014). Closed
   under composition, decidable equivalence. **`canonical_eml` IS
   LSI** (`|canonical_eml(L, R)| ≤ |L| + |R| + 1`).

3. **Three obstacles to direct PROMOTE:**
   - `SubSelf : Sub(x, x) → 0` and `SubSubXYSubXZ` require equality
     on arbitrary subtrees, which is **non-regular** — cannot be
     encoded as MTT-with-regular-look-ahead. MTT would skip these
     (kernel-incomplete).
   - Pairing `R_a × R_b` is non-deterministic, while LSI-composition-
     closure requires determinism.
   - `R_K` is not a regular tree language; MTT output is a *superset*
     still needing canonicalization.

4. **Reference implementation exists**: Patrick Bahr's Haskell
   `compdata-automata` package, `Data.Comp.MacroAutomata`. ~1500 LoC
   to port to Rust.

5. **Stage A prototype** (small-K, K=3/K=5): ~400 LoC Rust,
   ~2 person-weeks. Gating measurement: count what fraction of
   K=7/9/11 canonical forms would be missed by an MTT skipping
   `SubSelf` and `SubSubXYSubXZ`. If miss-rate ≥ 25% at K=11 →
   downgrade to DROP and try **linear multi-bottom-up tree
   transducers (l-MBOT, Engelfriet-Lilin-Maletti 2009)**, also
   composition-closed and more permissive on non-linear copying.

6. **Stage B (full LSI engine + Bahr port)**: ~3000 + 1500 LoC,
   4–6 person-weeks. Gated on Stage A's miss-rate measurement.

**Verdict: TRACK** with concrete gating measurement (Stage A,
SubSelf/SubSubXYSubXZ miss-rate). Replaces the dropped LSTA work.

#### 13.11.17 net verdict

Of the 4 completed deep-investigations (item 35 still running):

| # | Item | Result | Action |
|---|------|--------|--------|
| 31 | Order-sorted Undef pruning | SUBSUMED-BY-LEVER-2 | 1-line patch (root-Undef prune); skip the order-sorted formalism |
| 38 | Minimal-FTA quotient | DROP with confirmation | mathematically equivalent to Item 30; FTA storage 174× worse than FST |
| 42 | Polynomial-functor GF | DROP for prediction; TRACK for upper bound | α non-monotonic; K=17 prediction off by 50% |
| 42-fu | Operadic-GB / algebraic-OGF | DROP (definitive) | 6 non-linear rules + AC orbits + measured Δ²α sign change at K=17 = no finite operadic GB |
| MTTs | Engelfriet-Vogler 1985+ | TRACK with Stage A gate | non-LSTA composition closure on trees; replaces dropped Item 40 |

Combined with §13.11.16 results, the §13.11.15 list is now mostly
resolved:

- **ADOPTED**: Item 28+14 (`Canon::ac_hash()` LANDED).
- **PROMOTE (concrete next code)**: SipHash mention only; the
  highest-leverage uncoded items are Item 8 (subtree K-minimality
  pre-filter, 150-200 LoC), Item 16 (R_15 FST build), Item 22
  (cvc5 spike), and Item 31's 1-line root-Undef prune.
- **DROP (with measurement)**: Items 17, 18, 19, 20→27, 29, 30, 38,
  40, 42 (for prediction).
- **TRACK**: Items 21, 23, 25, 32-37, 39, 41-followon, MTTs Stage A.

The K=17 horizon is now well-characterized: |R_17|=91.4M anchor +
`Canon::ac_hash()` available for collision-free dedup + projected FST
size ~1-2 MB (per §13.11.13 extrapolation). The streaming-frontier
briefs' RAM-cap concerns at K=19+ are addressable by the FST
registry storage, not by additional algebraic structure.

#### 13.11.18 Item 35 — Full Bille-Lohrey-Reh top-tree compression MEASURED 2026-05-24

Final outstanding agent from the §13.11.15 deep-investigation batch.
The §13.11.14 Item 19 d=2 prototype measured 5.3× compression on the
R_13 hashcons (vs 894× FST baseline); the question was whether the
Bille-Lohrey-Reh "full" top-tree construction (multi-depth contexts,
d ∈ {2..5}) closes the gap. **It does not. DROP.**

**Test file.** `crates/sat-explore/tests/top_dag_higher_d.rs` (785 LoC,
3 tests, ~6 s on i9-13900K). Three accounting flavors implemented for
fairness:

1. **d=2-reference-style** (the §13.11.14 Item 19 formula extended
   verbatim): `Σ_shapes (k-1)·ctx_body - k·ptr`.
2. **Greedy non-overlap cover**: pick the highest-savings spine-shape
   pattern, mask covered nodes, repeat — guarantees no double-counting.
3. **Summed-clamped**: floor the residual at the hashcons-DAG size.

**Measurements at K=13** (|R_K|=870 009, hashcons-DAG = 1,007,188 nodes,
naive AST = 15.97 MB, FST anchor = 17.8 KB → 894× compression):

| d | ctx body | d=2-ref-style | summed-clamped | greedy non-overlap |
|---|---------:|---------------|---------------:|-------------------:|
| 2 | 12 B | **5.27×** (matches §13.11.14 anchor) | 1.53× | 2.12× |
| 3 | 18 B | ∞ (overcounts savings) | 1.03× | 2.08× |
| 4 | 24 B | ∞ (overcounts savings) | 1.03× | 1.98× |
| 5 | 30 B | ∞ (overcounts savings) | 1.03× | 1.71× |

**Three independent pieces of evidence against the full Bille-Lohrey
construction.**

1. **d=2-ref-style accounting BREAKS at d≥3.** The same DAG root gets
   credited to many overlapping d-shapes, so cumulative savings exceed
   the entire hashcons total (formula goes to ∞ as residual approaches
   0). This is a proof that any value above ~5-6× the d=2 anchor was
   already an upper-bound artifact — there is no "scale d up" path
   in that accounting.

2. **Both honest accountings (greedy, summed-clamped) show compression
   *DECREASING* with d.** Greedy: 2.12× → 2.08× → 1.98× → 1.71×
   across d=2..5. Each spine level costs +6 B/shape but the number of
   distinct shapes outgrows the number of shared shapes, so net
   savings shrink monotonically.

3. **Bille-Lohrey worst-case theoretical bound is BELOW FST.** At
   K=13 (n=1.0M, σ=12), the asymptotic `n·log σ / log n` bits formula
   gives 22,633 B (705×) at constant c=1; realistic c=1.5-3 gives
   235-470×. FST's 894× is BEYOND the full Bille-Lohrey theoretical
   asymptote on this corpus. Even a perfect implementation of the
   POPL/STACS construction cannot match FST on R_K.

**Why FST wins what top-DAG can't capture.** FST exploits shared
*suffix* sharing in lex-sorted post-order byte streams — a property
of the *byte serialization*, not the tree structure. Top-DAG
compression shares interior subtrees + short contexts; the entropy
of R_K is concentrated in the leaf alphabet's repetition along
post-order paths (every form ends in similar closing operators),
which `fst` captures via DAWG-style automaton minimization. The two
compression primitives target orthogonal redundancies, and the one
that wins on R_K is the suffix-sharing one.

**Cost-benefit of porting lorenzhs/toptrees**: 1-2 weeks of
implementation work for, in the best case, 235-705× — still 1.3-3.8×
worse than the FST baseline we already have. **Not worth the
engineering investment.** Top-DAG compression is the wrong primitive
for R_K; FST is right.

**Verdict**: DROP Item 35. The §13.11.14 Item 19 d=2 5.3× measurement
was not under-developed — it was the *peak* of the top-DAG approach
on R_K. Higher-d does not improve and the theoretical ceiling is
below FST.

**Reproduce**:

```
nix develop .#cuda --command cargo test -p sat-explore --release \
    --test top_dag_higher_d -- --nocapture
```

#### 13.11.18-implementation. Items 8 + 31 LANDED 2026-05-24.

Implemented the unified subtree-K-minimality + root-Undef + hash-mismatch
prune as `encode_k15_for_shape_pruned` in `crates/sat-explore/src/k15.rs`
(~165 LoC including the lazy `canon_size_class` builder and the
`build_k15_with_subtree_check` walker). Replaces the baseline's 31
implication clauses per (shape, leaves) combo with a single 9-literal
blocking clause per filterable combo and *nothing* per matching combo
whose subtrees are all K-minimal.

**Soundness argument** (encoded as the module doc-comment):

> If `target` is K-minimal at K=15 (i.e. every K' < 15 is UNSAT for
> this target — established by the |R_k|/|M_k| inventory + K=13
> round-trip for the `add` target), any K=15 tree T that
> canonicalizes to `target` must have every proper subtree itself
> K-minimal at its slot K. Otherwise the smaller-K canonical form of
> that subtree could be substituted into T, yielding a tree of size
> < 15 still canonicalizing to `target` — a contradiction.

**Measured at K=15 add** (full 429-shape scan,
`crates/sat-explore/tests/k15_prune_audit.rs::k15_prune_full_shape_scan`,
26.2 s total at 61.1 ms/shape on i9-13900K):

| Filter source | Combos pruned | % of 28,114,944 |
|---|---:|---:|
| Item 8 (subtree-non-K-min) | 17,695,879 | **62.941%** |
| Item 31 (root-Undef) | 1,384,532 | **4.925%** |
| Hash mismatch (general) | 9,034,525 | 32.134% |
| Matching kept | **8** | 0.0000% (all in shape 210) |
| **Total filtered** | **28,114,936** | **99.99997%** |

**Body-clause reduction**: 871,563,264 → 28,114,936 (**96.774%**).
Only shape 210 (the reference shape) contributes any matching combo;
the other 428 shapes are entirely filterable — every (leaves) combo
in those shapes canonicalizes to something other than Add(Var0,Var1).

**SAT performance MEASURED 2026-05-24 on i9-13900K**
(`crates/sat-explore/tests/k15_add_pruned_parallel.rs`):

| Variant | Wall-clock | Speedup vs baseline |
|---|---:|---:|
| `k15_add_per_shape_parallel` (post-§13.11.12 mirror fix) | 267 s | 1.0× |
| `k15_add_per_shape_parallel_pruned` (Items 8+31) | **11.37 s** | **23.5×** |

**Outcome**: K=15 add SAT now solves in **~11 s** end-to-end (1.5 s
warm-up of `canon_size_class` + 9.9 s parallel SAT across 429 shapes
at 20 threads). The found solution is `shape_id=210, leaves=[One, One,
Var1, One, NegInf, Var0, One, One]` — a different combo than the
reference seed but the same `Add(Var0, Var1)` canon (the post-SAT
verification confirms). 

**Item 8's promised "150-200 LoC" cost is right**: the diff is
~165 LoC (incl. PruneStats, OnceLock cache, recursive walker, the
pruned encoder, and two audit tests). Item 31 fell out of the same
filter ladder as a single `matches!(canon, Canon::Undef)` arm.

**Generalization**: the same filter ladder would extend to K=17 by
expanding `canon_size_class` enumeration through K=15 (the K=15 layer
costs ~28 M combos to enumerate ahead of time, well under the
K=17 SAT body's projected ~10⁹ candidates). Subtree-K-minimality on
K=17 layers cuts the same 58.62% baseline; whether the absolute
clause-reduction is enough to close the K=17 cliff is the next
question for §13.12.

**Reproduce**:

```
nix develop .#cuda --command cargo test -p sat-explore --release \
    --test k15_prune_audit -- --nocapture

nix develop .#cuda --command cargo test -p sat-explore --release \
    --test k15_add_pruned_parallel -- --ignored --nocapture
```

#### 13.11.18 net update to §13.11.15 disposition

With Item 35 DROPPED, the §13.11.15 list is fully resolved:

- **ADOPTED**: Item 28+14 (`Canon::ac_hash()` LANDED).
- **PROMOTE (concrete next code)**: Item 8 (subtree K-minimality
  pre-filter, 150-200 LoC), Item 16 (R_15 FST build), Item 22 (cvc5
  `--sygus-rcons` K=11 spike), Item 31's 1-line root-Undef prune.
- **DROP (with measurement)**: Items 17, 18, 19, 20→27, 29, 30, 35,
  38, 40, 42 (for prediction).
- **TRACK**: Items 21, 23, 25, 32-34, 36-37, 39, 41-followon,
  MTTs Stage A.

The corpus-compression landscape is now fully characterized: **FST is
the floor**. Top-DAG, hashcons, minimal-FTA, babble are all measured
strictly worse on R_K. No further corpus-compression investigation
is warranted before K=15 measurements provide new datapoints.

#### 13.11.19 Per-operator narrowing class-change MEASURED 2026-05-24 — FIRST CLASS-CHANGE LANDED

After §13.11.18 the user pushed back hard: "Is this fundamentally
improving by a constant factor or a different class of problem,
algorithmically? Recall that we want to be able to scale to large K."
That was right. Items 8 + 31 (96.77% body-clause reduction, 23.5×
speedup at K=15) ARE constant factor — K=17 prune ratio measured at
96.7742% vs K=15's 96.7740% (`tests/k17_prune_audit.rs`),
confirming the prune ladder does not amplify with K.

The user then required (a) online math research and (b) re-examination
of dismissed items "not too quick to dismiss because the mapping
isn't exact". Six parallel agents (5 web research, 1 code) returned
six convergent class-change candidates from four different math fields:

| Candidate | Field | Theoretical complexity |
|---|---|---|
| Sparse-source narrowing (non-Sub roots) | Term rewriting (Aguirre-Escobar-Sapiña arXiv:2307.06348) + circuit synthesis (Amy-Maslov-Mosca arXiv:1206.0758) | Poly(K) via memoization for Add/Exp/Recip roots |
| Operadic algebraic OGF | Algebraic combinatorics (Khoroshkin-Piontkovski arXiv:1202.5170; Kharitonov-Khoroshkin arXiv:2008.05295) | O(K) closed-form \|R_K\| if finite GB |
| FTA intersection (CATA/Contata) | Synthesis (Wang-Dillig OOPSLA'17 + POPL'18; CAV 2024) | Polynomial reachability in product FTA |
| Top-DAG as rewriting substrate | Compressed-tree algorithms (Lohrey-Maneth-Reh Algorithmica 2018) | O(\|R_K\|·log K) total canonicalization |
| Treewidth-FPT extraction | E-graphs (Sun-Zhang-Ni arXiv:2408.17042; Goharshady OOPSLA'24) | 2^O(w²)·poly(n) |
| Small Term Reachability | Term rewriting (Baader-Marantidis LMCS 2025 / FSCD 2024) | P-time for confluent length-reducing TRS |

**Meta-pattern caught by the re-examination agent**: all of §13.11.14-18's
DROP verdicts measured against **FST storage byte count**. That is
the wrong yardstick for class-change. The right questions:
(1) does this primitive enable an operation the current substrate
cannot do, (2) does it shrink the search **exponent** not the constant,
(3) does it enable a representation under which canonical-form equality
becomes tractable? Three previously-DROPped items (Items 19 top-DAG,
38 FTA, 42 polynomial-functor) potentially survive under the correct
yardstick.

##### Spike A — Narrowing prototype LANDED

Implementation: `crates/sat-explore/src/narrowing.rs` (501 LoC) +
`crates/sat-explore/tests/narrowing_k15_add.rs` (101 LoC).

**Per-operator narrowing structural property** (measured by
`crates/sat-explore/tests/per_operator_narrowing_decomposition.rs`):

| Root op | Rules producing it | Narrowing-unique fraction of \|M_K\| |
|---|---|---|
| Add | 1 (SubXSubZeroY) | **100%** at every K ∈ {7, 9, 11, 13} |
| Exp | 1 (default SubXZero collapse) | **100%** |
| Recip | 1 | **100%** |
| Mul | 1 (interior SubLnLn) | **100%** |
| Ln | 3 | ~1% (Recip/Mul children hit 3-rule fan-in) |
| Sub | 7 | **0%** (round-13 §13.5 verdict holds) |

**Why round-13 §13.5 missed this**: round-13 measured raw (shape, leaves)
tuple distribution (Sub-dominated population, 61-73% Sub-collapse) and
concluded "MITM-by-narrowing is permanently dead". That measurement
counted **raw tuples**, not the **|M_K| structural distribution**.
Among non-Sub-rooted forms in |M_K|, 100% are narrowing-unique. Real
synthesis targets (`add`, `mul`, `recip`, `exp`-of-things) concentrate
in this structured tail.

**K=15 Add(Var0, Var1) decomposition** (verified):

```
narrow(Add(Var0, Var1), 15)
  → SubXSubZeroY pattern at outer EML
  → synth(Ln(Var0), K=7) × synth(Exp(Sub(0, Var1)), K=7)
  → both K=7 sub-targets first appear at K=7 in canon_size_class
  → 7 + 7 + 1 = 15 exactly
```

**Algorithmic structure**: hybrid narrowing-at-outer-class-change +
enumeration-at-K≤9-base. The K=7 sub-problems (Ln(Var0),
Exp(Sub(0, Var1))) fire rules with free parameters (SubXSubXY with
free Exp(One)) that aren't structurally invertible from the canon
alone, so the prototype falls back to brute-force K=7 enumeration
(1280 trees, trivial). The class-change is the OUTER step, not the
recursive one.

**HISTORICAL PRE-FIX MEASUREMENT 2026-05-24 on i9-13900K**
(`crates/sat-explore/tests/narrowing_k15_add.rs`):

| Variant | Wall-clock | Speedup vs §13.11.18 baseline |
|---|---:|---:|
| K=15 add per-shape parallel (raw) | 267 s | 1× |
| K=15 add per-shape parallel pruned (Items 8+31) | 11.37 s | 23.5× |
| **K=15 add narrowing (Spike A, pre-fix)** | **227.7 µs** | **~49,938×** |

Later auditing found a mirror soundness bug in this spike path. The current
post-fix release replay is the project-level evidence: K=15 Add
`1.557867 ms / 7,298x`, K=11 Sub `71.648 us / 12,533x`, and K=11 Ln
`1.972 ms / 456x` (§13.11.23).

Memo-table size: 3 entries at termination — exactly the structural
decomposition (`(Add(Var0,Var1), 15)`, `(Ln(Var0), 7)`,
`(Exp(Sub(0,Var1)), 7)`). The reconstructed tree byte-for-byte equals
the K=15 add reference from `bases/eml/reductions.csv:6`.

**Historical verdict**: **CLASS-CHANGE CONFIRMED for non-Sub-rooted
targets, with the old speedup now retained only as pre-fix context.**
The post-fix speedup is not a constant-factor SAT-solver win — it's
the algorithm operating on a fundamentally different search space.
Instead of enumerating 28M raw (shape, leaves) tuples or 906k pruned
ones, narrowing visits **3 canon-tagged sub-problems**.

##### Spike C — FTA intersection DROPPED with structural equivalence

`crates/sat-explore/docs/fta_intersection_spike.md`: the
Wang-Dillig-style FTA intersection IS already implemented by the
existing frontier-DP at `crates/gpu-search/src/launch_frontier.rs`
(lines 1873-2155). States = canonical Fp128 fingerprints
(Myhill-Nerode quotient, verified by
`tests/minimal_fta_quotient.rs`). Transitions = GPU join kernel.
Bottom-up saturation = K-layer loop. Acceptance = `target_k = Some(k)`.
The cross-layer global registry does multi-target intersection in a
single pass — strictly more general than Wang-Dillig single-target.

DACE/Contata codebases all 404 on GitHub (Wang OOPSLA'17 and
Miltner CAV 2024 are paper-only). A Rust FTA prototype would
project ~100-500 ms at K=11, dominated by frontier-DP's ~10-50 ms.

Confirmed: §11.7 Stream B + §13.11.17 Item 38 DROPs survive under
class-change yardstick. The new contribution from this spike is the
explicit equivalence `frontier-DP = A_K ∩ A_target reachability`.

##### Spike B — Operadic OGF DROPPED (Item 42 followup measured)

Documented in detail at §13.11.17 "Item 42 followup" (line ~6793)
and in `crates/eqsat-synth-spike/docs/operadic_ogf_spike.md`
(574 lines incl. rule catalog, Singular letterplace probe results,
Maxima α-ratio diagnostic, robustness sweep). Reproducers in
`crates/eqsat-synth-spike/tools/`.

**Three independent confirmations of the AC-rule + non-linear-rule
infinite-GB obstacle**:

1. **Structural**: 6 of 56 kernel rules are NON-LINEAR (variable used
   twice on LHS): `SubSelf`, `SubXSubXY`, `SubSubXYSubXZ`,
   `SubSubXYX`, `MulInverseCancel`, `AddInverse`. Non-linear rules
   cannot be encoded in set-theoretic colored operads (no diagonal
   map). AC normalization compounds: every AC orbit generates an
   infinite shuffle-operadic-relation family. Witness:
   `Ψ_n = Sub(Add(x_1,…,x_n), Add(x_1,…,x_n))` requires `n!`
   distinct critical-pair reductions.

2. **Computational (Singular letterplace shadow GB)**: linear-binary
   subset (13 rules) — GB finite at 18 polynomials in <30 s.
   Adding 26 concrete non-linear instantiations — GB finite at 38
   polynomials BUT `Sub(Add(Var0, Var1), Add(Var0, Var1))` does NOT
   reduce to `Zero`. Every compound subterm shape needs a fresh
   binomial → the witness family is unbounded.

3. **Empirical (Maxima α-ratio diagnostic)**: Δ²α[17] = −0.539, three
   orders of magnitude larger than Δ²α[13] = +0.037. Growth-ratio
   plateau 11.1× → 11.4× inconsistent with strict algebraic
   convergence. Robustness sweep places the |R_15| ≈ 8.6 M
   sign-change threshold right at our 9.78 M measurement — algebraic
   OGF hypothesis is empirically refuted on existing data.

**Result**: of the three class-change candidates, **two are dropped
with structural proof** (FTA-intersection via equivalence to frontier-DP;
operadic-OGF via infinite GB), and **one is empirically confirmed
class-changing** (narrowing for non-Sub-rooted targets). The original
49,938× measurement in this section is historical pre-fix context; the
current post-fix release replay is 7,298× / 12,533× / 456× on the
audited K=15 Add, K=11 Sub, and K=11 Ln targets. The narrowing path
remains the load-bearing class-change result for the project.

##### Implications for K=17+ scaling

The narrowing class-change gives us:

- **K=15 add**: current post-fix release replay 1.557867 ms
  (historical pre-fix run: 227.7 µs; raw baseline 267 s; pruned-SAT
  baseline 11.37 s)
- **K=17 mul** (target `Mul(Var0, Var1)`, K=17 minimal per CLAUDE.md):
  Mul-at-root is narrowing-unique via interior SubLnLn — same
  structural property → projected sub-second wall-clock
- **K=17 div, K=17 multiplexed targets**: same class for any
  non-Sub-rooted target

**What narrowing does NOT solve**:
- Sub-rooted targets (K=11 `sub`, K=17 `x-y`): 0% narrowing-unique;
  fall back to existing SAT or frontier-DP. Effort to extend: per-rule
  inverse for Sub's 7 source rules. Likely TRACK rather than PROMOTE
  since the SAT path already works at K≤17 sub.
- The general |R_K| enumeration (frontier-DP): still O(|R_K|).
  Narrowing solves TARGET-DIRECTED search, not full-frontier
  construction. The two algorithms are complementary, not substitutes.

**Round-14 verdict update**:
- §13.11 line "Items 8 + 31 give 23.5× CONSTANT-FACTOR speedup"
  STILL HOLDS for general K=15 SAT.
- **New line**: "For non-Sub-rooted targets at K=15+, the narrowing
  prototype delivers ~50,000× CLASS-CHANGE speedup. This is the first
  measured algorithmic-class improvement in the project."

**Reproduce**:

```
nix develop .#cuda --command cargo test -p sat-explore --release \
    --test narrowing_k15_add -- --nocapture
```

#### 13.11.20 Round-3 extensions: narrowing generalization, complexity floor, alternative frameworks, STG-rewriting-substrate

After §13.11.19 the user pushed: "do another adversarial pass" + "research math online" + "don't dismiss things because they don't map exactly". Six parallel agents launched (G1-G5 plus a per-operator code agent). Findings consolidated below.

##### G1 — Sub-rooted narrowing CLASS-CHANGE confirmed

Historical extension run:
`crates/sat-explore/tests/narrowing_k11_sub.rs`: K=11 `Sub(Var0, Var1)`
in **70.4 µs** vs 0.898 s Pumpkin = **12,494×**. 3-entry memo.
The current audited release replay is **71.648 µs / 12,533x**.

Decomposition: `Sub(Var0, Var1) → EML(Ln(Var0), Exp(Var1))` via the
default Sub-not-collapse case (EML's definition `Sub(Exp(x), Ln(y))`
itself). The irreducibility predicate `sub_default_fallthrough_applies`
prunes 10 of 11 Sub source rules for (Var0, Var1).

Round-13 §13.5 measured raw-tuple population (Sub-dominated, 61-73%
collapse) and DROPped MITM-by-narrowing universally. Per-operator
narrowing measurement showed 100% of non-Sub-rooted |M_K| forms are
narrowing-unique. The irreducibility predicate from López-Rueda-Escobar-
Sapiña 2023 (arXiv:2307.06348) extends this to specific Sub-rooted
target shapes.

##### G2 — Narrowing generalization + soundness bug fix

`tests/narrowing_k11_ln.rs`: K=11 `Ln(Var0)` in **1.96 ms** =
459× vs the Sub anchor. **Caught a soundness bug**: the K=15 Add test
was passing because its K=7 Ln sub-problem hit brute-force enumeration
fallback (K≤9). Ln-rooted Sub-decomposition assumed Sub(0, Ln(arg)) was
no-op canonicalization; actually fires `SubZeroLn` → Ln(Recip(arg)).
Fix: use `canonical_recip(arg)` so SubZeroLn produces Ln(arg) correctly.

`tests/narrowing_k17_mul.rs`: K=17 `Mul(Var0, Var1)` correctly identified
as **K-INFEASIBLE under kernel-faithful** in **28.7 ms** (vs 270 s before
the size-class fast-fail optimization). The CLAUDE.md K=17 figure uses
kernel-approximate rules; the kernel-faithful canon of the K=17 mul
reference tree is `Recip(Mul(Recip(Var0), Recip(Var1)))` not Mul(V0, V1).

**Post-G2 corrected wall-clocks**:
- K=15 Add: historical post-G2 1.47 ms (vs original 227.7 µs);
  current audited release replay is 1.557867 ms / 7,298x.
- K=11 Sub: historical post-G2 71.9 µs; current audited release replay is
  71.648 µs / 12,533x.
- K=11 Ln: historical post-G2 1.96 ms; current audited release replay is
  1.972 ms / 456x.
- K=17 Mul: 28.7 ms (correctly infeasibility).

##### G3 — STG / Top-DAG as rewriting substrate: DROP

`tests/stg_canonicalization_bench.rs`: subtree-equality is only 12% of
canonicalization wall-clock, FLAT in K. `Canon::PartialEq` short-circuits
at ~1.02 visits/call. Hashcons-id (O(1) eq via interning) gives 1.75× at
K=11 → 1.73× at K=13, slightly decreasing. Re-Pair on hashcons DAG GROWS
grammar by 1.17×.

Cost decomposition: 50% allocation, 25% sort-key hashing, 12% equality,
13% rule probing. STG optimizes the wrong fraction. **Generalizable
rule**: any substrate selling "O(1) subtree equality" is selling a 12%
(flat) win on this workload.

##### G4 — TA-with-constraints OPEN-LEAD: RETRACTED by A2 adversarial verification

G4 originally claimed Bogaert-Tison + Verma + "Frasca-Caccia 2024
holonomic TA" combined would give a D-finite census GF for non-linear+AC.

**A2 caught three hallucinations**:

1. "Frasca-Caccia 2024" — author attribution FABRICATED. Real paper
   arXiv:2407.08218 is by Ait El Manssour, Cheval, Shirmohammadi,
   Worrell, titled "Differential Tree Automata".
2. Result misclassified — paper proves **D-ALGEBRAIC** (nonlinear
   polynomial ODE), NOT D-finite. No O(K) per-term recurrence
   guaranteed. The paper itself says it "goes beyond differentially
   finite series."
3. Scope misrepresented — paper does NOT handle constraints OR AC.
   No published paper combines equational/AC TA with D-finite (or
   even D-algebraic) census GF analysis.

**Net verdict**: closing the gap "equational/AC tree automata +
D-finite census GF" is a **genuine open mathematical problem**,
not a 3-day prototype. G4 path: **REFUTED**.

##### G5 — Complexity floor

Per Baader-Giesl arXiv:2412.06047 (corrected from earlier mis-attribution
"Baader-Marantidis"):

- Confluent length-reducing TRS: **P-complete**
- Confluent KBO-terminating TRS: **PSPACE-complete**
- Confluent polynomial-order-terminating TRS: **N2EXPTIME-complete**
  (NEXPTIME for linear poly orders). EML transfer is conditional until the
  local polynomial-order termination mapping is explicit; treat this as a
  worst-case warning, not a proved EML lower bound.

AC-matching ALONE is NP-complete (Benanav-Kapur-Narendran 1985).

The "narrowing-unique" easy class characterization (100% of non-Sub-
rooted forms in |M_K|) is **genuinely uncharacterized in the literature**
— our finding is original work, potentially publishable.

#### 13.11.21 Round-4 adversarial pass — citation hallucinations caught + stress test PASSED

The user pushed for "another adversarial pass over all of them" and
"continue researching online". Three concurrent investigations:

##### A0 — Adversarial narrowing stress test: ZERO BUGS

`tests/narrowing_adversarial.rs`: **169 target/K pairs**
across 10 categories. Categories: deeply-nested Sub, repeated leaves
(SubSelf etc.), mixed-operator, K-boundary, Sub-rooted non-trivial,
random |R_11| samples for each root operator, non-K-minimal narrowing,
SubLnLn-inverse path B, memo idempotency, K=13 samples.

Brute-force ground-truth cross-check at K ≤ 11. Result:
- **0 soundness bugs** (every Some(tree) has tree.canonicalize() == target)
- **0 completeness bugs** (every brute-force hit also found by narrow)
- **0 false positives**
- Max memo at K=11: **7 entries**. Max wall at K=11: **72 ms**.
- Max memo at K=13: **11 entries**. Max wall at K=13: **811 ms**.

One investigation: `narrow(Recip(V0), 11) = None` confirmed correct.
K-feasibility is **non-monotonic** across rewrite cascades — Ln(Recip(V0))
reachable at K=3 but NOT at K=5/7/9, so K=11 narrows to infeasibility.

**Verdicts after stress**: Sub-rooted, Ln-rooted, Add-rooted at K=11/13/15
all STILL-PROMOTE. Mul-rooted STILL-TRACK (correctly infeasible).

##### A2 — Citation verification: G4 REFUTED + 3 other hallucinations caught

See §13.11.20 G4 above. Adversarial WebFetch caught **4 hallucinated
author attributions** across previously-trusted references:

1. "Frasca-Caccia 2024" → Ait El Manssour et al. 2024 ("Differential
   Tree Automata")
2. "Baader-Marantidis" (my earlier error) → Baader-Giesl
3. "Aguirre-Escobar-Sapiña 2023" → López-Rueda-Escobar-Sapiña 2023
4. "Felgenhauer-Tiwari 2016 IPEC" → de Oliveira Oliveira 2016 IPEC
   (and the result applies to LINEAR TRSs only; EML has 6 non-linear
   rules, so the FPT-in-depth bound doesn't directly apply)

**Pattern**: arXiv IDs and DOIs correct, paper TOPICS roughly correct,
author NAMES hallucinated. Consistent with LLM training-data drift on
academic attributions.

**Policy now landed in `docs/research/literature_index.md`**:
every citation must be WebFetch-verified by main-thread before propagation.
Agent-only citations are tagged `[UNVERIFIED]`.

##### A4 — Smallest Grammar Problem as K-min lower bound: DROP

`crates/sat-explore/src/smallest_grammar.rs` (380 LoC) + tests.
Re-Pair (Larsson-Moffat 2000) + LZ77 (Charikar et al. 2005 Thm 4.2).

Bound mathematically sound (`lz77_lower ≤ K_min` always) but loose by
**3-7× (mean ratio 0.34, 0 TIGHT / 3 INTERMEDIATE / 5 LOOSE)**.

Structural obstacle: K_min is determined by **introduction-rule chain
length**, not syntactic compressibility of canonical-form output.
`Add` is unreachable except through a 15-node SubXSubZeroY-mediated
tree. SGP captures only the latter.

No integration win: every in-class target is O(1) `canon_size_class`
lookup; out-of-class targets all have raw_size ≤ 3.

##### D-finite vs D-algebraic conflation (cross-cutting meta-finding)

Both Spike B (operadic OGF) and G4 (differential TA) made the same
error: conflating D-FINITE (linear ODE → O(K) recurrence) with
D-ALGEBRAIC (nonlinear polynomial ODE → no O(K) guarantee). The two
classes are strictly different.

For Khoroshkin-Piontkovski 2015 (arXiv:1202.5170): even if our operadic
GB had been FINITE (Spike B measured infinite), the result would be
D-algebraic, NOT D-finite. The "O(K) closed-form |R_K|" framing was
overstated.

##### Documentation landed (round-4 deliverables)

The user explicitly required keeping references + documenting
non-pursued approaches. In-repo:

- `docs/research/literature_index.md` — every paper with verification
  status + citation-verification policy
- `docs/research/not_pursued.md` — every dismissed approach with
  structural reasoning + "revisit-when" conditions

#### 13.11.21 net post-adversarial state

**LANDED CLASS-CHANGES** (1):
- Narrowing for kernel-faithful K-feasible non-Sub-and-(Var0,Var1)-
  Sub-rooted targets. Empirically validated against 169 adversarial
  probes with zero bugs.

**DROPS** with structural reasoning (10+):
- Operadic OGF (Spike B) — infinite GB + D-algebraic ≠ D-finite
- FTA intersection (Spike C) — frontier-DP structural equivalence
- STG rewriting substrate (G3) — wrong cost component
- TA-with-constraints + D-finite census (G4) — refuted; open math problem
- SGP K-min lower bound (A4) — 3-7× loose
- Streaming/external memory as class-change — engineering only
- ~30 prior items per `not_pursued.md`

**Complexity warning**: polynomial-order termination can be N2EXPTIME in the
source literature, and KBO reachability can be PSPACE-complete, but these are
not proved lower bounds for this EML search. Treat them as conditional
transfer risks until the exact local reduction is written down. Average-case
can still be polynomial (narrowing's empirical behavior is consistent with
this).

**Round-5 open questions in progress** (4 parallel agents):
- V1 (Haiku): systematic citation verification of literature_index.md
- O1: extend canon_size_class to K=17 (~91M canons, 30-60 min)
- O2: **MEASURED 2026-05-24 — NEGATIVE RESULT.** Yurkevich rigid-test
  D-finite guessing across `(r, d) ∈ [1, 3] × [0, 3]` rules out every
  honestly-testable low-order P-recursive recurrence for `|R_K|` at
  `N = 8` measured terms. The only candidate at `(r=1, d=3)` is a
  zero-slack exact-fit that produces non-integer forward values and
  overshoots the `K=17` anchor by 1.43×. Consistent with the existing
  §13.11.21 D-algebraic conclusion. Full results, sweep table, and
  next-step measurements in `docs/research/dfinite_guess_results.md`;
  reproducer at `crates/eqsat-synth-spike/tools/dfinite_guess.py`.
- O3: hybrid narrowing + kernel-approximate for K=17 Mul/Div

#### 13.11.22 Round-5 closure + Round-6 follow-ups MEASURED 2026-05-24

**V1 Haiku citation audit** (`literature_index.md §10`): 44 entries
audited. 28 (63.6%) verified; 13 (29.5%) partial (co-author omissions);
1 (2.3%) hallucinated (Meseguer-Thati → Escobar-Meseguer-Sasse); 2
unverifiable (paywall / future). **Round-4 spot-check missed 12 of 16
defects** — full audit was necessary. Policy block updated:
WebFetch-verify before propagation.

**O1 canon_size_class through K=17** MEASURED:
- Build wall-clock: 338 s (~5.6 min)
- Peak RSS: **~91 GB** (right at the 94 GB host envelope)
- **\|R_17\| under kernel-FAITHFUL = 103,019,380**
  (+12.7% over GPU's kernel-faithful + approximate anchor 9.14×10⁷)
- The divergence is the kernel-approximate rules' merge contribution.
  The 8 |R_K| terms used by O2 D-finite guess are all kernel-faithful;
  the new K=17 anchor is the consistent kernel-faithful value.
- Existing K=11/K=13/K=15 narrowing tests still pass.
- Code: `crates/sat-explore/src/k15.rs::canon_size_class_through_k17()`
  + `tests/canon_size_class_k17_build.rs`.

**O3 kernel-approximate inversion catalog** (`crates/sat-explore/
docs/kernel_approximate_inversion.md`): 12 rules across 4 classes,
NONE structurally invertible. Side-finding: the identity
`Recip(Mul(Recip(x), Recip(y))) ≡ Mul(x, y)` is actually
**kernel-FAITHFUL** (the `recip_mul` rule), not approximate as G2
originally claimed. The sat-explore mirror's `canonical_recip` was missing this
case — a soundness gap. **NL2 landed the fix with no K≤15 count shifts.**

**K=17 Mul ref tree probe** (`tests/narrowing_k17_mul_approximate.rs`):
under kernel-faithful, canonicalizes to long
`Recip(Exp(Sub(Exp(Sub(Exp(1), Sub(Exp(1), Ln(Ln(Recip(V0))))))), Ln(V1))))`.
Collapse to `Mul(V0, V1)` requires `sub_x_sub_x_y` (approximate,
non-linear-variable). **K=17 Mul/Div remain out-of-scope for narrowing**
even after the canonical_recip fix.

**Round-6 follow-ups**:

- **NL1 — MEASURED 2026-05-24, NEGATIVE RESULT for the historical replay
  input at N=9 (strengthens O2).** D-finite re-guess at 9 terms with the
  context-sensitive
  `|R_17| = 103,019,380`. Every honestly-testable `(r, d)` returns
  `no_solution (full rank)`: 7 ruled-out pairs at N=9 vs 6 at N=8.
  The O2 (r=1, d=3) zero-slack curve-fit is now **overdetermined**
  (7 unknowns vs 8 equations); the 8-equation system has full rank
  8, the nullspace collapses to {0}, and the script returns
  `no_solution`. **This directly verifies the O2 curve-fit reading**
  — the unique N=8 solution at (1, 3) was an artifact of an
  invertible 7×7 system, not a recurrence the underlying sequence
  satisfies. The pairs (r=2, d=2) and (r=3, d=1) are 1-slack
  underdetermined (null-dim 2 each, down from null-dim 3 at N=8);
  they need one more measured term (`|R_19|`) to become honest
  0-slack tests at N=10. No (r, d) pair produced a unique candidate
  recurrence at N=9, so no K=19/K=21 predictions are emitted.
  Growth ratios `|R_15|/|R_13|=12.29`, `|R_17|/|R_15|=10.54` are
  stabilizing near 10–12×, consistent with the algebraic-OGF
  asymptotic `c·μⁿ·n^{−3/2}` from §13.11.19. Full sweep table,
  system ranks, and next-measurement schedule in
  `docs/research/dfinite_guess_results.md` § "Updated sweep with
  9 terms"; reproducer at
  `crates/eqsat-synth-spike/tools/dfinite_guess.py`. **Net verdict for the
  replay input:** no honestly testable low-order candidate survives at N=9.
  This is not current F4-context evidence until the sequence is regenerated.
- **NL1b — MEASURED 2026-05-24, NEGATIVE RESULT for the historical replay
  input at r ≤ 3, d ≤ 2.** D-finite re-guess at 10 terms with the
  SFC1-landed kernel-faithful `|R_19| = 1,065,066,195` (Grace
  Blackwell host, set-identity verified against the same-host 128-bit
  baseline; RTX 4090 anchor differs by 2 forms — pre-existing
  host-specific delta). The two previously 1-slack-underdetermined
  pairs `(r=2, d=2)` and `(r=3, d=1)` are now zero-slack honest and
  **both produce unique non-trivial nullspace vectors with ALL-ZERO
  residuals across the 10 measured terms** — exactly the rigid-test
  boundary position the (1, 3) candidate occupied at N=8. The
  integer-output forward sanity check rejects both:
  * `(2, 2)`: predicted `|R_21| ≈ 9.81×10⁹` with a 33-digit
    denominator; `|R_23| ≈ 7.74×10¹⁰` with a 67-digit denominator.
  * `(3, 1)`: predicted `|R_21| ≈ 1.16×10¹⁰` with a 28-digit
    denominator; `|R_23| ≈ 1.28×10¹¹` with a 53-digit denominator.
  Both are textbook curve-fit signatures — clean integer fit on 10
  divisions, catastrophic rational blow-up on the 11th. Net
  negative-space tally: **9 ruled-out (r, d) pairs at N=10** (7
  `no_solution` + 2 `non_integer_forward`) vs 7 at N=9 vs 7 at N=8.
  Growth ratio `|R_19|/|R_17| = 10.34` confirms the 10–12× plateau,
  reinforcing the `c·μⁿ·n^{−3/2}` algebraic-OGF asymptotic from
  §13.11.19. **For this replay input, the D-algebraic /
  not-low-order-D-finite conclusion reaches the intended rigid-test boundary
  at `r ≤ 3, d ≤ 2`; it must be regenerated before being used as current F4
  evidence** — exactly the strengthening predicted in the N=9 NL1
  "Next-step measurements" block. For the replay input, K=21 is
  not needed for the `r ≤ 3, d ≤ 2` rectangle; the remaining underdetermined pairs
  `(2, 3)`, `(3, 2)`, `(3, 3)` would only become honestly testable
  at N=13/14, and three separate integer-rationality rejections at
  three successive rigid-test boundaries have driven the base rate
  for a real low-order D-finite recurrence to effectively zero. Full
  sweep table, explicit recurrences, and rationality verdicts in
  `docs/research/dfinite_guess_results.md` § "N=10 sweep with K=19";
  reproducer at `crates/eqsat-synth-spike/tools/dfinite_guess.py`
  (now pinned to the 10-term sequence). **Net verdict for the replay input:**
  no low-order candidate survives 0-slack acceptance at `r ≤ 3, d ≤ 2`. Current
  F4-context evidence requires regenerated provenance before making the same
  claim.
- **NL2 — MEASURED 2026-05-24, LANDED with NO |R_K| shifts.**
  `canonical_recip` mirror fix in `crates/sat-explore/src/k5.rs:495-510`
  adds `Canon::Mul(a, b) => canonical_mul(canonical_recip(*a), canonical_recip(*b))`
  matching the kernel-faithful `recip_mul` rule (standard_rules.cuh:660 +
  egglog `recip_mul` in kernel_syntax.rs:1165). `canonical_mul` audited
  against the kernel-faithful Mul rule set; no additional changes needed.

  **All 128 non-ignored sat-explore tests pass post-fix.** Critically:
  the K=15 add, K=11 sub, K=11 ln, K=17 Mul (correctly infeasible in
  100 ms), 169-probe adversarial battery, and Items 8+31 prune tests ALL
  still pass. The historical NL2 speedups were 7,541× / 12,262× / 459×;
  the current audited release replay is 7,298× / 12,533× / 456×.

  **|R_K| measurements UNCHANGED at K≤15** (re-measured before/after):
  - K=1..13: 4, 13, 85, 722, 7010, 72946, 795592 (identical)
  - canon_size_class K≤13 total: 870,009 (identical)
  - canon_size_class_through_k15: 9,777,461 (identical)

  **Why no shift?** Bottom-up canonical enumeration only constructs
  `Mul` as the innermost argument of `Ln(...)` (via `SubLnLn → Ln(Mul(a, Recip(b)))`).
  No enumerated form ever materializes `Recip(Mul(_, _))` because
  `Recip` is always applied to `Ln`/`Var`/`Recip`/leaf, never to `Mul`.
  The mirror divergence is REAL (constructible by hand) but does not
  affect any K≤15 |R_K| count along the actual enumeration path. The
  K=17 anchor 103,019,380 should therefore also be unchanged (full
  re-measurement skipped — costs ~5.6 min + 91 GB RSS).

  **Class-change preserved**: K=17 Mul/Div still infeasible under
  kernel-faithful (`sub_x_sub_x_y` is kernel-approximate; O3 catalog
  applies unchanged). Narrowing scope = "kernel-faithful K-feasible"
  is unaffected by the mirror fix.

  Workspace `Cargo.toml` deps restored as housekeeping during the
  agent's session (rustsat, rustsat-cadical, hashconsing, ph) — these
  had been clobbered by a failed `git stash`. Restoration verified
  green.

#### 13.11.22 net state (post-round-5, mid-round-6)

**LANDED CLASS-CHANGES** (1): Narrowing for `sat-explore`
representable-subset K-feasible targets, 169-probe adversarial-validated.

**ANCHORS** (citation-independent measurements):
| K | \|R_K\| | Source/context |
|---|---|---|
| 1-15 | 4, 13, 85, 722, 7010, 72946, 795592, 9777461 | `sat-explore` exact-with-Undef / representable-subset context |
| 17 | 103,019,380 | historical `sat-explore` K17 anchor; context-sensitive |
| 17 (GPU frontier first-at-K/non-Undef) | 9.14×10⁷ | CLAUDE.md anchor |
| 19 | 1,065,066,195 | GPU frontier/Scheme A context, Grace Blackwell host, MEASURED 2026-05-24; RTX 4090 anchor differs by 2 forms |
| 21 | unmeasured | Blocked on RAM per STATUS.md §2.1; not required for the replay-input `r ≤ 3, d ≤ 2` D-finite rectangle, but current-context evidence requires regeneration first |

**Soundness gaps in `sat-explore` mirror** (discovered as bycatch):
1. G2: Ln narrowing required `canonical_recip(canonical_recip(arg))`
   composition — FIXED in `narrowing.rs`
2. O3: `canonical_recip` missing `RecipMul` case — FIXED in NL2 with no K≤15 count shifts

**Cumulative DROP count** (~12 distinct candidates, all with structural
proofs documented in `not_pursued.md`).

**Documentation captured in-repo**:
- `docs/research/k_minimal_synthesis_strategies.md` §13.11.19-22
- `docs/research/literature_index.md` (with §10 Haiku audit table)
- `docs/research/not_pursued.md`
- `docs/research/dfinite_guess_results.md`
- `crates/sat-explore/docs/fta_intersection_spike.md`
- `crates/sat-explore/docs/kernel_approximate_inversion.md`
- `crates/eqsat-synth-spike/docs/operadic_ogf_spike.md`
- `STATUS.md` (rounds 13-14 row updated)
- Test files documenting each measurement

**Reproducers**:
```
# Narrowing class-change (LANDED, ~2 ms):
nix develop .#cuda --command cargo test -p sat-explore --release \
    --test narrowing_k15_add --test narrowing_k11_sub \
    --test narrowing_k11_ln --test narrowing_adversarial -- --nocapture

# K=17 canon_size_class build (~5.6 min, 91 GB):
nix develop .#cuda --command cargo test -p sat-explore --release \
    --test canon_size_class_k17_build -- --ignored --nocapture

# Operadic OGF spike reproducer:
cd crates/eqsat-synth-spike/tools && singular operadic_probe.sing

# D-finite guess reproducer:
python3 crates/eqsat-synth-spike/tools/dfinite_guess.py
```

#### 13.11.23 Closure summary — approach / result / interpretation / decision per investigation

This is a flat audit of every investigation undertaken during §13.11
rounds 14 through 7-rounds-since-then. For each approach: what was
tried, what the measurement showed, what that taught us, the decision,
and the blocker (if any) that would re-open the investigation.

##### 13.11.23.1 Narrowing class-change (LANDED)

- **Approach**: per-operator backward narrowing on the `sat-explore`
  representable-subset canonicalization mirror. Each canonical root operator gets a
  source-rule-inverse table (Add→SubXSubZeroY, Exp→SubXZero default,
  Recip→SubXZero default, Mul→SubLnLn interior, Ln→3-rule fan-in, Sub→
  default-fallthrough irreducibility predicate per López-Rueda-
  Escobar-Sapiña arXiv:2307.06348). Memoize on (canon, K_target).
  Fall back to brute-force enumeration at K ≤ 9 base cases.
- **Result**: current post-fix release timing gives K=15 Add(Var0, Var1)
  in 1.56 ms = **7,298×** vs the 11.37 s pruned-SAT baseline
  (original was 227 µs / 49,938× but relied on a soundness bug).
  K=11 Sub: 71.6 µs (**12,533×**). K=11 Ln: 1.97 ms (**456×**).
  K=17 Mul remains infeasible in the `sat-explore` representable subset.
  169-probe adversarial battery
  (`narrowing_adversarial.rs`) caught 0 bugs across 10 categories.
  9 extended targets (Sub-rooted non-trivial, deeply-nested Ln,
  Recip-of-complex, mixed-operator, repeated-leaf) all PROMOTE.
- **What it taught us**: Round-13 §13.5 measured raw-tuple population
  (Sub-dominated, 61-73% Sub-collapse) and concluded MITM-by-narrowing
  was permanently dead. That measurement was on the WRONG axis. The
  |M_K| structural distribution shows 100% of non-Sub-rooted forms
  are narrowing-unique (single source rule); the Sub case becomes
  narrowing-unique once the irreducibility predicate prunes the 10
  non-applicable rules.
- **Decision**: LANDED. First measured algorithmic-class change in
  the project's history. Empirical poly(K) wall-clock; theoretical
  foundation is weaker (de Oliveira Oliveira 2016 FPT-in-depth
  applies to LINEAR TRSs; EML has 6 non-linear rules), but the
  measurement is the load-bearing evidence.
- **Blocker for extension**: kernel-approximate targets (Mul/Div at
  K=17) require non-structural inverse matching — O3 catalog confirms
  none of the 12 kernel-approximate rules structurally invert. The
  narrowing scope is precisely "kernel-faithful K-feasible".
- **Reproducer**: `cargo test -p sat-explore --test
  {narrowing_k15_add,narrowing_k11_sub,narrowing_k11_ln,narrowing_k17_mul,narrowing_adversarial,narrowing_extended}`.

##### 13.11.23.2 Operadic Gröbner basis (DROPPED)

- **Approach**: Khoroshkin-Piontkovski arXiv:1202.5170 — if a
  non-symmetric operad has finite Gröbner basis, the EGF of normal-
  form dimensions is differentially algebraic (D-algebraic). Encode
  EML kernel-faithful rules as colored-operad relations. Use
  Singular letterplace + Maxima diagnostic.
- **Result**: 6 of 56 kernel rules are non-linear (SubSelf,
  SubXSubXY, SubSubXYSubXZ, SubSubXYX, MulInverseCancel, AddInverse)
  — cannot encode in set-theoretic colored operad (no diagonal).
  AC-orbits generate infinite shuffle-relation families
  (`Ψ_n = Sub(Add(x_1,…,x_n), Add(x_1,…,x_n))` needs n!). Linear-binary
  subset GB terminated at 18 polynomials in <30 s; adding 26 non-linear
  instantiations: GB grew to 38 but fails to reduce
  `Sub(Add(Var0,Var1), Add(Var0,Var1))` → Zero. Maxima Δ²α[17] = −0.539
  (3 orders larger than Δ²α[13] = +0.037) empirically refutes
  algebraic-OGF.
- **What it taught us**: (a) Set-theoretic algebraic frameworks
  cannot handle non-linearity; (b) even if Spike B had succeeded
  (finite GB), Khoroshkin-Piontkovski only gives D-ALGEBRAIC, NOT
  D-finite — no O(K) per-term recurrence guarantee. The earlier
  framing "O(K) closed-form |R_K|" overstated the achievable result.
- **Decision**: DROP with structural proof.
- **Blocker for re-investigation**: would require either (a) lifting
  non-linearity into the algebraic substrate, (b) restricting to a
  linear sub-system and accepting an approximate |R_K| upper bound,
  or (c) waiting for a published framework that combines equational/AC
  TA with D-finite (not just D-algebraic) census GFs — currently a
  genuine open mathematical problem.
- **Reproducer**: `crates/eqsat-synth-spike/tools/operadic_probe.sing`
  (Singular) + `k_ratio_robustness.mac` (Maxima).

##### 13.11.23.3 FTA intersection (DROPPED with equivalence)

- **Approach**: Wang-Dillig-Singh OOPSLA'17 + POPL'18 — build
  version-space FTA accepting "all K-bounded programs", intersect with
  target singleton FTA, check reachability.
- **Result**: Wang's DACE codebase and Miltner Contata are paper-only
  (GitHub 404). Independent investigation showed `frontier-DP` at
  `crates/gpu-search/src/launch_frontier.rs:1873-2155` IS already the
  A_K ∩ A_target reachability algorithm (states = canonical Fp128
  fingerprints; transitions = GPU join kernel; bottom-up saturation =
  K-layer loop; cross-layer registry does multi-target intersection
  in a single pass — strictly more general than Wang-Dillig).
- **What it taught us**: the project already does FTA-intersection
  synthesis on the GPU. The Wang-Dillig DACE pattern adds CEGAR
  refinement, not new algorithmic class — refinement is the value-add
  for unknown-semantics targets, which doesn't apply here.
- **Decision**: DROP with structural-equivalence proof. The new
  contribution is making the equivalence explicit (frontier-DP = FTA
  reachability) — useful for future agents proposing FTA work.
- **Blocker for re-investigation**: would require a problem variant
  where Wang-Dillig's CEGAR over partial-semantics targets actually
  applies — not the K-minimal exhaustive-canonicalization problem
  we have.
- **Reproducer**: `crates/sat-explore/docs/fta_intersection_spike.md`
  (analysis only; no measurement needed for the structural proof).

##### 13.11.23.4 STG / Top-DAG as rewriting substrate (DROPPED)

- **Approach**: Lohrey-Maneth-Reh Algorithmica 2018 — Straight-Line
  Tree Grammars give O(1) subtree-equality after O(m) preprocessing.
  Hypothesis: canonicalization work O(|R_K|·K) → O(|R_K|·log K).
- **Result**: cost-profile measurement
  (`stg_canonicalization_bench.rs`) showed subtree-equality is only
  **12% of canonicalization wall-clock, FLAT in K**.
  `Canon::PartialEq` short-circuits at ~1.02 visits/call. Hashcons-id
  (O(1) equality via interning) gives 1.75× at K=11 → 1.73× at K=13
  — slightly DECREASING with K. Re-Pair on the hashcons DAG GROWS
  grammar by 1.17×.
- **What it taught us**: STG optimizes the wrong cost component. The
  hot path is allocation (~50%) + sort-key hashing (~25%) + rule
  probing (~13%), not subtree equality. **Generalizable rule**: any
  substrate selling "O(1) subtree equality" is selling a 12% (flat)
  win on this workload.
- **Decision**: DROP. The cost-profile diagnostic is now a
  PRE-INVESTIGATION REQUIREMENT for any future compressed-substrate
  proposal.
- **Blocker for re-investigation**: would need the canonicalization
  cost profile to shift (e.g. a different intern strategy that
  makes equality the bottleneck) — unlikely given hashcons is already
  near-optimal.
- **Reproducer**: `cargo test -p sat-explore --release --test
  stg_canonicalization_bench`.

##### 13.11.23.5 TA-with-constraints + D-finite census GF (RETRACTED)

- **Approach**: G4 agent hypothesized combining Bogaert-Tison 1992
  brother-equality TA + Verma 2003 AC tree automata + "Frasca-Caccia
  2024 holonomic TA" would give a D-finite census GF for non-linear
  + AC, computable in O(K).
- **Result (A2 adversarial verification)**: G4's headline claim was
  built on hallucinations.
  1. "Frasca-Caccia 2024" — author attribution FABRICATED. Real
     paper arXiv:2407.08218 is by Ait El Manssour, Cheval,
     Shirmohammadi, Worrell, titled "Differential Tree Automata".
  2. Paper proves **D-ALGEBRAIC**, NOT D-finite. D-algebraic
     satisfies a NONLINEAR polynomial ODE; no general O(K) per-term
     recurrence. Paper itself states it "goes beyond differentially
     finite series."
  3. Paper does NOT address constraints OR AC. No published paper
     combines equational/AC TA with D-finite OR D-algebraic census
     GF analysis.
- **What it taught us**: agent-reported citations require independent
  WebFetch verification BEFORE propagation. Round-4 adversarial pass
  caught 4 hallucinated authorships; V1 Haiku full audit found a 5th
  (Meseguer-Thati → Escobar-Meseguer-Sasse) + 13 co-author omissions
  + 3 venue/year errors across 44 entries. ~36% citation defect rate.
- **Decision**: RETRACTED. Closing the gap "equational/AC TA +
  D-finite census GF" is a genuine open math problem (~PhD-thesis
  scale), not a 3-day prototype.
- **Blocker for re-investigation**: needs a publication that
  actually combines those two frameworks.
- **Reproducer**: see `literature_index.md` §3 corrected entries +
  CITATION-VERIFICATION POLICY block.

##### 13.11.23.6 State-compatible automaton completion (TRACK)

- **Approach**: Felgenhauer-Thiemann 2017 Information & Computation
  v253 "Reachability, confluence, and termination analysis with
  state-compatible automata" (citation verified by SCA1 + A2).
  Build 1-state FTA for {target}, iterate backward-image computation
  for each kernel rule with single-canon state anchoring (exact
  state-compatibility because EML canonicalizer produces singleton
  state languages).
- **Result**: K=11 Sub(Var0, Var1) in **9.92 µs** (13.2× faster than
  per-operator narrowing's 130.5 µs on the same target). State
  timeline 1→3→7→8→9→9, converged in 5 iterations. K=15 Add: 5.5 ms
  (3× SLOWER than narrowing's 1.85 ms — narrowing's size_class-
  informed BothCarry split wins). Coverage probe across 200 sampled
  K-feasible canons: per-operator narrowing succeeded on ALL 200;
  FTA had no narrowing-failure to recover from. K=11 Ln(Var0):
  FTA accepts only K-minimal preimages (K=7); cannot model
  collapse-chain padding to K=11 that narrowing achieves via
  enumeration.
- **What it taught us**: state-compatible completion is sound and
  ~13× faster on K-MIN extraction at K=11 Sub, but provides NO
  coverage extension over per-operator narrowing for the EML
  kernel-faithful rule set. The procedure has no "padding mode" for
  non-K-min preimages.
- **Decision**: TRACK — not class-change-extending, but kept in-repo
  (`crates/sat-explore/src/state_compatible_fta.rs` 708 LoC) for
  possible future reuse if kernel-approximate Mul-commutativity rules
  are added where per-operator narrowing's single-inverse-per-dispatch
  might miss coverage.
- **Blocker for re-investigation**: a new rule extension that breaks
  per-operator coverage.
- **Reproducer**: `cargo test -p sat-explore --test
  state_compatible_completion_spike`.

##### 13.11.23.7 Smallest Grammar Problem K-min lower bound (DROPPED)

- **Approach**: Charikar et al. 2005 — `lz77_lower ≤ K_min` always
  (mathematical lower bound, polynomial-time computable via Re-Pair).
  Hypothesis: short-circuit narrowing/SAT when target's smallest-
  grammar size > K_target.
- **Result**: 0 TIGHT / 3 INTERMEDIATE / 5 LOOSE on 8 measured
  targets. Mean ratio m\*/K_min = 0.34 (loose by 3-7×).
  `Add(Var0,Var1)` raw_size=3, K_min=15 → ratio 0.20.
- **What it taught us**: K_min is determined by INTRODUCTION-RULE
  CHAIN LENGTH (the 15-node SubXSubZeroY-mediated tree for Add),
  NOT syntactic compressibility of canonical-form output. SGP
  captures only the latter. Every target in `canon_size_class` is
  O(1) lookup; out-of-class targets all have raw_size ≤ 3, so SGP
  can't beat the size_class fast-fail.
- **Decision**: DROP. Mathematically sound but not useful for our
  workload.
- **Blocker for re-investigation**: a different canonicalization
  regime where canonical forms are LARGE relative to K_min.
- **Reproducer**: `cargo test -p sat-explore --test
  smallest_grammar_lower_bound`.

##### 13.11.23.8 D-finite |R_K| recurrence at low order (DROPPED for stale replay input)

- **Approach**: Yurkevich arXiv:2209.03059 rigid-test sweep across
  `(r, d) ∈ [1, 3] × [0, 3]` for a P-recursive recurrence on |R_K|.
  At N=8 (K=1..15), N=9 (+K=17), N=10 (+K=19) — successively
  expanding the honest-test region.
- **2026-05-25 audit caveat**: this block is a historical NL3 replay. The
  input prefix is stale relative to the current F4-verified low-K counts, so
  the conclusion below must not be promoted as a watertight result for the
  current count context until rerun.
- **Result** (three rounds: O2 / NL1 / NL3):
  - **N=8**: 6 (r,d) pairs ruled out (full rank); (1,3) zero-slack
    "candidate" but forward iteration produces 10¹⁷-denominator
    rationals → curve-fit artifact suspected.
  - **N=9**: (1,3) becomes overdetermined (8 eq vs 7 unk, rank 8,
    nullspace = {0}) → curve-fit suspicion CONFIRMED. (2,2) and
    (3,1) still 1-slack underdetermined.
  - **N=10**: (2,2) and (3,1) become 0-slack honest. Both produce
    null-vectors but predict K=21 with 28-33 digit denominators →
    SAME curve-fit signature. REJECTED via integer-output check.
- **What it taught us**: three successive 0-slack curve-fit
  rejections + the consistent `c·μⁿ·n^{−3/2}` algebraic-OGF
  asymptotic + the operadic-OGF DROP all converge on
  D-ALGEBRAIC-NOT-LOW-ORDER-D-FINITE. The prior probability of a
  real low-order D-finite recurrence is now ≈ 0.
- **Decision**: DROP for the replay input. Current-context D-finite rejection
  remains pending on regenerated provenance.
- **Blocker for re-investigation**: regenerate the current sequence first;
  K=21 would only enable (2,3)/(3,2)/(3,3) honest tests after more terms.
- **Reproducer**: `python3 crates/eqsat-synth-spike/tools/
  dfinite_guess.py`.

##### 13.11.23.9 Items 8 + 31 SAT prune (LANDED, constant factor)

- **Approach**: per-§13.11.17 Item 8 (subtree-K-minimality
  pre-filter) + Item 31 (root-Undef prune). For each (shape, leaves)
  combo, check (a) every subtree's canon appears at its slot's K
  in `canon_size_class`, (b) the root canon is not Undef. Emit a
  single blocking clause for filterable combos.
- **Result**: K=15 add per-shape parallel: 96.77% body-clause
  reduction (871.6M → 28.1M); wall-clock 267 s → 11.37 s (23.5×).
  Only 8 matching combos exist in the entire 28.1M K=15 search space
  (all in shape 210). At K=17: 96.7742% (vs K=15's 96.7740%) —
  TRULY constant-factor, does NOT amplify with K.
- **What it taught us**: pruning is genuinely constant-factor
  (within ε), confirming the user's intuition about Items 8+31
  being constant-improvement not class-change. The 23.5× win is
  real and load-bearing for K=15 add SAT, but does NOT scale
  beyond constant.
- **Decision**: LANDED for K=15. Generalize to other K via the
  same encode_k_for_shape_pruned pattern when needed.
- **Blocker for K=17+ extension**: K=17 has 374.9 M raw × 0.0323
  residual = 12.1 M residual blocking clauses, ~13× more SAT-solve
  work than K=15 — plan for that scaling.
- **Reproducer**: `cargo test -p sat-explore --test
  {k15_prune_audit,k15_add_pruned_parallel}`.

##### 13.11.23.10 Build-speedup (LANDED)

- **Approach** (per `docs/research/build_speedup.md`):
  1. Tier 1: `[profile.test-fast]` / `[profile.dev-fast]` applied;
     `cubin_freshness_mtime` remains a follow-up
  2. Tier 2: `gpu-bases-full` feature (default off; five generated EML
     kernels plus scatter vs the full per-basis kernel zoo)
  3. Tier 2: `sat` feature gate in `sat-explore` (skip CaDiCaL build)
  4. Tier 3: `egglog` feature gate in `expr-dag` (default on for
     compat; off for fast iteration)
- **Result**: cold gpu-search release build improved from the historical
  all-bases **38m+** path to an EML-default path. The original BT5 foreground
  run measured **3m44s** via `/tmp/eml_only_build.log` (exit 0, 6.16 GB peak
  RSS); the later isolated E2 audit measured the default `gpu-search --lib`
  release build at **4m47.41s** with 6.3 GB max RSS and a no-op rebuild at
  0.07s. `expr-dag` without
  egglog: 0.22 s (was multi-minute). `sat-explore --no-default-features`:
  drops ~3 min user-time saved (CaDiCaL bindgen + C++ build elided).
- **What it taught us**: the dominant cost is nvcc (70 TUs × 2.5 min)
  + transitively pulled-in egglog. Default emit only EML. BT9
  monomorphization audit confirmed `Canon`/`KernelBasis` are plain
  non-generic types — the 5.4 GB rlib is `include_bytes!`-embedded
  CUBINs (3 GB), NOT codegen blowup. The hypothesis of
  monomorphization quadratic blowup was REFUTED.
- **Decision**: LANDED. Build-speedup work converges on ~10× cold
  rebuild improvement for the typical "edit Rust code, run sat-explore
  tests" workflow.
- **Blocker for further win**: removing `include_bytes!` of CUBINs
  (would drop rlib 5.4 GB → 50 MB) requires a runtime-loading refactor
  with test-harness audit; not applied this round.
- **Reproducer**: per `docs/research/build_speedup.md` §Reproducer.

##### 13.11.23.11 Proof-producing SAT smoke (LANDED, externally checked)

- **Implementation**: `crates/sat-explore/tests/k11_sub_proof_smoke.rs`.
  The ignored integration test builds exact-size CNFs over the K=11
  two-variable alphabet for K=1/3/5/7 and shape-sharded K=9.
  It attaches CaDiCaL binary-DRAT tracing to every UNSAT solve, writes a
  temporary DIMACS CNF, hashes it, checks each binary proof with nixpkgs
  `drat-trim -i -L`, emits LRAT, records check time and SHA-256 hashes, then
  removes the temporary CNF.
- **Run**:
  `nix develop .#cuda -c cargo test -p sat-explore --test k11_sub_proof_smoke k11_sub_minimality_binary_drat_smoke -- --ignored --nocapture`
- **Measured 2026-05-25**: 18 proof records, 106,549,946 total binary-DRAT
  bytes, 46,193,900 total LRAT bytes, 14/14 K=9 shape shards covered exactly
  once, all checked by `drat-trim -i -L`. Debug test wall-clock with LRAT
  checking: 29.26 s. Manifest + summary:
  `target-audit/proof-smoke/k11_sub_minimality/{manifest.tsv,summary.json}`.
- **Replay verifier**:
  `nix develop .#cuda -c cargo test -p sat-explore --test k11_sub_proof_smoke k11_sub_minimality_replay_manifest_verifier -- --ignored --nocapture`
  passed in 20.27 s. The verifier regenerates each CNF from the manifest,
  compares the CNF/proof/LRAT SHA-256 hashes and byte counts, re-checks
  binary DRAT with `drat-trim -i`, and independently checks LRAT with
  `lrat-check`.
- **Replay CLI**: `crates/sat-explore/src/proof_artifact.rs` and
  `crates/sat-explore/src/bin/proof_replay.rs` factor the replay-critical
  manifest parser, exact CNF regeneration, DRAT replay, LRAT replay, and
  SHA-256 verification out of the ignored test. The library now also
  classifies manifest coverage by finite expansion of the K=9 leaf-cube
  cover, including row count, uncovered assignments, overlap assignments,
  maximum cover multiplicity, and disjointness. Replay distinguishes the 18-row
  `coverage=complete-k<11-lower-bound` artifact from a complete single
  shape-shard split, arbitrary complete cube covers, and partial
  completion-cube subspaces. The same classification can be run without
  replaying proofs via
  `proof_replay coverage <artifact-dir|manifest.tsv>`; `coverage-json`
  emits finite coverage metadata as structured JSON for later
  proof-composition tooling, but it now explicitly records
  `scope=coverage-metadata-only` and `proof_replayed=false`. Use
  `proof_replay replay-json <artifact-dir|manifest.tsv>` when downstream
  tooling needs a structured report after full DRAT/LRAT/`lrat-check`/
  `cake_lpr` replay succeeds. Reproducer:
  `nix develop .#cuda -c cargo run -p sat-explore --bin proof_replay -- replay target-audit/proof-smoke/k11_sub_minimality`
  passed on the 18-row minimality manifest, the complete shape-0 leaf split,
  and both partial completion-cube manifests.
- **Soundness guards in the smoke**: the checked-in K=11 reference witness
  and solver-produced witness both post-check to `Sub(Var0, Var1)`. For each
  lower exact size, the test brute-forces the canonicalization mirror and
  aborts on either an exact target hit or a polynomial-hash collision before
  trusting the fingerprint CNF result.
- **Target-hash blocking encoding (measured win, 2026-05-26)**:
  `proof_artifact.rs` now supports an explicit manifest `encoding_variant`.
  Legacy rows default to `hash-implication-v1`; new rows can use
  `target-hash-blocking-v1`, which projects the fixed target hash into one
  blocking clause per nonmatching compatible `(shape, leaves)` assignment
  instead of emitting 31 hash-bit implications for every assignment and relying
  on later unit pins. New manifests write proof/LRAT paths relative to
  `manifest.tsv` and include `path_base=manifest-dir` plus
  `cake_lpr_checker_variant=cake_lpr`; the parser falls back to
  repo-root-relative legacy paths and default checker metadata for older
  artifacts. Reproducer:
  `nix develop .#cuda -c cargo test -p sat-explore --test k11_sub_proof_smoke k11_sub_minimality_exact_blocking_smoke -- --ignored --nocapture`.
  The resulting five-row full K<11 lower-bound artifact at
  `target-audit/proof-smoke/k11_sub_minimality_blocking_eval/` replays as
  `coverage=complete-k<11-lower-bound` with exact sizes `1,3,5,7,9`.
  Totals: 16,063 clauses, 187,845 DRAT bytes, 542,058 LRAT bytes, 0.027 s
  solver time, 0.280 s recorded `drat-trim -i -L`, and 0.087 s direct
  `lrat-check`, versus the older 18-row hash-implication package's
  6,268,705 clauses, 106,549,946 DRAT bytes, 46,193,900 LRAT bytes, and
  218.01 s recorded proof-check time. A focused shape-10 run
  (`k9_shape10_exact_blocking_shard_smoke`) writes
  `target-audit/proof-smoke/k11_sub_shape10_blocking_eval/` and replays as a
  complete disjoint 1024/1024 shape shard with one row, 1,095 clauses,
  9,968 DRAT bytes, 37,142 LRAT bytes, 0.0025 s solver time, and 0.056 s
  recorded proof-check time; the prior unsplit shape-10 hash-implication shard
  was 7,568,201 DRAT bytes and 18.76 s. This changes the immediate priority:
  optimize/prove the projected encoding and semantic side certificate before
  adding more equality cube covers.
- **Cube-split measurement**: the first shape/leaf cube split is negative.
  `k9_shape0_leaf0_cube_split_binary_drat_smoke` split K=9 shape 0 into four
  leaf-position-0 cubes and emitted
  `target-audit/proof-smoke/k11_sub_cube_eval/{manifest.tsv,summary.json}`.
  Aggregate cube artifacts were 29,698,982 DRAT bytes and 12,272,890 LRAT
  bytes versus the unsplit shape-0 shard's 7,573,731 DRAT bytes and 3,275,879
  LRAT bytes; aggregate recorded proof-check/LRAT time was 59.96 s versus
  19.44 s. Replay verifier passed in 15.77 s and now reports
  `coverage=complete-shape-shard internal=4 shape_id=0 split_leaf_pos=0`.
  This split increases proof work, so future cube-and-conquer evaluation must
  split on variables that materially simplify propagation rather than merely
  partitioning the table.
- **Complete shape-10 single-leaf split check**:
  `k9_shape10_single_leaf_cube_splits_smoke` measured all five complete
  four-row leaf-position splits for K=9 shape 10 and wrote per-leaf summaries
  under `target-audit/proof-smoke/k11_sub_shape10_leaf_splits_eval/`. Replay
  coverage classifies each leaf split as a disjoint 1024/1024 complete
  shape-shard cover. All five are negative versus the unsplit shape-10
  baseline. The best split is leaf 4: 29,695,142 DRAT bytes,
  12,269,647 LRAT bytes, and 56.60 s recorded `drat-trim -i -L`, versus
  unsplit shape 10's 7,568,201 DRAT bytes, 3,260,600 LRAT bytes, and
  18.76 s. The split family therefore validates the coverage machinery but
  does not preserve the partial-prefix propagation win.
- **Adaptive prefix cover check**:
  `k9_shape10_adaptive_prefix_cover_smoke` tested the natural first-mismatch
  decision-tree cover around the fast prefix `(leaf0,leaf1,leaf2,leaf3) =
  (0,0,1,0)`. This is a complete disjoint 13-row cover of all 1024 shape-10
  leaf assignments: 12 complement cubes plus the known four-leaf prefix cube.
  It is also negative. Aggregate artifacts are 84,481,814 DRAT bytes and
  39,266,465 LRAT bytes, with 141.19 s recorded `drat-trim -i -L`, versus the
  unsplit shape-10 shard's 7,568,201 DRAT bytes, 3,260,600 LRAT bytes, and
  18.76 s. The four deepest prefix rows remain fast (~0.48-0.53 s each), but
  the complement cubes dominate. This rules out a simple "fast prefix plus
  first mismatch complement" cover as a proof-work reduction.
- **Propagation-aware cube measurement**:
  `k9_shape10_all_but_one_completion_cube_smoke` was initially named too
  loosely: the code pins K=9 shape 10 plus all five leaf positions, enumerating
  the last leaf as four complete assignment cubes around the known
  `Ln(Var0)`-side prefix. The active table row is therefore fully determined
  in each subproblem. The result is mixed but useful: aggregate proof bytes
  increased versus unsplit shape 10 (22,855,292 DRAT bytes vs 7,568,201;
  12,004,104 LRAT bytes vs 3,260,600), while aggregate recorded
  proof-check/LRAT time dropped sharply (1.85 s vs 18.76 s; direct
  `lrat-check` adds 0.74 s). This is a partial subspace proof, not a full
  shape-shard split: 4/1024 leaf assignments are covered. Manifest + summary:
  `target-audit/proof-smoke/k11_sub_propagation_cube_eval/{manifest.tsv,summary.json}`.
  Replay verifier, including independent `lrat-check`, passed in 1.26 s and
  reports `coverage=partial-cubes` with 4/1024 assignments for shape 10.
- **True all-but-one prefix cube measurement**:
  `k9_shape10_four_leaf_prefix_cube_smoke` pins the same shape-10 prefix
  leaves 0..3 and leaves leaf 4 free, so one proof row covers the same 4/1024
  assignments as the four fully pinned rows above. Measured 2026-05-25:
  5,713,633 DRAT bytes, 3,001,019 LRAT bytes, recorded `drat-trim -i -L`
  time 0.421 s, direct `lrat-check` 0.189 s, replay verifier passed in
  1.24 s, and `proof_replay coverage` reports
  `shape_cube_coverage=internal=4:shape_id=10:covered=4/1024`. This corrects
  the prior "all-but-one" interpretation and is the better local split for
  this prefix. It still does not certify a whole shape shard. A complete
  one-free-leaf prefix partition for one K=9 shape would need `4^4 = 256`
  such rows; linear extrapolation from this row is about 1.46 GB DRAT,
  768 MB LRAT, and 108 s of recorded `drat-trim` time for one shape shard
  before considering all 14 K=9 shapes.
- **Coarser prefix-cube scaling check**: increasing coverage by freeing more
  leaves destroys most of the checker-time win. `k9_shape10_three_leaf_prefix_cube_smoke`
  pins leaves 0..2 and covers 16/1024 assignments with 5,713,532 DRAT bytes,
  3,002,540 LRAT bytes, 13.62 s recorded `drat-trim -i -L`, and 0.182 s
  direct `lrat-check`. `k9_shape10_two_leaf_prefix_cube_smoke` pins leaves
  0..1 and covers 64/1024 assignments with 7,405,059 DRAT bytes, 3,015,700
  LRAT bytes, 15.42 s recorded `drat-trim -i -L`, and 0.181 s direct
  `lrat-check`. The unsplit shape-10 baseline is 7,568,201 DRAT bytes,
  3,260,600 LRAT bytes, and 18.76 s recorded check time. Conclusion:
  prefix cubes are only attractive when they make the table row essentially
  unit-propagating; coarser prefixes approach the unsplit proof cost while
  still failing to cover the full shape shard.
- **Native CaDiCaL LRAT checker probe**: `k9_shape10_two_leaf_prefix_direct_lrat_checker_probe`
  confirms the local `rustsat-cadical` build exposes `ProofFormat::Lrat`,
  but the emitted 16,032,858-byte ASCII LRAT is rejected by nixpkgs
  `lrat-check` (`lrat_check_success=false`, 0.161 s to reject). The prior
  devshell had `drat-trim` and `lrat-check` only; no FRAT/GRAT/LIDRUP checker
  was available. A follow-up Nixpkgs search (`frat|grat|lrat|drat|veripb|cake_lpr|cadical|kissat`,
  filtered by package attr/name to avoid `grat` matching "integration") found
  no `frat`, `grat`, `veripb`, `cake_lpr`, `lrat-check`, or `lrat-trim`
  package attr; the only proof-checker package hit is still `drat-trim`.
  Nixpkgs does package proof-capable solvers (`cadical` 3.0.0, `kissat`
  4.0.4, `cryptominisat` 5.11.21 with FRAT output, and `picosat` with proof
  support), so `pkgs.cadical`, `pkgs.kissat`, and `pkgs.cryptominisat` were
  added to the devshell and probed directly. A toy UNSAT CNF's
  `cadical --lrat --no-binary` proof is accepted by `lrat-check`, but the
  real K=9 shape-10 two-leaf-prefix CNF is rejected even with
  `--externallrat=true`: `lrat-check` sees an introduced variable outside the
  original 121-variable DIMACS space (`122 -24 0`) and reports
  `NOT VERIFIED`. The top missing checker, `cake_lpr`, is now packaged in the
  local flake from `tanyongkiam/cake_lpr` and available in both devshells; a
  tiny DRAT→LRAT proof prints `s VERIFIED UNSAT`. `frat-rs` is also now
  packaged locally from `digama0/frat` and available in both devshells; both
  the tiny contradictory CNF and the real K=9 shape-10 two-leaf-prefix CNF
  pass `frat-rs from-drat` → `frat-rs elab` → `frat-rs lratchk` →
  `cake_lpr`. A follow-up external-DRAT comparison on the same CNF wrote
  `target-audit/proof-smoke/k11_sub_external_drat_compare_prefix2_eval/summary.json`:
  Nixpkgs CaDiCaL 3.0 produced a 7,414,556-byte binary DRAT checked by
  `drat-trim -i -L` in 15.23 s; the emitted 3,021,178-byte LRAT was again
  rejected by `lrat-check`, but accepted by `cake_lpr`. Nixpkgs Kissat 4.0.4
  produced a 7,403,632-byte binary DRAT, `drat-trim -i -L` took 14.91 s, and
  the 3,017,492-byte LRAT passed both `lrat-check` and `cake_lpr`. Therefore
  direct native LRAT/FRAT/LIDRUP/VeriPB output is not yet an acceptable
  replacement without a compatible converter/checker, but the conservative
  binary DRAT → `drat-trim -L` → `cake_lpr` path now works for both external
  CaDiCaL and Kissat on the real prefix CNF. `lrat-check` should remain a fast
  diagnostic checker, not the final authority for extended-variable LRATs.
  The `frat-rs` comparison on the same DRAT proofs wrote
  `target-audit/proof-smoke/k11_sub_external_frat_rs_compare_prefix2_eval/summary.json`:
  binary DRAT → `frat-rs from-drat` → `frat-rs elab` produced the same
  acceptance pattern (Kissat passes `frat-rs lratchk`, `lrat-check`, and
  `cake_lpr`; CaDiCaL passes `frat-rs lratchk` and `cake_lpr`, but not
  `lrat-check`) while cutting two-solver LRAT elaboration from 30.14 s to
  11.25 s. The generated intermediate FRAT files total 30,693,738 bytes and
  LRAT totals 6,030,327 bytes, nearly the same LRAT size as `drat-trim`.
  A native CryptoMiniSat 5.11.21 FRAT probe on the same CNF wrote
  `target-audit/proof-smoke/k11_sub_cryptominisat_frat_prefix2_eval/summary.json`:
  solve time 0.430 s, native FRAT 48,012,208 bytes, `frat-rs elab` 3.70 s,
  LRAT 3,008,883 bytes, and all three checkers (`frat-rs lratchk`,
  `lrat-check`, `cake_lpr`) accept.
  A GRAT comparison on the same external CaDiCaL/Kissat DRAT proofs wrote
  `target-audit/proof-smoke/k11_sub_external_grat_compare_prefix2_eval/summary.json`:
  total binary DRAT 14,818,188 bytes, total GRAT 2,865,681 bytes,
  `gratgen -b` 7.12 s, and `gratchk unsat` 0.83 s; both rows are verified
  UNSAT. The full existing 18-row K<11 manifest now has a checker-stack replay
  at `target-audit/proof-smoke/k11_sub_checker_stack_replay/summary.json`:
  retained LRAT is accepted by `cake_lpr`, post-hoc DRAT→FRAT→LRAT accepts
  under `frat-rs lratchk`, `lrat-check`, and `cake_lpr` for all 18 rows, and
  post-hoc DRAT→GRAT accepts under `gratchk unsat` for all 18 rows. Aggregate
  post-hoc FRAT is 220,264,852 bytes with 91.39 s `frat-rs elab`; aggregate
  GRAT is 22,610,911 bytes with 59.10 s `gratgen` and 6.01 s `gratchk`.
  A native full-lower-bound CryptoMiniSat run wrote
  `target-audit/proof-smoke/k11_sub_cryptominisat_frat_full/summary.json`:
  all 18 rows are UNSAT with native FRAT, total solver time is 6.78 s, FRAT
  bytes are 680,206,377, LRAT elaboration is 55.20 s, LRAT bytes are
  44,073,000, and all rows pass `frat-rs lratchk`, `lrat-check`, and
  `cake_lpr`.
- **Checker packaging priorities from current sources**: SAT Competition 2025
  requires UNSAT certificates and routes `proof.out` through DPR/cake_lpr,
  GRAT, or VeriPB pipelines
  ([SAT 2025 output format](https://satcompetition.github.io/2025/output.html)).
  The highest-priority missing package was therefore `cake_lpr`; it is now
  packaged locally. It is a CakeML/HOL4-verified LRAT/LPR checker, and the
  competition instructions use
  `drat-trim input.cnf input.drat -L input.lrat` followed by
  `cake_lpr input.cnf input.lrat`
  ([cake_lpr checker note](https://satcompetition.github.io/2025/downloads/checkers/cakelpr.pdf)).
  `frat-rs`/FRAT tooling is now packaged and measured as the next
  proof-conversion layer. The local result matches the paper's direction:
  real-prefix DRAT→FRAT→LRAT is 2.7× faster than `drat-trim -i -L` for
  LRAT emission on the two-solver comparison, and native CryptoMiniSat FRAT
  emits LRAT in 3.70 s for one solver row. FRAT is designed to reduce
  elaboration to LRAT (>84% median elaboration-time reduction and >94% median
  peak-memory reduction in the FRAT paper)
  ([FRAT LMCS 2022](https://lmcs.episciences.org/9357)). The VeriPB/CakePB
  stack is also now packaged: `veripb` 3.0.2 builds from crates.io, and
  `cake_pb`, `cake_pb_cnf`, and `cake_pb_wcnf` build from the CakePB assembly
  release. Smoke test: `veripb --elaborate` on upstream `version3/rup`,
  `veripb` rechecks the elaborated kernel proof, and `cake_pb` accepts it.
  This is the candidate path for certified richer/PB reasoning if symmetry
  breaking or cardinality reasoning moves out of clausal DRAT
  ([VeriPB](https://veripb.org/),
  [CakeML checkers](https://cakeml.org/checkers.html)).
  GRAT (`gratgen` + `gratchk`) is packaged as an independent formally
  verified DRAT-level cross-check. Smoke test: tiny CaDiCaL binary DRAT →
  `gratgen -b` → `gratchk unsat` prints `s VERIFIED UNSAT`; the same pipeline
  now also passes both the real prefix probe and all 18 existing lower-bound
  proof rows. The 2025 checker note describes the same DRAT/binary-DRAT to
  GRAT pipeline with a verified SML checker and competition-scale measurements
  ([GRAT checker note](https://satcompetition.github.io/2025/downloads/checkers/grat.pdf)).
  Upstream/current CaDiCaL and Kissat remain solver packages worth tracking:
  CaDiCaL-SC2025 and Kissat-VSA were the top UNSAT solvers in the 2025 result
  slides, while `kissat-sc2024` led the 2024 main track and CaDiCaL remained a
  strong baseline
  ([SAT 2025 slides](https://satcompetition.github.io/2025/satcomp25slides.pdf),
  [SAT 2024 results](https://satcompetition.github.io/2024/results.html)).
- **Propagation-aware control**: `k9_shape1_wrong_side_completion_cube_smoke`
  repeats the same all-leaves-pinned structure with the `Ln`-like suffix on
  the wrong side. It shows the same pattern: 22,855,292 DRAT bytes and
  12,004,104 LRAT bytes versus the unsplit shape-1 shard's 7,571,694 DRAT
  bytes and 3,275,129 LRAT bytes, but recorded proof-check/LRAT time drops
  from 14.29 s to 1.80 s (direct `lrat-check`: 0.75 s). This supports the
  narrower conclusion that completion cubes help checker time through
  propagation, not artifact size; they still require explicit coverage
  certificates before they can replace full-shape lower-bound shards. Replay
  reports `coverage=partial-cubes` with 4/1024 assignments for shape 1.
- **Proof-practice audit**: parallel source review confirms the conservative
  path remains binary DRAT emission plus checked LRAT retention. `drat-trim`
  documents binary DRAT input (`-i`) and LRAT output (`-L`)
  ([drat-trim README](https://github.com/marijnheule/drat-trim)), while LRAT's
  clause IDs/propagation hints make independent checking simpler than DRAT
  ([Cruz-Filipe/Heule/Hunt/Kaufmann/Schneider-Kamp 2017](https://arxiv.org/abs/1612.02353)).
  CaDiCaL 2.0 has broader native proof-format support including DRAT, LRAT,
  FRAT, and VeriPB
  ([Biere et al. 2024](https://link.springer.com/chapter/10.1007/978-3-031-65627-9_7)),
  and `rustsat-cadical` exposes `trace_proof` plus incremental solving under
  assumptions
  ([docs.rs](https://docs.rs/rustsat-cadical/latest/rustsat_cadical/struct.CaDiCaL.html)).
  Cube proof composition should be treated as a separate certificate layer:
  checked subproblem proofs plus an explicit finite cube-coverage proof, not
  concatenated DRAT files.
- **AND/OR scaffold**: `crates/sat-explore/src/and_or.rs` landed as a small
  certificate-shape prototype. It models the OR witness at K and the AND
  closed frontier of exact-size lower-bound evidence, with unit tests for the
  K=11 `Sub(Var0,Var1)` certificate shape and gap rejection. It is not yet an
  AO* search implementation.
- **Adversarial soundness audit (2026-05-26)**: reviewers confirmed the proof
  artifacts currently certify regenerated fingerprint CNFs, not standalone EML
  semantics. The smoke's brute-force target-hit/hash-collision checks are
  necessary but still depend on the `sat-explore::Canon` mirror. Concrete
  fixes from the audit landed: `Canon` now represents `PosInf` and handles the
  extended-real edge cases needed by the proof alphabet; the generated egglog
  `HasUndef` rules now render binary disjunction scopes as left/right faithful
  rules instead of one over-strong conjunction; reduced blocking manifests are
  artifact-relative; `coverage-json` is explicitly metadata-only; and a
  representative solver test checks `target-hash-blocking-v1`,
  `hash-implication-v1`, and direct exhaustive hash enumeration agree on
  representative K<=9 scopes. A representative Canon-vs-kernel/egglog
  crosscheck also passes, including `Undef` and `PosInf` cases. The direct
  raw-tree exhaustive check initially timed out, and a first transition audit
  exposed a real oracle bug: egglog lacked the `Add`/`Mul` commutative unions
  needed to model runtime commutative child canonicalization. After adding
  those rules, the K<11 proof alphabet passed as an inductive transition audit:
  15,764 raw trees dedupe to 8,409 unique
  `canonical_eml(left,right)` transitions, checked across eight parallel
  shards. Follow-up required before calling these semantic lower-bound
  certificates fully bundled: record the sidecar audit output, rule-set/version
  hash, leaf vocabulary, target AST, and collision enumeration in the proof
  bundle; and make the AND/OR certificate scaffold consume replay-produced
  proof summaries rather than trusting raw external manifest paths. The audit
  also narrows the cube conclusion: current equality/prefix covers lose on
  total proof work, but that does not rule out parallel-latency wins or
  assumption/lookahead cubing once the reduced blocking encoding is the
  baseline.
- **Online solver/encoding research refresh (2026-05-26)**: current sources
  support prioritizing encoding/proof composition over another blind solver
  swap. Best next candidates are incremental/assumption proof composition with
  CaDiCaL/rustsat, IPASIR-UP-style user propagation for canonical/fingerprint
  constraints, and OPB/PB experiments using proof-logging solvers such as
  RoundingSat or Exact now that VeriPB/CakePB checkers are packaged. PySAT is
  a good diagnostic layer for MUS/MCS/core extraction and cube selection, not a
  final certificate path. FRAT/GRAT/Cake-LPR remain valuable
  certificate-throughput layers; Mallob/Gimsatul-style parallel proof solvers,
  lookahead cube-and-conquer, and d-DNNF/model-counting are better treated as
  scale/cube diagnostics until they emit independently checkable complete
  covers. Sources consulted:
  proof-producing/distributed LRAT work on MallobSat
  ([JAR 2025](https://satres.kikit.kit.edu/papers/2025-jar-producing.pdf)),
  real-time checking for distributed incremental SAT
  ([TACAS 2026 preprint](https://satres.kikit.kit.edu/papers/2026-tacas-distrincproof.pdf)),
  IPASIR-UP user propagators
  ([SAT 2023](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.SAT.2023.8)),
  practical PB proof logging for RoundingSat/Sat4j plus VeriPB/CakePB
  ([CP 2025](https://drops.dagstuhl.de/storage/00lipics/lipics-vol340-cp2025/html/LIPIcs.CP.2025.21/LIPIcs.CP.2025.21.html)),
  SAT Competition 2025 checker/solver context
  ([output format](https://satcompetition.github.io/2025/output.html)), and
  standard CnC/lookahead tooling
  ([CnC repository](https://github.com/marijnheule/CnC)). Concrete next
  experiments, in priority order: emit one OPB version of an existing
  `target-hash-blocking-v1` shard and check it with VeriPB/CakePB; add a
  RustSAT/CaDiCaL assumption-mode driver for the five K<11 rows; use PySAT to
  mine cores/MCSs on the K=9 shape-10 split failures; prototype one
  IPASIR-UP-style canonicalization explanation clause; and use d4/Ganak only
  to rank cube covers before re-certifying them with the existing manifest
  classifier plus proof stack.
- **Remaining gap / blocker**: LRAT is independently checked and
  manifest-level finite cube coverage is classified. The Canon-vs-kernel
  transition side audit now passes, but `replay-json` intentionally reports
  `semantic_replayed=false` because proof replay does not run or record that
  sidecar evidence. The immediate bottleneck moved from "checker availability",
  "naive cube split choice", and "semantic transition drift" to packaging the
  semantic sidecar with the reduced blocking manifests and then testing
  incremental/assumption proof composition on top of that smaller formula
  family. Native CaDiCaL LRAT is not accepted by `lrat-check`, but
  `frat-rs`, GRAT, `cake_lpr`, and CryptoMiniSat native FRAT already validate
  the older full lower-bound package. VeriPB/CakePB is packaged and
  smoke-tested but not yet integrated into real EML proof shards.

#### 13.11.23 net project-level conclusions

1. **One class-change measured-LANDED**: per-operator narrowing for
   `sat-explore` representable-subset K-feasible targets. Current
   post-fix release scale is about 7,298× on K=15 Add, 12,533× on
   K=11 Sub, and 456× on K=11 Ln; the 49,938× Add number is
   historical pre-fix context.
2. **Other investigated explicit-frontier class-change candidates DROPPED with
   structural proofs**: operadic OGF, FTA intersection, STG rewriting,
   TA-with-constraints D-finite, SGP, D-finite |R_K| at low order for the
   replay input. The current target-directed ALG prototype queue is:
   AO*-style AND/OR search with proved admissible K lower bounds;
   bidirectional abstract pruning only for finite/bounded inverse fragments;
   proof-producing SAT certificates (reduced binary-DRAT/LRAT replay plus the
   K<11 Canon-vs-kernel side audit landed in §13.11.23.11, with sidecar
   bundling still pending); PB/OPB shards checked by VeriPB/CakePB;
   assumption-mode SAT proof composition; CDCL(T)/IPASIR-UP canonicalization
   propagation only after explanation/proof replay is clear; CATA-style
   SMT-annotated FTA / equality-constrained WTAc; and CP/LCG form-level
   encoding.
3. **|R_K| measured through K=19 in context-labeled variants**
   (anchor table in §13.11.22). K=21 measurement is not needed for the
   historical replay-input D-finite rectangle at `r ≤ 3, d ≤ 2`, but the
   current F4 count context must be regenerated before promoting that result;
   K=21 remains motivated by streaming-frontier engineering goals per
   `STATUS.md §2.1`.
4. **Citation hygiene**: 36% defect rate in agent-reported citations
   (V1 Haiku audit). Policy in `literature_index.md` requires
   WebFetch verification before propagation.
5. **Build infrastructure speedups**: large cold rebuild improvement; E2's
   isolated default `gpu-search --lib` audit is 4m47.41s, while the older
   BT5 foreground run measured 3m44s for its EML-only path.
6. **The K~100 ambition is bounded by**: (a) per-K combinatorial growth
   ~10×/K in the audited count contexts, (b) streaming-frontier engineering for
   K≥21 RAM headroom, (c) `register_only_kernels.md` Move 1 for
   per-kernel-thread cost (scaffolded + audits closed, implementation
   pending). No remaining measured class-change is known for full `|R_K|`
   census; target-directed exact minimality still has ALG prototype leads.

---

## 14. Current next steps and open questions

The old round-4/round-5 "SAT prototype plus `narrow_one_step`" plan is
superseded by the §13.11.23 measurements. Narrowing landed for the
representable-subset targets, MITM-by-narrowing was dropped, and the current
proof-producing SAT path is no longer a prototype-only idea.

1. **Bundle semantic side evidence for proof certificates.** Add manifest
   fields or a sidecar JSON recording the 8-shard K<11 Canon-vs-kernel
   transition audit, rule-set/version hash, proof alphabet, target AST, and
   hash-collision enumeration. Until this is recorded with the artifacts,
   `replay-json` correctly reports `semantic_replayed=false`.
2. **PB/OPB proof-producing shard.** Translate one
   `target-hash-blocking-v1` shard to OPB, solve with a proof-logging PB
   solver, and check with VeriPB/CakePB. Compare proof bytes and checker time
   against the reduced binary DRAT/LRAT baseline.
3. **Assumption-mode SAT proof composition.** Use RustSAT/CaDiCaL on the five
   K<11 reduced rows under assumptions, then verify whether the emitted proof
   can be replayed by the existing checker stack.
4. **AO*/AND-OR exact search.** Turn `crates/sat-explore/src/and_or.rs` from a
   certificate-shape scaffold into a real inverse-rule search only after the
   admissibility proof for any residual K lower bound is explicit.
5. **Current-context D-finite rerun.** Regenerate the current F4 count-context
   sequence before promoting or strengthening the historical replay-input
   negative result.
6. **K=21+ frontier engineering.** Continue through the streaming/frontier
   roadmap in `STATUS.md`; this extends measured anchors but is not an
   algorithmic class-change path.

---

## 15. What's tracked separately

- *Kernel-side per-candidate cost* — `register_only_kernels.md`
  (Moves 1-4). Prerequisite for everything here.
- *Storage scaling for `|R_k|` registry* — `streaming_frontier.md`,
  `smaller_fingerprints.md`, `radix_partitioning.md`,
  `witness_arena_streaming.md`.
- *Function-expressibility classification* —
  `function_expressibility_hypergraph.md` (closely related to §1.1
  but addresses "is f expressible at all in basis B?" not
  "what's the minimal K?").
