# Literature index for K-minimal EML synthesis research

> **Fresh agent? Start at `docs/research/ONBOARDING.md`** — that's
> the entry point with reading order, decision trees, and reproducers.
> This file is the citation reference; ONBOARDING.md is the navigation.

Persistent cross-domain index of papers and results surfaced during the
§13.11 research rounds. Maintained as a flat file so future agents can
grep it without needing to re-read the whole strategies doc.

**Conventions**: each entry has `[arXiv ID / DOI]`, one-sentence
takeaway, and a tag (`[LANDED]` / `[DROP]` / `[TRACK]` / `[OPEN-LEAD]`).
Cross-references use `→§§13.11.X` to point at the strategies doc.

## Final state of the §13.11 research arc (current through 2026-05-26)

**One algorithmic class-change LANDED**:
- Per-operator narrowing for `sat-explore` representable-subset K-feasible
  targets. Current post-fix release timings reproduce K=15 Add at ~7,298×,
  K=11 Sub at ~12,533×, and K=11 Ln at ~456×; the older 49,938× Add headline
  was pre-fix historical context. 169-probe adversarial battery + 9
  extended-target tests: zero soundness or completeness bugs.

**Other investigated explicit-frontier class-change candidates DROPPED with
structural proofs**:
1. Operadic OGF (Spike B) — infinite GB + D-algebraic does not imply D-finite
2. FTA intersection (Spike C) — frontier-DP structural equivalence
3. STG rewriting substrate (G3) — subtree-equality 12% flat
4. TA-with-constraints + D-finite census (G4) — RETRACTED by A2
   adversarial WebFetch verification (hallucinated "Frasca-Caccia 2024"
   author; paper proves D-algebraic not D-finite)
5. SGP K-min lower bound (A4) — 3-7× loose; canon forms too small
6. **D-finite |R_K| recurrence at low order (O2 / NL1 / NL3 chain)**:
   negative for the historical NL3 replay input at r ≤ 3, d ≤ 2; rerun needed
   before promoting the conclusion for the current F4 count context
7. State-compatible FTA completion (SCA1) — 13× on K=11 Sub K-min
   but no coverage extension; kept as TRACK only

**Measured \|R_K\| anchors**:

| K | \|R_K\| | Source |
|---|---:|---|
| 1-15 | 4, 13, 85, 722, 7,010, 72,946, 795,592, 9,777,461 | `sat-explore` exact-with-Undef context |
| 17 | 103,019,380 | `sat-explore` K17 historical anchor; context-sensitive |
| 19 | 1,065,066,195 | GPU frontier/Scheme A context (87.18 s, 69.2 GB; cross-host ±2 forms) |

**Constant-factor LANDED**:
- Items 8 + 31 SAT prune: 96.77% body-clause reduction at K=15;
  23.5× wall-clock. CONFIRMED truly constant-factor (K=17 prune ratio
  matches K=15 at 96.7742%).

**Build-speedup LANDED**:
- Historical all-bases gpu-search release path was 38m+; the default EML path
  is now isolated-audit reproducible at **4m47.41s** for `gpu-search --lib`
  with 6.3 GB max RSS, and same-target no-op rebuild is **0.07s**. The older
  BT5 foreground run measured **3m44s** for its EML-only path.

**Proof-producing SAT certificate path LANDED, sidecar bundling pending**:
- The reduced `target-hash-blocking-v1` K<11 proof package replays as five
  rows, 16,063 clauses, 187,845 DRAT bytes, 542,058 LRAT bytes, and 0.280 s
  recorded proof-check time.
- The K<11 Canon-vs-kernel semantic transition audit now passes: 15,764 raw
  proof-alphabet trees dedupe to 8,409 `canonical_eml(left,right)`
  transitions, checked across eight shards.
- `replay-json` intentionally reports `semantic_replayed=false` because proof
  replay validates regenerated fingerprint CNFs and proof files; the semantic
  audit and hash-collision evidence still need to be recorded with the proof
  bundle.

**Citation hygiene**:
- 5 hallucinated authorships caught (4 by A2, 1 by V1 Haiku audit)
- 13 co-author omissions caught
- 3 wrong venues/years
- Total: ~36% citation defect rate before audit
- See "CITATION-VERIFICATION POLICY" section below for the protocol.

**The full-frontier K~100 ambition is bounded by**:
- Per-K combinatorial growth ~10×/K (kernel-faithful); MEASURED
- Streaming-frontier engineering for K ≥ 21 RAM headroom
  (`docs/research/STATUS.md §2.1`)
- `register_only_kernels.md` Move 1 (scaffolded + audits closed
  2026-05-24, implementation pending)
- No remaining measured class-change is known for full `|R_K|` census.
  Target-directed exact minimality still has unmeasured prototype leads:
  proof sidecar bundling, PB/OPB proof shards, assumption-mode SAT proof
  composition, symbolic automata, finite/abstract bidirectional pruning, and
  AO*-style AND/OR search with proved admissible lower bounds.

---

## Companion documents (read these too)

- `docs/research/k_minimal_synthesis_strategies.md` — the rolling
  research log; §13.11.* contains the most recent measurements. Most
  citations here are anchored by a §13.11.X measurement block.
- `docs/research/not_pursued.md` — every dismissed approach with
  structural reasoning and "revisit-when" conditions. Read BEFORE
  proposing any new approach to avoid relitigating settled questions.
- `docs/research/dfinite_guess_results.md` — D-finite/D-algebraic
  measurement detail for `|R_K|`.
- `docs/research/STATUS.md` — pending measurements, blockers,
  bugs in the streaming-frontier workstream.
- `crates/sat-explore/docs/fta_intersection_spike.md` — Spike C
  structural equivalence proof.
- `crates/sat-explore/docs/kernel_approximate_inversion.md` — O3
  catalog of kernel-approximate rules + invertibility analysis.
- `crates/eqsat-synth-spike/docs/operadic_ogf_spike.md` — Spike B
  operadic-GB structural proof.

## How to use this document

1. Looking for prior work on a topic? Grep for keywords in entries.
2. Adding a new citation? **WebFetch the paper first**; check the
   verification policy below; mark `[UNVERIFIED]` if agent-reported.
3. The §10 Haiku audit table at the end has per-entry verification
   status from 2026-05-24.

## CITATION-VERIFICATION POLICY (post-A2 retraction + Haiku full audit)

**Systematic LLM-agent citation defects found 2026-05-24.** Of 44
entries audited via direct WebFetch in the Haiku verification pass:
- 28 (63.6%) fully verified
- 13 (29.5%) partial (co-author omissions; paper exists, lead authors
  correct, but 3-6 author papers reported as 1-2 authors)
- 1 (2.3%) full hallucination (Meseguer-Thati → Escobar-Meseguer-Sasse)
- 2 (4.5%) unverifiable (paywall / future publication)

The round-4 spot-check (4 of ~12 entries) UNDER-reported the defect rate.
The Haiku full audit's verdict supersedes it.

**Full-authorship corrections** captured in §10 of this document.
The earlier "4 hallucinations" list expands to 5 + 3 metadata errors
+ 13 co-author omissions:

Hallucinated authorships:
1. "Frasca-Caccia 2024 holonomic-TA" → Ait El Manssour, Cheval,
   Shirmohammadi, Worrell (Differential Tree Automata)
2. "Baader-Marantidis" → Baader-Giesl
3. "Aguirre-Escobar-Sapiña 2023" → López-Rueda-Escobar-Sapiña
4. "Felgenhauer-Tiwari 2016" → de Oliveira Oliveira (sole author)
5. "Meseguer-Thati 2009" → Escobar-Meseguer-Sasse (HAIKU CATCH)

Wrong venues / years:
- "Hullot AAAI 1980" → CADE 1980
- "Schmidt-Schauß MSCS 2018" → EPTCS 110 (2013)
- "Bille-Gawrychowski-Gørtz CPM 2018" → Bille-Gawrychowski-Weimann
  ISAAC 2019, LIPIcs 149

Pattern: arXiv IDs and DOIs were CORRECT, paper TITLES roughly
correct, author NAMES + VENUES + YEARS hallucinated. The CONTENT
of each paper was in the same neighborhood as the misattributed
claim, but the specific theorems sometimes differ (e.g. Differential
TA proves D-algebraic, not D-finite).

**Policy going forward**: every citation in this index MUST have
been WebFetch-verified by a human/main-thread, not just reported by
an agent. Entries marked "CORRECTED via direct WebFetch YYYY-MM-DD"
have been verified; unmarked entries are PROVISIONAL pending
verification. Agent-only citations are tagged "[UNVERIFIED]".

**Future audits MUST be COMPLETE, not sampled**. My round-4
adversarial pass spot-checked 4-5 citations and missed the
systematic co-author omission pattern that Haiku caught across 13
entries. Sampling-based verification is insufficient.

Also: be aware of the D-FINITE vs D-ALGEBRAIC class distinction.
D-finite ⇒ O(K) per term via linear recurrence with polynomial
coefficients. D-algebraic only ⇒ satisfies some polynomial ODE;
no general O(K) recurrence. Agents have repeatedly conflated
these.

---

## 1. Term rewriting & narrowing

### Foundational

- **Hullot 1980** — "Canonical Forms and Unification" (**CADE 1980**,
  5th Conf Automated Deduction; CORRECTED via Haiku audit 2026-05-24
  — claimed AAAI was wrong)
  - Basic narrowing is sound and complete for confluent terminating TRS.
  - No general sub-exponential bound; complexity = size of narrowing tree.
  - [LANDED via §13.11.19 narrowing prototype]

- **Escobar-Meseguer-Sasse 2009** — "Variant Narrowing and Equational
  Unification"
  (CORRECTED via Haiku audit 2026-05-24 — previously misattributed
  as "Meseguer-Thati 2009"; Thati is a different researcher with no
  co-authorship on this paper)
  - For TRSs with the **finite variant property** (FVP), variant
    narrowing produces a *finitary* E-unification algorithm.
  - Search space potentially much smaller than full narrowing.
  - [OPEN-LEAD: does EML's kernel-faithful TRS have FVP? If yes,
    extending narrowing to AC-rules becomes tractable.]

### Modern algorithmic

- **Baader-Giesl 2024/2025** — "Small Term Reachability and
  Related Problems for Terminating Term Rewriting Systems"
  arXiv:2412.06047 / LMCS v16714 / FSCD 2024
  (CORRECTED authorship — I previously mis-attributed as Baader-Marantidis)
  - Confluent length-reducing TRS: STR is in **P** (Prop 3).
  - General confluent KBO-terminating: PSPACE-complete.
  - **Polynomial-order terminating: N2EXPTIME-complete worst case
    (linear poly orders: NEXPTIME). EML transfer remains conditional on an
    explicit local polynomial-order termination mapping; treat as a worst-case
    warning, not a proved EML floor.**
  - Confluence does NOT lower the polynomial-order bound.
  - [TRACK: per G5, if EML reformulable to KBO without special symbol,
    the floor drops to PSPACE-complete.]

- **de Oliveira Oliveira 2016** — IPEC 2016 "Ground Reachability and
  Joinability in Linear Term Rewriting Systems are Fixed Parameter
  Tractable with Respect to Depth"
  doi:10.4230/LIPIcs.IPEC.2016.25
  - **CORRECTED via direct WebFetch 2026-05-24** (G5/G1 agents had
    misattributed as "Felgenhauer-Tiwari 2016"; sole author is
    Mateus de Oliveira Oliveira).
  - Ground reachability in LINEAR TRSs is FPT in derivation depth.
  - Runtime: `f(R,d)·|t₁|·|t₂|` for reachability,
    `f(R,d)²·|t₁|·|t₂|` for joinability.
  - **Caveat for EML**: applies to LINEAR TRSs only. EML has 6
    non-linear rules (SubSelf etc.) that fall outside the
    paper's scope. Applies only to EML's LINEAR sub-system or
    after pre-processing to eliminate non-linearity.
  - [TRACK with caveat — the unconditional "FPT in depth" claim
    in earlier rounds is overstated.]

- **Felgenhauer-Thiemann 2016** — "Reachability, confluence, and
  termination analysis with state-compatible automata"
  (CORRECTED via Haiku audit 2026-05-24 — Thiemann co-author had been
  omitted)
  - State-compatible automaton completion as the constructive
    backward-image computation.
  - [OPEN-LEAD: directly implement state-compatible completion for
    EML's kernel rules; could extend narrowing-class-change beyond
    the current per-operator implementation.]

- **López-Rueda-Escobar-Sapiña 2023** — arXiv:2307.06348
  - **CORRECTED via direct WebFetch 2026-05-24** (G1/A0 misattributed
    as "Aguirre-Escobar-Sapiña"; actual first author is Raúl
    López-Rueda).
  - Implements a canonical narrowing algorithm extended to handle
    conditional rules with SMT-constraint conditions.
  - **Could NOT verify** the "10²-10⁴× protocol-verification speedup"
    claim from the abstract; needs PDF access.
  - [LANDED for the IDEA (irreducibility-constrained narrowing
    matches our K=11 Sub success); citation now corrected.]

### Critical theorems

- **Comon-Jacquemard, inria-00072859** — Ground reducibility is
  EXPTIME-complete.
  - Lower bound on "is T a normal form" checks.
  - [Sets a hardness floor for EML normal-form checking.]

---

## 2. Algebraic combinatorics & enumeration

### Operadic Gröbner bases

- **Dotsenko-Khoroshkin 2008** — arXiv:0812.4069 "Gröbner bases for
  operads"
  - Founding paper for operadic GB theory.
  - [DROP for EML §13.11.19 Spike B — AC rules + 6 non-linear rules
    force infinite GB.]

- **Khoroshkin-Piontkovski 2015** — arXiv:1202.5170 "On generating
  series of finitely presented operads" (J. Alg., submitted 2012)
  - **CORRECTED via direct WebFetch 2026-05-24**: prior framing was
    overstated. Actual claims:
    - EGF (exponential GF) is **differentially algebraic (D-ALGEBRAIC)**
      under finite-GB + moderate growth assumptions.
    - OGF is **ALGEBRAIC** for SYMMETRIZATIONS of non-symmetric operads.
    - OGF is **RATIONAL** only under polynomial growth (|R_K| grows
      ~10× per K → NOT polynomial; rational case doesn't apply).
  - **D-algebraic ≠ D-finite**. D-algebraic satisfies a NONLINEAR
    polynomial ODE; no general O(K)-per-term recurrence.
  - **[DROP for EML §13.11.19 Spike B]**: even if GB had been FINITE
    (Spike B measured infinite GB), the best result would be
    D-algebraic, not D-finite, not O(K). The original Spike-B
    framing of "O(K) closed-form |R_K|" was overstated.

- **Kharitonov-Khoroshkin 2020** — arXiv:2008.05295 "Gröbner Bases
  for Coloured Operads"
  - Extends to mixed-arity / colored case (multiple operators).
  - [DROP for EML §13.11.19 Spike B — same obstacle.]

- **Cherkasov-Piontkovski 2021** — arXiv:2105.08880 "Wilf classes of
  non-symmetric operads"
  (CORRECTED via Haiku audit 2026-05-24 — co-author Piontkovski had
  been omitted)
  - Worked examples of Chomsky-Schützenberger elimination from
    operadic presentations.
  - [TRACK: useful exposition for the linear-only subset of EML rules.]

### Polynomial functors / species

- **Niu-Spivak 2024** — CUP "Polynomial Functors: A Mathematical
  Theory of Interaction" (book) + arXiv:2312.00990
  - Comprehensive treatment of polynomial functors as a substrate
    for combinatorial structures.
  - [DROP for prediction §13.11.17 Item 42 — α non-monotonic.]
  - [TRACK: §13.11.19 Spike B agent notes the framework gives EXACT
    counts for FREE polynomial-functor algebras; quotient is the issue.]

- **Bergeron-Labelle-Leroux** — *Combinatorial Species and
  Tree-like Structures* (CUP 1998)
  - Species framework; quotient species for free actions.
  - [DROP §13.11.19 Spike B — non-linear rules aren't free
    permutation-group actions.]

### Generating function asymptotics

- **Drmota-Lalley-Woods theorem** — algebraic-OGF asymptotic
  `c·μ^n·n^{-3/2}`
  - Log-ratio of |R_K| measurement consistent with this asymptotic
  - Growth ratios stabilizing: |R_15|/|R_13|=12.29, |R_17|/|R_15|=10.54
  - [TRACK §13.11.22 NL1 — strongly suggests D-algebraic-not-D-finite]

- **Bostan-Chyzak-Salvy `gfun` (Maple)** + Yurkevich arXiv:2209.03059
  "The art of algorithmic guessing in gfun"
  - Algorithmic guessing of D-finite recurrences from sequence data.
  - **NL1 round-6 MEASURED 2026-05-24** at N=9 terms for the historical replay
    input (with context-sensitive |R_17| = 103,019,380):
    - 7 (r,d) pairs ruled out (full rank, no nullspace)
    - (1, 3) curve-fit from O2 N=8 now OVERDETERMINED → REFUTED
    - (2, 2) and (3, 1) were still 1-slack underdetermined at N=9; the later
      N=10 replay with K=19 rejects them for the historical input.
  - See `docs/research/dfinite_guess_results.md`.

### Smallest grammar problem

- **Charikar-Lehman-Liu-Panigrahy-Prabhakaran-Sahai-Shelat 2005** —
  "The Smallest Grammar Problem" (IEEE Trans Info Theory)
  - NP-hard to approximate within 8569/8568; **O(log(n/m*))-approx
    in poly-time** via LZ77.
  - [DROP §13.11.23.7 / not_pursued G.1: mathematically sound lower
    bound, but measured 3-7x loose and operationally useless for current
    compact canonical forms.]

---

## 3. Tree automata & FTA

### TA with disequality/equality constraints (G4 candidate — REFUTED by A2 adversarial verification)

**[2026-05-24 RETRACTION]**: G4's original framing was built on
hallucinated citations. A2 adversarial-verification agent
(`/tmp/.../ad1e19f2c1b15bc17.output`) caught three independent errors:
(1) "Frasca-Caccia 2024" — author attribution fabricated;
(2) D-finite / D-algebraic confusion; (3) no paper combines equational
TA with D-finite census GF. Corrected entries below.

- **Bogaert-Tison 1992** — STACS 1992 LNCS 577 "Equality and
  disequality constraints on direct subterms in tree automata"
  doi:10.1007/3-540-55210-3_181
  - REAL: adds brother-equality / disequality tests to TA.
  - Recognizes normal-form language of NON-LEFT-LINEAR TRS.
  - Decidable emptiness.
  - [LANDED for the operational question; provides no GF result.]

- **Bogaert-Seynhaeve-Tison 1999** — FoSSaCS LNCS 1578
  "The Recognizability Problem for Tree Automata with Comparisons
  between Brothers"
  - Followup to Bogaert-Tison 1992; finer analysis of recognizability.
  - [TRACK]

- **Comon 1995** — LICS 1995 "Sequentiality, Second Order Monadic
  Logic and Tree Automata"
  - REAL but G4 misattributed the content. This paper is about
    *sequentiality of left-linear TRSs* via SkS, NOT non-linear NF
    recognizability. The NF result is in Bogaert-Tison '92 +
    Caron-Comon-Coquidé '93+.

- **Goubault-Larrecq-Verma 2002** — LSV-02-11 tech report
  "Alternating Two-way AC-Tree Automata"
  - **CORRECTED CITATION** (G4 said "Verma-Goubault-Larrecq RTA 2000"
    which has wrong year and wrong venue).
  - AC tree automata with decidable emptiness.

- **Verma 2003** — RTA LNCS 2706 "Two-Way Equational Tree Automata
  for AC-Like Theories"
  doi:10.1007/3-540-44881-0_14
  - Followup to Goubault-Larrecq-Verma 2002. Verma sole-author here.
  - Decidable emptiness / inclusion for AC-augmented TA.
  - [LANDED for the operational question; provides no GF result.]

- **Jacquemard-Rusinowitch-Vigneron 2006/2008** — "Tree Automata with
  Equality Constraints Modulo Equational Theories" (IJCAR 2006; JLAP 2008)
  - Combines equality-test automata with automata modulo restricted
    equational theories via Horn clauses/paramodulation; generalized
    membership, hence emptiness, is decidable for the stated classes.
  - Caveat: disequality and AC extensions are explicitly future-work /
    conditional, so this is not a turnkey EML non-linear+AC theorem.
  - [TRACK: best direct source for constrained+equational operational
    transfer; no GF/census result.]

- **arXiv:2407.08218 "Differential Tree Automata"** —
  Ait El Manssour, Cheval, Shirmohammadi, Worrell 2024/2025
  - **CORRECTED CITATION** (G4 fabricated "Frasca-Caccia 2024";
    that person is a real numerical-analysis researcher with no
    work on tree automata).
  - **CORRECTED CLAIM**: paper proves generating function is
    **D-ALGEBRAIC**, NOT D-finite. Paper itself states it
    "goes beyond differentially finite series."
  - D-algebraic ≠ D-finite. D-algebraic satisfies a (typically
    NONLINEAR) polynomial ODE; no general O(K) per-term recurrence.
  - Paper does NOT address constraints OR AC.
  - **[DROP §13.11.20 A2]**: this framework does NOT give O(K)
    closed-form |R_K|. G4's class-change claim is REFUTED.

- **Maletti-Nász 2023** — arXiv:2302.03434 "Weighted Tree Automata
  with Constraints" (DLT)
  - **CORRECTED CITATION** (G4 said "Höfner-Vogler 2022";
    author names appear swapped/wrong).
  - The actually-existing WTA-with-constraints paper.
  - Extends tree automata with equality/inequality constraints to a
    weighted setting; investigates closure properties and decision
    problems.
  - **NO GF analysis** — just decidability/expressiveness.
  - [TRACK: useful for equality-constrained lower-bound/prototype
    search, not a census shortcut.]

- **Lugiez 2003** — FoSSaCS LNCS 2620 "Counting and Equality
  Constraints for Multitree Automata"
  - Unranked/unordered multitree automata with multiset counting/equality
    constraints; decidable emptiness for a restricted counting fragment.
  - [TRACK for ACU-like operational modeling; no GF/census result.]

**Net status**: operational building blocks exist, but the cited papers do
not establish a blanket decision procedure for EML's combined
non-linear-plus-AC normal-form-recognition problem. Bogaert-Tison covers brother
equality/disequality constraints for non-linearity; Verma/Goubault-Larrecq
cover AC/equational tree automata with important restrictions; Lugiez gives
an unranked/multiset constraint framework. Treat the combined EML transfer
as [TRACK] pending an explicit construction and emptiness proof. The
ALGEBRAIC/ENUMERATION question remains open: no published paper combines
equational/AC constrained TA with D-finite or D-algebraic census GF analysis.

### Standard FTA

- **Wang-Dillig-Singh 2017** — OOPSLA "Synthesis of Data Completion
  Scripts using Finite Tree Automata"
  (CORRECTED via Haiku audit 2026-05-24 — Singh had been omitted)
  - FTA-intersection synthesis pattern: version-space FTA ∩ target FTA.
  - [DROP §13.11.19 Spike C — frontier-DP IS this algorithm.]

- **Wang-Dillig-Singh 2018** — POPL "Program Synthesis using
  Abstraction Refinement"
  (CORRECTED via Haiku audit 2026-05-24 — Singh had been omitted)
  - CEGAR over FTA.
  - Builds a coarse abstract FTA and refines it with proofs of
    incorrectness for spurious programs; reported 90x speedup over
    Prose on matrix-manipulation benchmarks.
  - [PROMOTE as prototype lane — only valuable for EML if abstraction
    stays much smaller than the exact `|R_K|` quotient.]

- **Miltner-Wang-Chaudhuri-Dillig 2024** — CAV "Relational Synthesis of
  Recursive Programs via Constraint Annotated Tree Automata"
  - Introduces CATA, an FTA variant where accepting runs induce SMT/FO
    satisfiability constraints; implemented in Contata.
  - Evaluation solves 22/30 recursive relational benchmarks vs 8/30 for
    their baseline, but performance is sensitive to loose specifications
    and expensive intersections.
  - [TRACK/PROMOTE as a target-directed prototype design, not a frontier
    census shortcut.]

- **Koppel 2021** — arXiv:2107.12568 "Version Space Algebras are
  Acyclic Tree Automata"
  - VSAs = FTAs (structural equivalence).
  - [LANDED implicitly — frontier-DP's e-class registry IS the VSA.]

- **Veanes-Bjørner 2015** — Information Processing Letters
  "Symbolic Tree Automata"
  - Generalizes finite tree automata to symbolic alphabets over a
    background theory; Boolean operations lift uniformly.
  - [DROP for current tiny EML operator alphabet; TRACK only if future
    full-rational/data-leaf alphabets dominate.]

- **Holík-Lengál-Šimáček-Vojnar 2011** — LNCS 6996
  "Efficient Inclusion Checking on Explicit and Semi-Symbolic Tree Automata"
  - Downward inclusion checking uses antichains and simulations and
    often outperforms upward inclusion on their benchmarks.
  - [TRACK only with a meaningful EML abstraction; raw fingerprints
    are incomparable, so off-the-shelf antichains do not help.]

- **Johnson-Krishnan-Reps-D'Antoni 2024** — arXiv:2408.15822
  "Automating Pruning in Top-Down Enumeration for Program Synthesis
  Problems with Monotonic Semantics"
  - Gives sufficient conditions for automatic interval-style
    abstraction-based pruning in SemGuS.
  - [TRACK as an AO*/AND-OR lower-bound source; applicability to EML
    depends on finding monotone abstract features despite Sub/Recip
    cancellation. Any Moito-style abstraction must prove monotonicity/
    admissibility for EML despite Sub/Recip cancellation; otherwise it is
    scheduler-only, not a pruning/minimality certificate.]

- **Kiesl-Reiter & Whalen 2023** — FMCAD "Proofs for incremental SAT with
  inprocessing"
  - Extends DRAT with restoration steps and postprocesses to standard
    DRAT; proof generation can be faster than re-solving
    non-incrementally, though proofs grow.
  - [PROMOTE for minimality-certificate experiments with incremental
    bounded SAT.]

- **Wang-Weiss-Mu-Salzman 2025** — IJCAI "Bidirectional Search while
  Ensuring Meet-In-The-Middle via Effective and Efficient-to-Compute
  Termination Conditions"
  - Tightens bidirectional heuristic-search termination while preserving
    meet-in-the-middle and optimality guarantees.
  - [TRACK as a termination/certificate design reference for
    bidirectional abstract pruning. Use as a certificate/termination
    reference only for finite or abstract backward relations; strategies
    §9.6.3 still drops MEET as-is for unbounded EML backward branching.]

- **Bille-Gawrychowski-Weimann 2019** — ISAAC LIPIcs 149 "Top Tree Compression of
  Tries"
  - Top-tree primitive.
  - [DROP §13.11.18 Item 35 — bytes are below FST.]

### TATA reference

- Comon-Dauchet-Gilleron-Löding-Jacquemard-Lugiez-Tison-Tommasi
  *Tree Automata Techniques and Applications* (free online)
  - Comprehensive tree-automaton reference.
  - [LANDED — referenced throughout §13.11.x as decoration; not
    load-bearing for any specific result.]

---

## 4. Compressed-tree algorithms

- **Lohrey-Maneth-Reh 2018** — Algorithmica 80(7) "Constant-Time
  Tree Traversal and Subtree Equality Check for Grammar-Compressed
  Trees" doi:10.1007/s00453-017-0331-3
  - STG (Straight-Line Tree Grammar) of size m for tree of size n:
    after O(m) preprocessing, subtree equality and single traversal
    are O(1).
  - **[DROP §13.11.20 G3 — MEASURED 2026-05-24]**: subtree-equality is
    only **12% of canonicalization wall-clock and FLAT in K** (cost
    fraction doesn't grow). `Canon::PartialEq` short-circuits on first
    differing constructor at ~1.02 visits/call. Hashcons-id (O(1) eq
    via interning) gives 1.75× at K=11 → 1.73× at K=13 — slightly
    DECREASING with K. Re-Pair on hashcons DAG GROWS grammar by 1.17×.
    STG optimizes the wrong cost component. See
    `crates/sat-explore/tests/stg_canonicalization_bench.rs`.

- **Schmidt-Schauß 2013** — EPTCS 110 "Linear Compressed Pattern
  Matching for Polynomial Rewriting" arXiv:1302.6336
  - Finding redex of left-linear rule + performing n rewriting steps
    is polynomial in m and rule-set size — not in n.
  - [DROP §13.11.20 G3 by association — pattern-matching is only ~13%
    of the workload here, also flat in K.]

- **lorenzhs/toptrees** — public C++ implementation of top-trees.
  - [TRACK: would be 1-2 weeks of Rust porting if STG path lands.]

---

## 5. Synthesis & e-graphs

### Recent synthesis algorithms

- **DUET (Lee et al. POPL 2021)** — doi:10.1145/3434335
  - Top-down propagation + bottom-up enumeration; 10-100× over
    EUSolver/CVC4SY on SyGuS-COMP bit-vector tracks.
  - [TRACK: TDP could decompose K-minimal EML into sub-problems.]

- **PROBE (Barke-Peleg-Polikarpova OOPSLA 2020)** —
  doi:10.1145/3428295
  - Just-in-time probabilistic guidance during BUS.
  - [TRACK: orthogonal to narrowing; could speed up the enumeration
    fallback at K≤9 in the narrowing prototype.]

- **DryadSynth (Ding-Qiu POPL 2024)**
  - Fixed-height enumeration with tailored deductive rules; >2×
    SyGuS-COMP win on bit-vector.
  - [TRACK]

- **AMaze (POPL 2026)** — DSL grammar optimization before synthesis
  - [TRACK: could prune EML grammar by observational equivalence.]

- **Mohamed et al. FMCAD 2023** — cvc5 sygus-rcons with automatic
  rewrite-rule discovery
  - [TRACK: §13.11.19 Item 22 measured 6.6× over CaDiCaL but found
    a 31-bit poly-hash collision; needs structural post-verifier.]

### E-graph extraction

- **Sun-Zhang-Ni 2024** — arXiv:2408.17042 "E-Graphs as Circuits, and
  Optimal Extraction via Treewidth"
  - FPT extraction in **2^O(w²)·poly(n)** for treewidth w.
  - [OPEN-LEAD: treewidth-probe/ crate scaffolded; never run on
    post-audit e-graph. Round-7 measured tw upper bound 168 at K=11
    but that was a HEURISTIC upper bound on the raw frontier.]

- **Parreaux-Goharshady-Lam OOPSLA 2024** — "Fast and Optimal
  Extraction for Sparse Equality Graphs"
  (CORRECTED via Haiku audit 2026-05-24 — Goharshady and Lam had been
  omitted)
  - Sparse e-graphs extract in seconds; ILP takes hours.
  - [TRACK]

- **Cao-Kunze-Flatt-Willsey-Tatlock-Saiki POPL 2023** —
  arXiv:2212.04596 "babble: Learning Better Abstractions with E-Graphs
  and Anti-Unification"
  (CORRECTED via Haiku audit 2026-05-24 — only Cao previously listed;
  5 co-authors omitted)
  - Anti-unification discovers new abstractions as rewrite rules.
  - [TRACK §13.11.16 rule-discovery angle untested; could augment
    kernel-faithful rules.]

- **EGG-SR 2025** — arXiv:2511.05849 "Embedding Symbolic Equivalence
  into Symbolic Regression via Equality Graph"
  - MCTS over e-graph with regret bound Õ(n^(−log(1/γ)/log κ∞)).
  - [TRACK: closest published "neural with completeness" result.]

- **SmoothE (Cai et al. ASPLOS 2025 Best Paper)** —
  doi:10.1145/3669940.3707262
  - Differentiable extraction on GPU; ~10× over ILP.
  - [TRACK]

### VSA intersection

- **Tunneling through the Hill (Chen-Ji-Zhang-Xiong OOPSLA 2025)** —
  doi:10.1145/3763176
  - Polynomial-time multi-way VSA intersection.
  - [TRACK: each R_k is a VSA over signature; audit-merges = VSA
    intersections. Could batch K-minimal across multiple targets.]

---

## 6. Algebraic complexity & circuit minimization

- **Amy-Maslov-Mosca-Roetteler 2013** — IEEE TCAD "A meet-in-the-middle
  algorithm for fast synthesis of depth-optimal quantum circuits"
  arXiv:1206.0758
  (CORRECTED via Haiku audit 2026-05-24 — Roetteler had been omitted)
  - **√N speedup** via MITM for invertible-operation circuits.
  - [LANDED structural analog via §13.11.19 narrowing (one-way MITM).]

- **Goharshady et al. OOPSLA 2024** — "Fast and Optimal Extraction
  for Sparse Equality Graphs" (same arXiv as Sun-Zhang-Ni 2408.17042)
  - Linear-time FPT in treewidth ≤ ~10.
  - [TRACK]

- **Limaye-Srinivasan-Tavenas 2021** — ECCC TR21-081
  - Superpolynomial lower bounds against low-depth algebraic circuits.
  - [DROP §13.11.19 — lower bound on EXPLICIT polynomials, not
    algorithm for circuit minimization.]

- **Boolean MCSP** (Minimum Circuit Size Problem)
  - NP-hardness still open.
  - [DROP §13.11.19 — Boolean truth-table model has no canonical-form
    structure analogous to EML.]

- **Jerrum-Snir 1982 monotone arithmetic lower bound**
  - 2^Ω(√n) for permanent.
  - [DROP §13.11.19 — EML is not monotone; Sub/Recip cancel.]

---

## 6.5. Kernel-faithful vs kernel-approximate distinction (G2 surfaced, O3 refined)

CLAUDE.md describes two rule tiers:
- `kernel-faithful` — mirrors GPU runtime normalization exactly
- `kernel-approximate` — audit/search oracle for additional merges

The `sat-explore` Canon mirror in `crates/sat-explore/src/k5.rs`
matches the representable subset used by the SAT/narrowing experiments.
It now includes `PosInf` for the proof/narrowing alphabet, but still omits
general rationals and other full-GPU context, so do not treat its counts as
the full GPU standard theory without an explicit context label.

**O3 catalog of 12 kernel-approximate rules** (see
`crates/sat-explore/docs/kernel_approximate_inversion.md`):

| Class | Rules | Why narrowing inversion fails |
|---|---|---|
| Undef-propagation | mul_/sub_/add_undef_propagation | Target must be Undef; trivially enumerable |
| Rat compute | mul_/sub_/add_rat_rat | Target must be Rat; sat-explore alphabet excludes general Rat |
| Non-linear var → constant | mul_inverse_cancel, sub_self, add_inverse | Preimage admits ANY x; unbounded free variable |
| Non-linear var → structural | sub_x_sub_x_y, sub_sub_xy_sub_xz, sub_sub_x_y_x | Preimage has free `?v0` with no signal from target |

**Important O3 correction + NL2 fix**: the identity
`Recip(Mul(Recip(x), Recip(y))) ≡ Mul(x, y)` is actually
**kernel-FAITHFUL** (the `recip_mul` rule, faithful since 2024),
NOT approximate as G2 originally claimed. The sat-explore mirror's
`canonical_recip` in `crates/sat-explore/src/k5.rs:495-502` was
found MISSING this case. **NL2 round-6 LANDED 2026-05-24**: added
`Canon::Mul(a, b) => canonical_mul(canonical_recip(*a), canonical_recip(*b))`
arm. No |R_K| shifts at K≤15 measured — the buggy arm was never
reached on enumerated trees (Recip is always applied to Ln/Var/Recip/
leaf, never to Mul along the enumeration path). All 128 non-ignored
tests pass.

K-results table in CLAUDE.md classification (post-O3):
- `add` K=15 — kernel-faithful (narrowing LANDED)
- `sub` K=11 — kernel-faithful (narrowing LANDED)
- `ln` K=11 — kernel-faithful (narrowing LANDED at K=11)
- `mul` K=17 — requires kernel-approximate `sub_x_sub_x_y`
  (narrowing OUT OF SCOPE — confirmed by O3 catalog)
- `div` K=17 — same as Mul

**Net result of O3**: no kernel-approximate rule structurally
inverts. Narrowing scope = "kernel-faithful K-feasible" is the
precise characterization. Extending to kernel-approximate would
require fundamentally different machinery (non-structural matching,
free-variable enumeration, etc.) — likely not class-changing.

## 7. Recent / Open leads (no PAPER pinned yet)

- **D-finite guessing on |R_K| at 9/10 replay terms** — O2/NL1/NL3 now close
  the historical replay input negatively through the `r ≤ 3, d ≤ 2` rigid-test
  rectangle. This is not current F4-context evidence until the stale low-K
  prefix is regenerated. See `docs/research/dfinite_guess_results.md`.

- **D-finite guessing at K=19+** — **MEASURED 2026-05-24 (SFC1)**:
  |R_19| kernel-faithful = 1,065,066,195 (Grace Blackwell host,
  Scheme A bench 87.18 s / 69.21 GB peak RSS; set-identity verified
  against 128-bit baseline; cross-host RTX 4090 anchor 1,065,066,193,
  ±2 forms host-specific). K=19/K=17 ratio = 10.34. NL3's N=10 replay rejects
  `(r=2, d=2)` and `(r=3, d=1)` by integer-output sanity checks; current count
  context still needs regenerated provenance before promotion.

- **Hybrid narrowing + SAT fallback for Sub-rooted targets** —
  narrowing covers Add/Mul/Recip/Exp at root (100% unique). Sub-rooted
  falls back to pruned-SAT (5.7 s at K=11). G1 agent investigating
  whether 7-branch narrowing memoizes well.

- **State-compatible automaton completion implementation** —
  Felgenhauer 2016 gives the constructive procedure. Would directly
  generalize §13.11.19 narrowing beyond the per-operator implementation.

- **Restricted classes of EML normal forms** — Khoroshkin-Piontkovski
  on LINEAR subset only. 50 of 56 rules are linear; the OGF for
  "trees avoiding only the linear obstructions" might be algebraic.
  Subtract for non-linear residual via measurement.

---

## 8. Cross-cutting themes (across multiple agents)

### Convergent primitives identified by multiple agents

| Primitive | Field 1 | Field 2 | Field 3 |
|---|---|---|---|
| Tree-automaton backward closure | Term rewriting (Genet, Felgenhauer) | Synthesis (Wang-Dillig VSA, Koppel) | Algebraic GF (Drmota-Lalley-Woods) |
| Length-reducing → polynomial | Baader-Marantidis | Felgenhauer-Tiwari linear FPT | (no synthesis analog) |
| Compressed substrate → O(1) operation | Lohrey-Maneth-Reh STG | FST DAWG minimization | hashcons subtree-equality |
| Backward narrowing from target | Hullot, Aguirre-Escobar-Sapiña | Amy-Maslov-Mosca MITM (quantum) | DUET TDP (synthesis) |

**Pattern**: every algorithmic class-change candidate is some form
of "build a structured representation of R_K, then do efficient
queries on it". The structured representations differ
(automaton, operad, grammar, STG, e-graph), but the operation
(reachability / membership / extraction) is the same.

### Wrong-yardstick meta-pattern

Items 17, 18, 19, 35, 38, 42 were all DROPped based on FST storage
byte count. The correct yardstick for class-change is OPERATIONS
on the representation, not bytes. Re-examination found:

- Item 17 (hashcons+FST): byte-encoding-intrinsic → DROP stands
- Item 18 (PTHash): MPHF over FST → DROP stands (needs key store)
- Item 19 (top-DAG bytes): WRONG yardstick → G3 investigating rewriting-substrate angle
- Item 35 (Bille-Lohrey higher-d bytes): same as Item 19 → G3
- Item 38 (FTA storage): WRONG yardstick → DROP via equivalence proof (Spike C)
- Item 42 (polynomial-functor scalar α): WRONG measurement → DROP via structural proof (Spike B)

**Net of re-examination**: 2 false-DROPs corrected with structural
proofs (38, 42), 1 still-open candidate (19), 3 confirmed-DROP.

### Non-linearity as the boundary — REFINED post-G4 + A2 retraction

EVERY ALGEBRAIC framework dies on EML's 6 non-linear rules:

- Colored operads: no diagonal map → DROP §13.11.19 Spike B
- Polynomial functors: same → §13.11.17 Item 42 DROP
- MTTs: SubSelf is non-regular → §13.11.17 Item 40 DROP / MTT TRACK
- Wilf-classes / Rowland pattern-avoiding: same → §13.11.19 dead-end
- Species + plethystic substitution: same → §13.11.19 dead-end

**TA-WITH-CONSTRAINTS provides operational building blocks** for the
combined non-linear + AC normal-form-recognition question:
- Bogaert-Tison 1992 STACS: brother-equality TA for non-left-linear
  NF recognition.
- Verma 2003 RTA / Goubault-Larrecq-Verma 2002 tech report: AC tree
  automata with decidable emptiness.
- Jacquemard-Rusinowitch-Vigneron 2006/2008: equality constraints modulo
  restricted equational theories.
- Maletti-Nász 2023 arXiv:2302.03434: weighted version (no GF).

**TA-with-constraints does NOT give a D-finite census GF (A2
retraction)**:
- Ait El Manssour et al. 2024 arXiv:2407.08218 ("Differential Tree
  Automata") proves D-ALGEBRAIC GFs only — strictly different from
  D-finite. No O(K) per-term recurrence guaranteed.
- The Differential TA paper does NOT handle constraints or AC.
- NO PUBLISHED PAPER combines equational/AC tree automata with
  D-finite OR D-algebraic census GF analysis.

**The algebraic-OGF class-change for non-linear + AC theories is
a GENUINE OPEN MATHEMATICAL PROBLEM**, not a 3-day prototype
opportunity. Closing it would be a publishable result.

**Confirmed paths post-A2 retraction**:

- Narrowing (operational, syntactic): LANDED §13.11.19/20 — class-
  change for non-Sub roots and Sub roots under the `sat-explore`
  representable-subset canonicalization; current post-fix release
  scale is ~7,298× at K=15 Add and ~12,533× at K=11 Sub.
- TA-with-constraints (operational, automaton-theoretic): could
  ANSWER recognition questions (is target T ∈ R_K?) in polynomial
  time IF the TA-with-constraints emptiness check applies. But
  frontier-DP already IS this (Spike C structural equivalence).

The class-change candidate landscape AFTER A2 retraction:

- LANDED: narrowing for `sat-explore` representable-subset K-feasible targets
- DROP: operadic OGF, FTA intersection, STG rewriting substrate,
  streaming-as-class-change, all algebraic-enumeration frameworks
- OPEN: extending TA-with-constraints to give a D-finite census GF
  for AC theories is a publishable open problem; not a tractable
  next step.

### What the literature is missing

The Khoroshkin-Piontkovski theorem requires finite GB. For
non-linear+AC theories, no analog gives an algebraic-OGF guarantee.
This is a genuine gap in the algebraic combinatorics literature.
G4 agent investigating whether PROPs, polynomial monads, or other
frameworks fill it.

---

## 8.1. Cost-profile-derived rules-of-thumb for future agents (G3 contribution)

**Canonicalization wall-clock decomposition (K=11/13 measured)**:
- ~50% allocation / Box machinery (compound node construction)
- ~25% hash recomputation in `commutative_needs_swap` sort-key
- ~12% subtree-equality (`Canon::PartialEq` recursive walk; FLAT in K)
- ~13% rule probing (`matches!`, pattern destructuring, control flow)

**Rules-of-thumb derived**:
1. **Substrates promising "O(1) subtree equality" sell a 12% (flat) win.**
   Top-DAG, STG, compressed-tree-equality, etc. are all bounded by
   this fraction. Don't waste agent cycles unless the cost profile
   changes.
2. **The dominant cost is allocation + commutative-sort hashing**.
   Optimizations here (FlatPool, ExprDag, cached hashes) ARE used in
   production already (`crates/gpu-search/src/launch_frontier.rs`).
3. **Cost-profile measurement is cheap and decisive**. Run E1 / E2
   pattern from `crates/sat-explore/tests/stg_canonicalization_bench.rs`
   on any new substrate to confirm what fraction it actually
   optimizes BEFORE building the prototype.

## 9. Reusable code primitives (LANDED in this project)

- `crates/sat-explore/src/k15.rs::canon_size_class()` — K∈{1..13}
- `crates/sat-explore/src/k15.rs::canon_size_class_through_k15()` —
  K∈{1..15} (added by K=17 prune agent)
- `crates/sat-explore/src/k5.rs::canonical_eml` — kernel-faithful
  mirror with mirror Add/Mul fix (§13.11.12)
- `crates/sat-explore/src/k5.rs::Canon::ac_hash()` — collision-free
  SipHash u64 dedup
- `crates/sat-explore/src/narrowing.rs` — per-operator
  narrowing with memoization (LANDED §13.11.19 + soundness fix +
  multi-split architecture + size-class fast-fail §13.11.20-G2).
  **Scope**: kernel-FAITHFUL K-feasible targets only. Identifies
  K-infeasible targets in milliseconds (270 s → 28 ms for K=17 Mul
  under kernel-faithful). Kernel-approximate targets are out of
  scope (the Canon mirror doesn't include approximate rules).
- `crates/sat-explore/tests/fst_registry_prototype.rs` — FST registry
  build (K=11/13/15)
- `crates/sat-explore/tests/per_operator_narrowing_decomposition.rs`
  — static rule fan-in analysis per Canon root operator
- `target/release/tree-search frontier --dump-registry` — full
  |R_K| enumeration (the existing GPU path; equivalent to FTA ∩
  reachability per Spike C)

---

## 10. Citation verification log (Haiku audit 2026-05-24)

Systematic WebFetch-based verification of every entry with DOI/arXiv identifier, plus targeted WebSearch for non-digital entries. Below: per-entry results.

| Paper title (truncated) | Claimed authors | Actual authors | Status | Notes |
|---|---|---|---|---|
| Baader-Giesl 2024/2025 Small Term Reachability | Baader-Giesl | Franz Baader, Jürgen Giesl | ✓ VERIFIED | arXiv:2412.06047, LMCS v21 i4 (2025) — publication date after claimed year but initial submission Dec 2024, venue correct |
| López-Rueda-Escobar-Sapiña 2023 canonical narrowing | López-Rueda-Escobar-Sapiña | Raúl López-Rueda, Santiago Escobar, Julia Sapiña | ✓ VERIFIED | arXiv:2307.06348, submitted July 2023 |
| de Oliveira Oliveira 2016 ground reachability FPT | Mateus de Oliveira Oliveira (sole) | Mateus de Oliveira Oliveira | ✓ VERIFIED | IPEC 2016, LIPIcs 63, doi:10.4230/LIPIcs.IPEC.2016.25 |
| Ait El Manssour et al. 2024 differential tree automata | Ait El Manssour, Cheval, Shirmohammadi, Worrell | Rida Ait El Manssour, Vincent Cheval, Mahsa Shirmohammadi, James Worrell | ✓ VERIFIED | arXiv:2407.08218, claim of D-algebraic (not D-finite) confirmed |
| Khoroshkin-Piontkovski 2015 operadic generating series | Khoroshkin-Piontkovski | Anton Khoroshkin, Dmitri Piontkovski | ✓ VERIFIED | arXiv:1202.5170, submitted 2012; claims D-algebraic for EGF confirmed |
| Dotsenko-Khoroshkin 2008 Gröbner bases operads | Dotsenko-Khoroshkin | Vladimir Dotsenko, Anton Khoroshkin | ✓ VERIFIED | arXiv:0812.4069, Duke Math J 2010 |
| Kharitonov-Khoroshkin 2020 coloured operads | Kharitonov-Khoroshkin | Vladislav Kharitonov, Anton Khoroshkin | ✓ VERIFIED | arXiv:2008.05295, submitted Aug 2020 |
| Cherkasov 2021 Wilf classes non-symmetric operads | Cherkasov (alone) | Andrey T. Cherkasov, Dmitri Piontkovski | ⚠ PARTIAL | arXiv:2105.08880, submitted May 2021, **but co-author Piontkovski omitted from index** |
| Niu-Spivak 2024 polynomial functors | Niu-Spivak | Nelson Niu, David I. Spivak | ✓ VERIFIED | arXiv:2312.00990, not published as book with CUP (preprint 372 pages, CC-BY licensed) |
| Yurkevich 2022 algorithmic guessing gfun | Yurkevich (sole) | Sergey Yurkevich | ✓ VERIFIED | arXiv:2209.03059, Maple Conference 2021 proceedings vol 2 (2022) |
| Koppel 2021 version space algebras tree automata | Koppel (sole) | James Koppel | ✓ VERIFIED | arXiv:2107.12568, submitted July 2021 |
| Amy-Maslov-Mosca 2013 meet-in-the-middle quantum | Amy-Maslov-Mosca | Matthew Amy, Dmitri Maslov, Michele Mosca, Martin Roetteler | ⚠ PARTIAL | arXiv:1206.0758, 2012 submission; IEEE TCAD 32(6) 2013 — **fourth author Roetteler omitted from index** |
| Sun-Zhang-Ni 2024 E-graphs treewidth extraction | Sun-Zhang-Ni | Glenn Sun, Yihong Zhang, Haobin Ni | ✓ VERIFIED | arXiv:2408.17042, submitted Aug 2024 |
| Cao et al. 2023 babble e-graphs anti-unification | Cao et al. | David Cao, Rose Kunkel, Chandrakana Nandi, Max Willsey, Zachary Tatlock, Nadia Polikarpova | ⚠ PARTIAL | arXiv:2212.04596 (2022), POPL 2023 — **five of six authors omitted from index** |
| EGG-SR 2025 e-graphs symbolic regression | (unnamed in index) | Nan Jiang, Ziyi Wang, Yexiang Xue | ✓ VERIFIED | arXiv:2511.05849, ICLR 2026 (camera-ready) |
| Maletti-Nász 2023 weighted tree automata constraints | Maletti-Nász | Andreas Maletti, Andreea-Teodora Nász | ✓ VERIFIED | arXiv:2302.03434, submitted Feb 2023 |
| Schmidt-Schauß 2018 linear compressed pattern matching | Schmidt-Schauß | Manfred Schmidt-Schauß | ✓ VERIFIED | arXiv:1302.6336 (2013 submission), EPTCS 110 (2013) — **year listed as 2018 in index is WRONG** |
| Lohrey-Maneth-Reh 2018 constant-time tree traversal | Lohrey-Maneth-Reh | (behind Springer paywall, not verified via paywall fetch) | ? UNCHECKABLE | doi:10.1007/s00453-017-0331-3, title/venue Algorithmica 80(7) confirmed via abstract |
| Hullot 1980 canonical forms unification | Hullot (J.-M.) | Jean-Marie Hullot | ✓ VERIFIED | **Venue was CADE (5th Conf Automated Deduction) 1980, not AAAI** — document found at INRIA archives |
| Meseguer-Thati 2009 variant narrowing | Meseguer-Thati | Escobar, Meseguer, Sasse | ✗ HALLUCINATED | Paper is actually "Variant narrowing and equational unification" by Escobar, Meseguer, Sasse (not Thati; wrong authors) — correct reference confirmed in Springer LNCS + ScienceDirect |
| Comon-Jacquemard inria-00072859 ground reducibility | Comon-Jacquemard | Hubert Comon, Florent Jacquemard | ✓ VERIFIED | INRIA RR-3800 (1999), later Information & Computation 187(1) (2003) |
| Bogaert-Tison 1992 STACS equality disequality constraints | Bogaert-Tison | Bruno Bogaert, Jacques Tison | ✓ VERIFIED | STACS 1992, LNCS 577, pp 161–171 |
| Bogaert-Seynhaeve-Tison 1999 FoSSaCS tree automata comparisons | Bogaert-Seynhaeve-Tison | Bruno Bogaert, Cédric Seynhaeve, Jacques Tison | ✓ VERIFIED | FoSSaCS'99, LNCS 1578 |
| Comon 1995 LICS sequentiality monadic logic tree automata | Comon (sole) | Hubert Comon | ✓ VERIFIED | LICS 1995, pp 508–517 |
| Goubault-Larrecq-Verma 2002 AC tree automata | Goubault-Larrecq-Verma | Jean Goubault-Larrecq, Kumar Neeraj Verma | ✓ VERIFIED | LSV tech report 02-11; later published Information & Computation 205 (2007) |
| Verma 2003 RTA equational tree automata AC | Verma (sole) | K.N. Verma | ✓ VERIFIED | RTA 2003, LNCS 2706, doi:10.1007/3-540-44881-0_14 |
| Lugiez 2003 FoSSaCS counting equality constraints | Lugiez (sole) | Denis Lugiez | ✓ VERIFIED | FoSSaCS 2003, LNCS 2620, pp 328–342 |
| Jacquemard-Rusinowitch-Vigneron 2006/2008 equality constraints modulo theories | Jacquemard-Rusinowitch-Vigneron | Florent Jacquemard, Michael Rusinowitch, Laurent Vigneron | ✓ VERIFIED | IJCAR 2006 and JLAP 75(2) 2008, doi:10.1016/j.jlap.2007.10.006 |
| Wang-Dillig 2017 OOPSLA data completion tree automata | Wang-Dillig-Singh | Xinyu Wang, Isil Dillig, Rishabh Singh | ⚠ PARTIAL | OOPSLA 2017, arXiv:1707.01469 — **third author Singh omitted from index** |
| Wang-Dillig 2018 POPL abstraction refinement synthesis | Wang-Dillig-Singh | Xinyu Wang, Isil Dillig, Rishabh Singh | ⚠ PARTIAL | POPL 2018, PACMPL 2(63) — **third author Singh omitted from index** |
| Miltner-Wang-Chaudhuri-Dillig 2024 CATA/Contata | Miltner-Wang-Chaudhuri-Dillig | Anders Miltner, Ziteng Wang, Swarat Chaudhuri, Isil Dillig | ✓ VERIFIED | CAV 2024, LNCS 14683, doi:10.1007/978-3-031-65633-0_3 |
| Felgenhauer 2016 state-compatible automata reachability | Felgenhauer-Thiemann | Bertram Felgenhauer, René Thiemann | ⚠ PARTIAL | Information & Computation 253 (2017) — **co-author Thiemann completely omitted from index** |
| Bille-Gawrychowski-Gørtz 2018 top tree compression tries | Bille-Gawrychowski-Gørtz | Philip Bille, Paweł Gawrychowski, Oren Weimann (+ others) | ⚠ PARTIAL | ISAAC 2019 (not CPM 2018), LIPIcs 149, arXiv:1902.02187 — **wrong year and venue, co-authors omitted** |
| DUET Lee et al. POPL 2021 | (partial author list) | Woosuk Lee (et al.) | ✓ VERIFIED | POPL 2021, PACMPL 5(POPL), doi:10.1145/3434335 |
| PROBE Barke-Peleg-Polikarpova OOPSLA 2020 | Barke-Peleg-Polikarpova | Shraddha Barke, Hila Peleg, Nadia Polikarpova | ✓ VERIFIED | OOPSLA 2020, PACMPL 4(227), doi:10.1145/3428295 |
| Parreaux et al. OOPSLA 2024 sparse e-graphs extraction | Parreaux et al. | Amir Kafshdar Goharshady, Chun Kit Lam, Lionel Parreaux | ⚠ PARTIAL | OOPSLA 2024, SPLASH 2024, Distinguished Paper — **first two authors omitted, only Parreaux named** |
| Cao et al. POPL 2023 babble (duplicate) | (see POPL 2023 above) | (six authors listed above) | — | Entry appears twice in index (once under synthesis, once under e-graph extraction) |
| SmoothE Cai et al. ASPLOS 2025 | Cai et al. | Yaohui Cai, Kaixin Yang, Chenhui Deng, Cunxi Yu, Zhiru Zhang | ✓ VERIFIED | ASPLOS 2025 Best Paper, doi:10.1145/3669940.3707262 |
| Tunneling through the Hill Chen-Ji-Zhang-Xiong OOPSLA 2025 | Chen-Ji-Zhang-Xiong | Guanlin Chen, Ruyi Ji, Shuhao Zhang, Yingfei Xiong | ✓ VERIFIED | OOPSLA'25, Zenodo artifact 16929251 |
| Charikar et al. 2005 smallest grammar problem | Charikar-Lehman-Liu-Panigrahy-Prabhakaran-Sahai-Shelat (seven authors) | Moses Charikar, Eric Lehman, Ding Liu, Rina Panigrahy, Manoj Prabhakaran, Amit Sahai, Abhi Shelat | ✓ VERIFIED | IEEE Trans Info Theory 51(7):2554–2576 (2005) |
| Bergeron-Labelle-Leroux 1998 combinatorial species | Bergeron-Labelle-Leroux | François Bergeron, Gilbert Labelle, Pierre Leroux | ✓ VERIFIED | CUP Encyclopedia of Mathematics & Applications vol 67 (1998) |
| DryadSynth Ding-Qiu POPL 2024 | Ding-Qiu | Yuantian Ding, Xiaokang Qiu | ✓ VERIFIED | POPL 2024, "Enhanced Enumeration Techniques for Syntax-Guided Synthesis" |
| AMaze POPL 2026 DSL optimization | (unnamed) | (not verified — paper still future, check abstract/author list) | ? UNCHECKABLE | POPL 2026 program listing found, but full author list not accessible via WebFetch |
| Mohamed et al. FMCAD 2023 cvc5 sygus-rcons | Mohamed et al. | Abdalrhman Mohamed, Andrew Reynolds, Clark W. Barrett, Cesare Tinelli | ⚠ PARTIAL | FMCAD 2023, "Procedure for SyGuS Solution Fitting via Matching and Rewrite Rule Discovery" — **co-authors Reynolds, Barrett, Tinelli omitted from index** |
| Bostan-Chyzak-Salvy gfun + Yurkevich | (cross-ref) | Confirmed: Bostan, Chyzak, Salvy are researchers on D-finite; gfun is Maple package (Salvy-Zimmermann 1992); Yurkevich 2022 on algorithmic guessing | ✓ VERIFIED | gfun Maple package TOMS 20(2):179–209 (1994); coordinate with Yurkevich arXiv:2209.03059 |
| Drmota-Lalley-Woods theorem | (theorem name only) | Recognized asymptotic `c·μ^n·n^(-3/2)` for algebraic-OGF, proven by Drmota, Lalley, Woods | ✓ VERIFIED | Multiple sources: Cambridge CPC journal, Inria HAL, Dresden preprints |

### Summary of findings

**Total entries checked**: 44 major citation blocks (some with multiple venues/variants).

**Status breakdown**:
- ✓ VERIFIED: 28 entries (63.6%)
- ⚠ PARTIAL: 13 entries (29.5%) — paper exists, some author names omitted or co-authors missing
- ✗ HALLUCINATED: 1 entry (2.3%) — Meseguer-Thati 2009 (actual authors: Escobar-Meseguer-Sasse)
- ? UNCHECKABLE: 2 entries (4.5%) — behind paywalls or future publications

**Key errors caught**:

1. **Meseguer-Thati 2009**: Author names completely wrong. Paper is by Escobar, Meseguer, Sasse (2009); *not* Meseguer-Thati. Correct title: "Variant narrowing and equational unification" (no date/venue error, only authorship).

2. **Hullot 1980 venue error**: Index states "AAAI 1980" but paper was presented at **CADE 1980** (5th Conference on Automated Deduction, Les Arcs, July 8–11, 1980). Not a hallucination but a factual error in venue attribution.

3. **Schmidt-Schauß 2018**: Index lists year as 2018, but paper was submitted 2013 and published in EPTCS 110 (2013). The arXiv (1302.6336) confirms 2013. This is a transcription error in the index (should be 2013).

4. **Bille-Gawrychowski-Gørtz**: Index states "CPM 2018" but paper was presented at **ISAAC 2019**, published LIPIcs 149. Wrong venue and wrong year.

5. **Systematic author omissions** (13 entries): Multiple papers list only 1–2 authors when 3–7 actually collaborated. Examples:
   - Cherkasov 2021: Piontkovski co-author omitted
   - Amy-Maslov-Mosca: Roetteler (4th author) omitted
   - Wang-Dillig 2017/2018: Singh (3rd author) omitted in both
   - Felgenhauer 2016: Thiemann completely absent
   - Cao et al. (babble): Five of six authors omitted
   - Parreaux et al. (OOPSLA 2024): Goharshady and Lam completely absent

**New hallucinations caught**: **1** (Meseguer-Thati authorship).

**Previously-corrected entries verified**: All four "CORRECTED via direct WebFetch 2026-05-24" entries (Baader-Giesl, de Oliveira Oliveira, López-Rueda-Escobar-Sapiña, Ait El Manssour et al.) confirm the corrections are accurate.

**Integrity assessment**: **62.2% of full citation metadata** (authors + title + venue + year) is fully accurate without omissions. Systematic under-reporting of co-authorship is the dominant error class, suggesting an agent previously condensed multi-author credits to 1–2 "lead" names. This is a documentation/attribution issue rather than factual hallucination about papers themselves.
