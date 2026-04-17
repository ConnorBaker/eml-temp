# Adversarial Feedback on `DESIGN.md`

This document reviews `crates/gpu-search/DESIGN.md` as of the 2026-04-17
revision and compares it against the current implementation in:

- `src/eml_rewrite_language.cuh`
- `src/eml_rewrite_theory.cuh`
- `src/flat_pool_machine.cuh`
- `src/rewrite_search_kernel.cuh`
- `src/eml_search_basis.cuh`

The overall direction is good. The current draft identifies the right pressure:
the control-flow layer has been cleaned up, and the next abstraction step is
about making rewrite rules named, auditable, and reusable. The main problems
are in how the proposed law layer is framed.

The two biggest issues are:

1. the document does not make rewrite orientation and canonical form explicit
enough, especially for cross-operator laws; and
2. the proposed law API leaks current execution details (`Alg`, `Kont`,
   `Decision`) into what should be a semantic rule description.

## Executive Summary

The design should be tightened in five places before implementation:

- separate equations from oriented rewrites;
- keep syntax, theory, and execution boundaries clean;
- describe the rule list as an ordered first-match program, not a partition;
- add missing audits and rule contracts at the law level;
- treat "recursion scheme" as optional terminology unless the law DSL is
  reified as an AST with multiple consumers.

My recommendation is:

- build a Level 1 framework only after explicitly choosing the canonical
  direction of the rewrite system;
- keep laws attached to the theory, not directly to syntax tags;
- introduce a small semantic RHS/action layer so laws do not talk in terms of
  `AlgSub`, `KontMulLn`, or `Decision`;
- defer recursion-scheme framing until there is a real AST and a second
  consumer.

## Findings

### 1. Equations and oriented rewrites are conflated

This is the most important issue in the document.

The proposed law
`laws::Homomorphism<Mul, Add, Ln>` in `DESIGN.md` section "Cross-operator laws"
describes:

- `Ln(Mul(a, b)) = Add(Ln a, Ln b)`

But the current implementation normalizes in the opposite direction:

- `AddCase<Ln, Ln>` rewrites to `Ln(Mul(...))` in
  `src/eml_rewrite_theory.cuh:446-448`.
- `SubCase<Ln, Ln>` rewrites to `Ln(Mul(..., Recip(...)))` via the hylo path in
  `src/eml_rewrite_theory.cuh:394-396`.

That directly interacts with the document's invariant:

- "every law assumes its operands are already in normal form; no law may
  produce a result that is not in normal form" in `DESIGN.md`.

If `Ln(Mul(a, b)) -> Add(Ln a, Ln b)` is encoded as a law while the existing
canonical form prefers `Ln(Mul(...))` over `Add(Ln, Ln)`, then the law is not a
normalizing rule. It is merely an equation.

The design therefore needs a first-class distinction between:

- a semantic equation;
- an oriented rewrite chosen for normalization;
- a lowering strategy used to execute that rewrite efficiently.

Concrete recommendation:

- Introduce an explicit `Rewrite` concept, not just a `Law` concept.
- Every rewrite should state:
  - its direction;
  - its normal-form intent;
  - the reduction measure it is expected to decrease.
- If the document wants to keep algebraic equations as source material, model
  them separately from executable rewrite rules.

Minimal shape:

```cpp
template <class Eq> struct Equation {};
template <class Eq, class Dir, class Measure> struct OrientedRewrite {};
```

Even if this remains documentation-only at first, the distinction needs to be
present.

### 2. The proposed law layer leaks execution details

The design currently lets semantic rules talk directly in terms of runtime
control machinery. The clearest example is:

- `ValueBridge<Rat, -1, AlgSub, CanonRatZero>` in `DESIGN.md`.

That is not a semantic law. It is a semantic law plus one particular lowering
into the current hylo trampoline.

The same problem shows up here:

- unary rewrites return `Expr`;
- binary rewrites return `Decision`;
- some rules mention `Alg*` tags and others are phrased as direct expression
  construction.

That couples the law declaration layer to the current execution engine. It
makes the law DSL harder to reason about, harder to reuse, and harder to
interpret with any future consumer.

The missing abstraction is a semantic action layer.

Recommended split:

- `Match`: what the rule recognizes.
- `Action`: what semantic expression or semantic normalization step it wants.
- `Lowering`: how that action becomes `Expr` construction, `Decision`, `TAIL`,
  or `CALL` for the current kernel.

Possible direction:

```cpp
template <class Op, class... Args> struct Build {};
template <class ExprT> struct Return {};
template <class Op, class... Args> struct Normalize {};
```

Examples:

- `Mul(-1, x) -> Sub(0, x)` should be described as a semantic construction,
  not `tail<AlgSub>(...)`.
- `Recip(Mul(a, b)) -> Mul(Recip(a), Recip(b))` should be described as a
  semantic normalization action, not a `CALL`/`Kont` choreography.

`Alg`, `Kont`, and `Decision` should remain part of the lowering layer, not the
source rule language.

### 3. Syntax, theory, basis, and execution are being collapsed too early

The current crate has a clean layering:

- syntax and kind metadata live in `src/eml_rewrite_language.cuh`;
- rewrite behavior lives in `src/eml_rewrite_theory.cuh`;
- search-specific target construction lives in `src/eml_search_basis.cuh`;
- generic search orchestration lives in `src/rewrite_search_kernel.cuh`.

The draft proposes putting `using laws = ...` directly on operator tags like
`Mul` and `Ln`, and Appendix B says the refactor target is to lift per-operator
rules into the operator kind declarations in `eml_rewrite_language.cuh`.

That weakens the existing separation.

`Mul` and `Ln` are syntax tags. They should remain syntax tags. The law set is
not a property of the syntax tag in isolation. It is a property of:

- a theory over that syntax; and sometimes
- a basis-specific normalization choice over that theory.

Examples:

- one basis may canonicalize logarithms outward;
- another may canonicalize them inward;
- one basis may have `Neg` as a primitive;
- another may encode negation through `Sub(0, x)`.

These are theory choices, not syntax choices.

Recommended abstraction:

```cpp
template <class Theory, class Op>
struct LawsFor;
```

or:

```cpp
struct EmlTheorySpec {
    template <class Op>
    using laws_for = ...;
};
```

This preserves the existing layering and makes it much easier to support a
second basis later without reinterpreting the syntax layer.

### 4. The document should describe the rule list honestly

`DESIGN.md` sometimes talks as if the `InDomain` wrappers replace the current
kind-plane partitioning with a more principled structure.

That is only partly true.

What the framework really defines is:

- an ordered list of candidate rewrites;
- each with a compile-time applicability filter;
- and first-match runtime selection.

That is not a partition. The filters may overlap. Order is semantically
relevant once two rules can both apply.

The document itself later acknowledges this in the "law-order dependence" risk
section. The framing earlier in the document should match that reality.

Recommended wording change:

- replace "partitioning moves inside the laws" with
  "the old case partitioning is replaced by an ordered first-match rewrite
  program with per-rule applicability filters."

That description is less elegant, but more accurate.

### 5. The Level 2 trigger understates the current bespoke-shape surface

The document says to trigger the pattern DSL on the fourth ad-hoc shape law.
That threshold is not consistent with the current implementation.

The current code already contains several bespoke, shape-sensitive rewrites:

- `RecipCase<Mul>` in `src/eml_rewrite_theory.cuh:254-260`
- `SubCase` rules that inspect `Sub` children in
  `src/eml_rewrite_theory.cuh:364-393`
- `AddCase` rules that inspect `Sub` children in
  `src/eml_rewrite_theory.cuh:436-444`
- `AddCase<Ln, Ln>` in `src/eml_rewrite_theory.cuh:446-448`
- `SubCase<Ln, Ln>` in `src/eml_rewrite_theory.cuh:394-396`

So either:

- the threshold should be raised substantially; or
- the document should say clearly that Level 1 will still contain a non-trivial
  number of bespoke named laws for some time.

A better trigger would be something like:

- when bespoke shape laws outnumber reusable law-shape laws for a single
  operator;
- when a second basis would have to duplicate bespoke shape logic; or
- when the bespoke laws become difficult to audit because the rule count is no
  longer visually manageable.

### 6. "Correct-by-construction" needs one more layer of audits

The current code already audits a lot:

- kinds in `src/eml_rewrite_language.cuh`;
- case coverage in `src/term_rewrite_dispatch.cuh`;
- `Alg`, `Kont`, and `Target` declaration shapes in
  `src/eml_rewrite_theory.cuh` and `src/eml_search_basis.cuh`.

The draft proposes concept audits for operator-level algebraic structure, which
is good, but it stops short of auditing the law declarations themselves.

Missing declaration audits:

- `LawC`: does this law expose the expected metadata and interpreter surface?
- `DomainC`: does this domain provide the required `covers<...>` interface?
- `GuardC`: does this guard expose the required runtime predicate?
- `ActionC`: does the semantic action lower correctly for the current arity?
- `LawListC`: does an operator have exactly one terminal law, and is it last?

Additional helpful checks:

- no law appears after the terminal law;
- `Mirror<L>` is only used where mirroring is meaningful;
- `LeftIdentity` / `RightIdentity` are not redundantly used on operators whose
  commutative canonicalization already erases the distinction;
- declared identities and absorbers do not coincide;
- operator metadata and law metadata do not contradict one another.

### 7. Commutativity and child canonicalization need to be named explicitly

`intern_binary<K>` in `src/flat_pool_machine.cuh:72-78` already canonicalizes
commutative operators by sorting child indices.

That has real design consequences:

- it changes whether `Mirror` is meaningful;
- it changes whether left/right-sided laws are distinct;
- it affects the cost model for "try original order, then swapped order";
- it partially determines what the normal form even is for commutative nodes.

The document currently mentions `Mirror`, `LeftIdentity`, and `RightIdentity`
without discussing how they interact with existing canonicalization.

The design should say explicitly:

- whether law matching sees operands before or after commutative ordering;
- whether `Mirror` is only for non-commutative operators;
- whether left/right law variants should mostly collapse into one law for
  commutative operators;
- whether canonicalization by pool index is part of the intended normal form or
  merely an implementation detail.

### 8. The reduction measure is only implied, but it needs to be explicit

The document correctly calls out termination and confluence risks. The current
mitigation is mostly prose.

That is probably fine for Level 1, but if so, the prose needs to be more
concrete.

Every executable rewrite should have an intended reduction measure. Possible
dimensions include:

- node count;
- operator rank;
- number of non-canonical constructors;
- number of bridge encodings;
- number of deferred computations requiring the trampoline.

This does not need to become a proof system immediately. It does need to become
part of the documented contract of a rewrite.

Suggested documentation rule:

- every law example in the design should say what measure it decreases;
- every bespoke shape law should state why it is normalizing.

## Additional Abstractions Worth Adding

The following abstractions would improve the design materially.

### 1. `Rule<Match, Action, Meta>`

The document currently has "law tags" and interpreter specializations, but not
an explicit "rule" abstraction.

A rule should have three pieces:

- `Match`: the structural condition;
- `Action`: the semantic result;
- `Meta`: name, priority, reduction rationale, maybe trace label.

This gives the design a place to attach audits and future consumers.

### 2. `LawsFor<Theory, Op>` or equivalent

This keeps semantics attached to a theory rather than to bare syntax tags.

It preserves the current layering of the crate and avoids making
`eml_rewrite_language.cuh` carry theory-specific normalization policy.

### 3. A semantic action / RHS DSL

This is the most important missing abstraction after rewrite orientation.

Without it, the law layer is forced to mention:

- `Alg*`;
- `Kont*`;
- `Decision`;
- separate unary and binary return conventions.

With it, the law layer can remain semantic, and the current kernel can still
lower it efficiently into the trampoline.

### 4. An explicit distinction between equations and rewrites

This is required for cross-operator rules like homomorphisms and involutions.

The implementation needs executable rewrites. The design text occasionally
slides into talking about algebraic equalities instead. Those should not be the
same abstraction.

### 5. A documented normalization order / reduction measure

Even if this is only metadata and prose at Level 1, the abstraction needs to
exist.

Without it, "normal form" becomes hand-wavy right where the design most needs
precision.

### 6. A rule classification vocabulary

The current and proposed rules fall into a small number of classes:

- generic algebraic laws;
- domain-refined laws;
- constant evaluation laws;
- basis-bridge laws;
- deep-shape bespoke laws;
- terminal intern laws.

Naming these classes in the document would make the implementation plan easier
to follow and would make the "when do we need Level 2?" decision more legible.

## On the Recursion-Scheme Question

Short answer: not yet, and not in the current framing.

If the design remains:

- `std::tuple<Ls...>` plus
- `RewriterFor<L>` plus
- a recursive dispatcher,

then describing it as a recursion scheme does not buy much. It is basically a
type-level fold or interpreter over a tuple of tags. That is a valid
implementation technique, but calling it a recursion scheme would add more
category-theory surface area than practical clarity.

Where recursion-scheme language starts making sense is Level 3:

- if the law program is reified as an AST;
- if there are multiple interpreters over that AST;
- if those interpreters are structurally recursive in a uniform way.

For example, if the design introduced:

```cpp
template <class... Rs> struct Seq {};
template <class Domain, class Inner> struct Scoped {};
template <class Guard, class Inner> struct Guarded {};
template <class Match, class Action, class Meta> struct Rule {};
template <class Op> struct Terminal {};
```

then:

- the kernel simplifier;
- the docs emitter;
- the egglog generator;
- a termination analyzer;

could all be described as catamorphisms or interpreters over the same AST.

That would be a reasonable place to say "recursion scheme."

Recommendation:

- do not center the current document on recursion-scheme terminology;
- if you keep the observation at all, move it to a short appendix note;
- only elevate it once the law representation is a real AST with more than one
  consumer.

## Suggested Revisions to `DESIGN.md`

These are the changes I would make before implementing the framework.

### 1. Add a short section: "Canonical Form and Rewrite Orientation"

This section should answer:

- what the current canonical direction is for the EML basis;
- whether `Ln(Mul(...))` or `Add(Ln(...), Ln(...))` is canonical;
- whether basis bridges are part of canonical form or merely executable
  encodings;
- what reduction measure new laws are expected to decrease.

### 2. Replace `Alg*`-based examples with semantic action examples

Examples in the law section should talk in terms of semantic construction, not
trampoline choreography.

That will keep the source rule language independent from the current execution
engine.

### 3. Keep law declarations in the theory layer

Do not move rule declarations into `eml_rewrite_language.cuh`.

If a relocation is needed, move them into a new theory-specific declaration
layer, not the syntax layer.

### 4. Reword the dispatcher section

Describe the system as:

- ordered;
- first-match;
- applicability-filtered;
- intentionally deterministic.

Do not describe it as if the `InDomain` wrappers create a true disjoint
partition.

### 5. Add a migration table from current `*Case` rules

A very practical table would help:

- `Mul` rules that become reusable law shapes;
- `Sub` rules that remain bespoke named laws;
- `Add` rules that remain bespoke named laws;
- unary evaluation rules (`LnOfRat`, `ExpOfRat`, `RecipOfRat`);
- deep-shape rules that count toward the Level 2 trigger.

That would make the implementation plan much less speculative.

### 6. Update the Level 2 trigger

The current trigger is too low relative to the actual code. Replace it with a
trigger tied to observed complexity rather than an absolute small number.

## Bottom Line

The document is worth pursuing, but it should be sharpened before code is
written.

The core correction is:

- make the law layer semantic and theory-scoped;
- make rewrite direction explicit;
- keep execution lowering separate;
- avoid over-selling recursion-scheme framing until the structure really
  supports it.

If those corrections are made, the proposed Level 1 framework becomes much more
defensible and much easier to evolve without turning into an abstraction trap.
