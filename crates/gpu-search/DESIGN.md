# GPU Rewrite Kernel: Abstraction Design

This document specifies the GPU search kernel's layered design as
currently implemented. It captures: (a) the canonical form and
reduction measure generated bases commit to; (b) the four-layer
architecture (syntax / rewrite library / GPU backend / basis theory);
(c) the library's DSLs, normalization, classification, shape
extraction, Plan metaprogram, and audit machinery; (d) the backend's
`Lower` interface and synthesized continuation registry; (e) the
theory's declarations and audit block; (f) the categorical framing
and future-interpreter surface; (g) outstanding risks and work.

The framework lives inside `crates/gpu-search/src/` in directories
that mirror the layers, so a future extraction of the `rewrite::`
library to a standalone crate is a physical move rather than a
redesign.

## Constraints

- **Single basis per kernel image.** Each active basis registry entry gets
  its own generated syntax, theory, GPU backend shape layer, search kernel
  image, pilot kernel image, frontier kernel image when arity is within the
  generated frontier bound, and generated kernel-rule egglog oracle for host
  equiv-audit. Coexistence of multiple bases in one CUDA translation unit is
  not a goal.
- **Compile-time erasure.** All abstraction machinery resolves at
  template instantiation time. The generated PTX matches — within
  inliner noise — what a hand-written specialized kernel would
  produce.
- **Exact symbolic reasoning.** No floating-point arithmetic, no
  approximations. The kernel does structural term rewriting; every
  hit is exact.
- **Correct-by-construction.** Missing cases, missing implementations,
  and silent fall-throughs are compile errors, not runtime bugs.
  `__builtin_unreachable` paths that depend on author vigilance are
  avoided. The remaining unreachables are guarded by structural
  invariants (e.g., an index is in range by construction through
  `static_assert`).
- **Closed DSL.** Every construct authors write is built from
  library-provided primitives plus structural combinators. No
  author-written `apply` body, no author-written predicate body, no
  per-rule opaque mechanism. `Compute` takes one of
  `rewrite::computes::*` (or a `Compose` over them); `Where` /
  `Satisfies` take one of `rewrite::predicates::*` (or a boolean
  combinator). The runtime trust base is the pool layer
  (`intern_for<Op>` in `backend/gpu/pool_machine.cuh`), whose invariants
  are named and CI-property-tested, not ad-hoc.
- **Layered.** Syntax, rewrite library, backend, and theory live in
  separate directories, separate namespaces, and separate type
  languages. A theory's rewrites are not properties of syntax tags.

Baseline performance (mul K=17, sm_89) is ~77-80 ms / 38-40 regs /
82% occupancy. The 2026-04-30 `tree-search bench mul --max-k 17
--runs 1` spot-check measured 80.20 ms / 40 regs / 82.06% occupancy
for `search_kernel_eml_minimal_vars2_batched`. Every abstraction change is
verified with `ncu` and `cargo bench -p tree-search` before/after.

---

## Part I: Canonical form and reduction measure

Before specifying the rewrite framework, we fix the canonical form
of the EML basis and the reduction measure rewrites are expected to
decrease. These commitments are what the framework encodes; it
cannot derive them.

### The EML canonical form

Logarithms canonicalize *inward*. The existing rules establish this:

| Existing rewrite | Rule tag | Direction |
| --- | --- | --- |
| `Add(Ln a, Ln b) → Ln(Mul(a, b))` | `add_ln_ln` | inward |
| `Sub(Ln a, Ln b) → Ln(Mul(a, Recip(b)))` | `sub_ln_ln` | inward |
| `Ln(Exp x) → x` | `ln_exp` | peel |
| `Exp(Ln x) → x` | `exp_ln` | peel |

The opposite orientation (`Ln(Mul a b) → Add(Ln a, Ln b)`) does not
fire. These are mathematically equivalent equations; the rewrite
system commits to one direction, recorded as part of each rule's
computed classification (Part III).

### Canonical child ordering for commutative operators

Commutative operators canonicalize their children's order at intern
time by **semantic priority**, not pool index. Priority is a total
order on kinds (`syntax/eml/kinds.cuh::KindPriority`):

| Priority band | Kinds |
| --- | --- |
| 0 (special) | `Undef`, `NegInf`, `PosInf` |
| 1 (literals) | `Rat` |
| 2 (variables) | `Var` |
| 3 (compound) | `Recip`, `Ln`, `Exp`, `Mul`, `Sub`, `Add` |

Within a band, tie-breaks are deterministic (lower pool index wins
position 0). The ordering depends only on the structure of the
Exprs, not on their allocation order across threads.

Consequence: `Mul(1, x)` and `Mul(x, 1)` both canonicalize to
`Mul(1, x)` because `Rat` has priority 1 and `Var` has priority 2.
Rules are authored in the canonical form only —
`Shape<Mul, Exactly<One>, Var<0>> → Return<Ref<0>>` covers both
input orderings. The mirror pairs that a pool-index ordering would
force disappear.

The commutative-child sort happens inside `intern_binary<Op>` for
every commutative `Op`; the swap predicate
`syntax::eml::commutative_needs_swap` is property-tested against
antisymmetry and within-band monotonicity as `static_assert`s in
`syntax/eml/kinds.cuh`.

### Basis encodings

Some rewrites exist because the EML basis lacks a primitive.
Negation has no operator; it is encoded as `Sub(0, x)`. Rather than
treat this as a one-off escape hatch, the theory declares the
encoding once at the theory level:

```cpp
using NegationEncoding = rewrite::encoding::Negation<
    /*Form=*/ match::Shape<Sub, match::Exactly<CanonRatZero>, match::Var<0>>,
    /*InverseOp=*/ Add
>;
```

With this declaration, the library structurally classifies rules
involving the encoding (`NegationInteraction`, `NegationCompose`)
and audits the theory's rule set for consistency with the
declaration (Part V). Distribution rules like
`Recip(Mul(a, b)) → Mul(Recip(a), Recip(b))` are not encodings but
genuine algebraic properties; they classify as
`Distribution<Recip, Mul>`.

### Reduction measure

The framework commits to **node count** as the primary reduction
measure for termination.

- **Strict contractions.** `Identity`, `Absorber`, `SelfResult`,
  `InverseCancel`, `InversePair`, `ConstantEval`, `Propagation`.
  Each strictly decreases node count; the library infers this from
  the classification.
- **Structural rearrangements.** `Homomorphism` /
  `HomomorphismWithInv` rewrites preserve node count but decrease
  a secondary measure (the number of top-level non-`Ln` operators).
- **Encoding-interaction rewrites.** `NegationCompose` /
  `NegationInteraction` are classified as measure-preserving
  bridges within the declared encoding. Non-cyclicity is
  structural (the rewritten shape does not contain the encoding's
  form as a subpattern).

Every classification implies a reduction-measure class; authors
neither assert nor override the measure. The `MeasureConsistency`
audit (Part V) verifies each classification's implied measure is
consistent with its `Match → Action` node-count change.

### Confluence

The current rule set is confluent by author construction. The
framework does not check confluence statically.
`NoConflictingRules` catches the most common violation: two rules
with equivalent normalized matches, overlapping scopes, and
different classifications. For semantic confluence we rely on the
CPU-side fuzzer and the overflow counter in the kernel.

---

## Part II: Architecture — four layers

The system splits into four namespaces and four directories with
strict concept boundaries. The backend and theory each have a
generic shell and an EML-specific inner directory, but the layering
is **syntax → rewrite library → backend → theory** with
dependencies flowing rightward only.

```
crates/gpu-search/src/
├── syntax/                         # namespace: syntax::
│   ├── core.cuh                    # Basis-agnostic Kind-options vocabulary
│   │                               # (NullaryKind, UnaryKind, BinaryKind,
│   │                               #  ValueKind, arity/finiteness/
│   │                               #  commutativity tags, index_of_v).
│   ├── eml/                        # namespace: syntax::eml::
│   │   ├── kinds.cuh               # Kind tag structs, Kinds tuple,
│   │   │                           # KindTraits, KindPriority +
│   │   │                           # commutative_needs_swap invariants.
│   │   ├── expr.cuh                # Runtime Expr/Id/Node handles.
│   │   ├── arity.cuh               # rewrite::ArityOf / KindsAllowed
│   │   │                           # specializations.
│   │   └── dispatch.cuh            # visit_expr kind-visitor.
│   └── tt/                         # TT kind universe, sharing parametric Var.
│
├── rewrite/                        # namespace: rewrite::
│   [AST, DSL, normalization, classification, shape extraction,
│    Plan metaprogram, interpreter scaffolds, audits, named errors
│    — basis-agnostic, backend-agnostic; consumes syntax::]
│
├── backend/                        # namespace: backend::
│   └── gpu/                        # namespace: backend::gpu::
│       ├── decision.cuh            # SavedFrameN<N>, DecisionT<SF>.
│       ├── hylo.cuh                # Generic trampoline.
│       ├── konts.cuh               # TreeKont, KontsFor,
│       │                           # CollectKontsFromShapes,
│       │                           # kont_dispatch_impl.
│       ├── lower.cuh               # Generic shape-family lowerer.
│       ├── match_eval.cuh          # Generic matcher / predicate walker.
│       ├── runtime_types.cuh       # Generic SavedFrame/Decision/Frame aliases.
│       ├── backend_bundle.cuh      # Shared Backend associated-type bundle.
│       ├── eml/                    # EML Algs, SupportedShapes, Runtime.
│       └── tt/                     # TT Algs, SupportedShapes, Runtime.
│
├── theory/                         # namespace: theory::
│   ├── eml/                        # EML rules, seeds, domains, audits.
│   └── tt/                         # TT rules, seeds, domains, audits.
│
├── backend/gpu/pool_machine.cuh    # per-thread State + intern helpers
├── rewrite_search_kernel.cuh       # generic search loop
├── rewrite_kernel_config.cuh       # POOL_SIZE / MAX_LEAVES / INTERN_CAP
├── generated_search_basis_{eml,tt}.cuh
│                                   # generated leaf alphabet, combine, Target dispatch
├── build.rs generates search/pilot/frontier/fp64-frontier entrypoint TUs into OUT_DIR
└── kernel_scatter_ep.cu            # kernel entry: radix scatter experiments
```

### Layer responsibilities

**`rewrite::` library** owns the algebra, normalization,
classification, shape extraction, Plan metaprogram, and audit
machinery. It is **backend-agnostic**: no reference to `State*`,
`Decision`, `hylo`, or any GPU-specific machinery appears in
`rewrite::`. Two customization points bridge to concrete backends
without naming them: `BackendRatIntern<StateT>` (theory supplies
`intern_rat`) and `BackendInternFor<StateT>` (theory supplies an
arity-polymorphic `for_op<Op>`). The library is a candidate for
extraction to a standalone crate once a second consumer materializes.

Syntax-layer references (kind tags like `syntax::eml::Rat` as
`input_kinds` / `output_kind` aliases on Compute primitives) are
permitted: "which kinds a primitive consumes" is inherent syntax
information. What is forbidden is function-signature dependence on
specific `ExprT` or `StateT` types — those always flow as deduced
or explicit template parameters so the library stays basis-neutral.
A fully syntax-decoupled library would require per-theory kind
universes and is out of scope.

**`backend::gpu::`** owns the generic GPU runtime: `DecisionT`,
`SavedFrameN`, the `hylo` trampoline, `TreeKont`,
`CollectKontsFromShapes`, and `kont_dispatch_impl`. It consumes
`rewrite::` AST and shape-tag types but names no theory-specific
types.

**`backend::gpu::eml::`** is the thin theory-specific backend layer
that instantiates the generic machinery for EML. It declares the
`Algs` tuple, the `SupportedShapes` whitelist and the
raw CallTree action shapes, derives `Decision` / `SavedFrame`
aliases from `SupportedShapes`, and exposes `EmlBackend`
(an instantiation of `BackendBundle`) and `EmlRuntime`
(semantic-operation interface consumed by the search basis).

**`theory::eml::`** owns the basis declarations:
`EmlTheory::ProgramFor<Op>` for each operator, the
`NegationEncoding` declaration, domain and canonical seed
definitions, theory-side property specializations
(`theory_properties_of<Prim>`, `has_unwrap_rule<Op>`,
`OverflowPolicy` / `BackendRatIntern` / `BackendInternFor`), and
the audit block of `static_assert`s that proves the theory is
internally consistent and covered by the backend.

**`syntax::eml::`** is the syntax layer: pure kind tags
(`Mul`, `Ln`, `Rat`, …), the `Kinds` tuple, `KindPriority` for
semantic child ordering, runtime `Expr` / `Node` / `Id<K>` handles,
the `visit_expr` kind-visitor, and `rewrite::ArityOf<Op>` /
`KindsAllowed<Op>` specializations. Syntax has no rewrite content,
no backend content, no theory content. Theory and backend
`using`-import the tags they need from `syntax::eml::`
(`theory::eml` aliases them via `using syntax::eml::Mul;` at
namespace scope).

**`backend/gpu/pool_machine.cuh`** and the kernel-level files are
runtime primitives. The pool machine exposes `FlatPool<Policy>`,
`intern_unary`, `intern_binary`, `intern_for<Op>`, and `set_overflow`;
generated per-basis `backend/gpu/<basis>/pool.cuh` wrappers provide
`PoolPolicy` and `init_state`. The commutative canonicalization invariant
(I2 below) is realized inside `intern_binary` when the Op's
`is_commutative_v` is true.

### Cross-layer handshakes

The four layers communicate through a small set of compile-time
interfaces:

- `rewrite::ArityOf<Op>` — syntax provides; library consumes for
  arity-polymorphic machinery.
- `rewrite::shapes::*` — library vocabulary for lowering shapes;
  backend whitelists its `SupportedShapes`; `BackendCoversTheory`
  audits coverage.
- `Backend::Lower<ShapeTag>::emit` — `backend::gpu::Lower<Backend, ShapeTag>`
  provides;
  the runtime interpreter invokes.
- `rewrite::CanonicalProgramFor_t<Theory, Op>` — library computes
  from the theory's `ProgramFor<Op>`; all audits and interpreters
  consume through this alias, never through raw `ProgramFor`.
- `rewrite::computes::OverflowPolicy<StateT>` /
  `BackendRatIntern<StateT>` / `rewrite::plan::BackendInternFor<StateT>`
  — theory provides; library primitives and Plan stages consume.

---

## Part III: The rewrite library

### The three ASTs

Three parallel free algebras, each with a library-provided AST,
normalization pass, and concept set.

**Program** — the control/combinator layer (`rewrite/program.cuh`):

```cpp
namespace rewrite {
    template <class... Rs>           struct Seq      {};  // ordered first-match
    template <class Domain, class R> struct Scoped   {};  // applicability filter
    template <class Guard, class R>  struct Guarded  {};  // runtime predicate gate
    template <class M, class A, class Meta = meta::DefaultMeta>
                                     struct Rule     {};
    template <class Op>              struct Terminal {};  // unconditional fallback
}
```

Grammar: `Program ::= Seq(Program*) | Scoped(D, P) | Guarded(G, P) |
Rule(M, A, Meta) | Terminal(Op)`. An operator's rewrite behavior is
one Program.

**Match** — pattern recognition (`rewrite/match.cuh`):

```cpp
namespace rewrite::match {
    template <int N>                    struct Var       {};
    template <class K>                  struct AnyKind   {};
    template <class Seed>               struct Exactly   {};
    template <class K, auto V>          struct RatLit    {};
    template <class Op, class... Ps>    struct Shape     {};
    template <int M, int N>             struct SameId    {};
    template <class Pred>               struct Where     {};
    template <int N, class Pred>        struct Satisfies {};
}
```

The DSL is closed. Arbitrary nesting of `Shape` is allowed.
Linearity on shared `Var<N>` indices is enforced at compile time
during normalization. `Where` and `Satisfies` take predicate types
satisfying `PredicateC` — a typed callback contract, not an opaque
escape.

#### Match: compile-time vs runtime evaluation

| Construct | Evaluated at | Semantics |
| --- | --- | --- |
| `Shape<Op, Ps...>` outer | compile-time | `Op` equals the current operator; arity matches |
| `Shape<_, Ps...>` child positions | compile-time | each `Pi` structurally matches its positional child kind |
| `AnyKind<K>` | compile-time | child's kind-type equals `K` |
| `Var<N>` | compile-time (binding) | unconditional; binds the child Expr into `Bindings[N]` |
| `Exactly<Seed>` | runtime | bound Expr handle equals the seed's declared Expr |
| `RatLit<K, V>` | compile + runtime | compile-time kind equals `K`; runtime pool value equals `V` |
| `SameId<M, N>` | runtime | current Expr handle equals both `Bindings[M]` and `Bindings[N]`; both refs must be sibling `Var` / `Satisfies` binders |
| `Where<Pred>` | compile + runtime | `Pred` is a structural predicate expression over library primitives |
| `Satisfies<N, Pred>` | compile + runtime | same, applied to `Bindings[N]` |

This split drives the handler contracts on the backend side
(`MatchAppliesAt` / `MatchExtractBindings` / `MatchValueCheck`,
specified in Part IV). Compile-time checks run via `if constexpr`
in `InterpretForRuntime`'s Seq walk; rules whose skeleton cannot
match are discarded before code generation and contribute no
runtime cost.

**Expression / Action** — RHS construction (`rewrite/expr.cuh`,
`rewrite/action.cuh`):

```cpp
namespace rewrite::expr {
    template <int N>                   struct Ref       {};  // Nth bound Match var
    template <class Seed>              struct Canonical {};  // declared canonical constant
    template <class Op, class... Args> struct Build     {};  // construct Op(args...)
    template <class Prim, class... Args>
                                       struct Compute   {};
}

namespace rewrite::action {
    template <class E> struct Return    {};  // result is E; no further rewriting
    template <class E> struct Normalize {};  // result is E; re-enter simplifier on it
}
```

`Compute<Prim, Args...>` requires `Prim` to be a member of
`rewrite::computes::*` (the library-provided primitive vocabulary)
or a `Compose<Outer, Inner...>` over them. Authors cannot supply
arbitrary types with an `apply` body.

The expression algebra is reusable across interpreters; the action
wrapper encodes the operational strategy. The split keeps
`expr::` interpretable by interpreters (`InterpretForStatic`) that
do not care about control flow.

### Signature and arity

Arity is a first-class syntactic property. The signature is
minimal: operators and their arities
(`rewrite/signature.cuh` + `syntax/eml/arity.cuh`):

```cpp
namespace rewrite {
    struct nullary_t {};
    struct unary_t   {};
    struct binary_t  {};

    template <class Op> struct ArityOf;
    template <class Op> struct KindsAllowed;

    template <class... Ops>
    struct Signature {
        using ops   = std::tuple<Ops...>;
        using kinds = typename detail::union_of_t<
            typename KindsAllowed<Ops>::type...>;
    };
}
```

`ArityOf<Op>` and `KindsAllowed<Op>` specializations live in
`syntax/eml/arity.cuh`; the `Kinds` tuple in
`syntax/eml/kinds.cuh` is the EML kind universe (`Undef`,
`NegInf`, `PosInf`, `Var`, `Rat`, `Exp`, `Ln`, `Recip`,
`Sub`, `Add`, `Mul`).

Seeds and sorts are intentionally not in the signature. Seeds are
theory-level canonical constants; sorts are not needed for the
current kernel.

### Normalization

`NormalizeRule` canonicalizes Match and Action jointly: `Var`
indices are renumbered to contiguous 0..N-1 in left-to-right
traversal order, preserving shared bindings; `Ref`s in the Action
are renamed to match; validation ensures every `Ref` targets a
bound `Var`.

`NormalizeProgram` flattens nested `Seq`, drops
`Scoped<AnyDomain, P>`, intersects nested scopes
(`Scoped<D1, Scoped<D2, P>>` → `Scoped<Intersect<D1, D2>, P>`),
normalizes every contained Rule, and enforces program invariants
(exactly one `Terminal<Op>`, and it is the last element of the
outermost `Seq`).

```cpp
namespace rewrite {
    template <class Theory, class Op>
    using CanonicalProgramFor_t =
        typename NormalizeProgram<
            typename Theory::template ProgramFor<Op>::type>::type;
}
```

All downstream consumers — classification, audits, both
interpreter scaffolds — read `CanonicalProgramFor_t<Theory, Op>`.
Raw `ProgramFor<Op>` is never consumed directly. The compiler
memoizes the instantiation per translation unit.

NormalizeProgram is idempotent: applying it twice yields the same
type as applying it once. Theory-side `audits.cuh` pins this as a
`static_assert` for every EML op.

### Classification

Classification is library-computed from the normalized
`(Match, Action)` pair (`rewrite/classify.cuh`). Author metadata is
restricted to `name` (trace/debug) and optional `priority` (ordering
hint, semantically neutral). Nothing load-bearing is
author-declared.

#### Classification tag types

```cpp
namespace rewrite::classification {
    struct LeftSide  {};
    struct RightSide {};
    struct Inward    {};
    struct Outward   {};
    struct LeftNested  {};
    struct RightNested {};

    template <class Op, class Side, class Seed>           struct Identity             {};
    template <class Op, class Side, class MatchSeed, class ResultSeed>
                                                          struct Absorber             {};
    template <class Op, class E>                          struct SelfResult           {};
    template <class Op, class Inv, class Side, class Seed>
                                                          struct InverseCancel        {};
    template <class F, class G>                           struct InversePair          {};
    template <class Op, class F>                          struct ConstantEval         {};
    template <class Op, class TriggerKind, class ResultSeed>
                                                          struct Propagation          {};
    template <class Outer, class Inner, class Wrap, class Direction>
                                                          struct Homomorphism         {};
    template <class Outer, class Inner, class Wrap, class Inv>
                                                          struct HomomorphismWithInv  {};
    template <class Outer, class Inner>                   struct Distribution         {};
    template <class Enc, class OuterOp, class Rewrite>    struct NegationInteraction  {};
    template <class Enc, class OuterOp>                   struct NegationCompose      {};
    template <class Op>                                   struct TerminalConstructor  {};
    template <class M, class A>                           struct Rearrangement        {};
}
```

#### Vocabulary

*Core structural:*

| Classification | LHS schema | RHS schema |
| --- | --- | --- |
| `Identity<Op, Side, Seed>` | `Shape<Op, Exactly<Seed>, Var<0>>` (Left) or mirror | `Return<Ref<0>>` |
| `Absorber<Op, Side, MatchSeed, ResultSeed>` | `Shape<Op, Exactly<MatchSeed>, ...>` or mirror | `Return<Canonical<ResultSeed>>` |
| `SelfResult<Op, E>` | `Shape<Op, Var<0>, Var<0>>` | `Return<E>` |
| `InverseCancel<Op, Inv, Seed, Config>` | `Shape<Op, Shape<Inv, Var<0>>, Var<0>>` or mirror | `Return<Canonical<Seed>>` |
| `InversePair<F, G>` | `Shape<F, Shape<G, Var<0>>>` | `Return<Ref<0>>` |
| `ConstantEval<Op, F>` | `Shape<Op, Var<0>, ...>` + kind constraints | `Return<Compute<F, Ref<0>, ...>>` |
| `Propagation<Op, TriggerKind, ResultSeed>` | `Shape<Op, AnyKind<TriggerKind>, ...>` (any position) | `Return<Canonical<ResultSeed>>` |
| `ConstantReturn<Op, ResultSeed>` | `Shape<Op, Var<N>, ...>` (unary or binary, pure Vars) | `Return<Canonical<ResultSeed>>` |
| `BinaryPropagation<Op, LeftTrigger, RightTrigger, ResultSeed>` | `Shape<Op, Trigger_0, Trigger_1>` (triggers are `Exactly<Seed>` or `Satisfies<N, Pred>`) | `Return<Canonical<ResultSeed>>` |
| `UnaryPredicateReturn<Op, Pred, ResultSeed>` | `Shape<Op, Satisfies<N, Pred>>` | `Return<Canonical<ResultSeed>>` |
| `UnaryPredicateIdentity<Op, Pred>` | `Shape<Op, Satisfies<N, Pred>>` | `Return<Ref<N>>` |

*Homomorphism family:*

| Classification | LHS | RHS |
| --- | --- | --- |
| `Homomorphism<Outer, Inner, Wrap, Direction>` | `Shape<Outer, Shape<Wrap, Var<0>>, Shape<Wrap, Var<1>>>` (Inward) | `Normalize<Build<Wrap, Normalize<Build<Inner, Ref<0>, Ref<1>>>>>` |
| `HomomorphismWithInv<Outer, Inner, Wrap, Inv>` | same LHS | `Normalize<Build<Wrap, Normalize<Build<Inner, Ref<0>, Normalize<Build<Inv, Ref<1>>>>>>>` |
| `Distribution<Outer, Inner>` | `Shape<Outer, Shape<Inner, Var<0>, Var<1>>>` | `Normalize<Build<Inner, Normalize<Build<Outer, Ref<0>>>, Normalize<Build<Outer, Ref<1>>>>>` |

*Encoding family* (fires only if the theory declares a
`NegationEncoding`):

| Classification | Recognized pattern |
| --- | --- |
| `NegationInteraction<Enc, OuterOp, Rewrite>` | rules whose Match contains `Enc::form` as a subpattern |
| `NegationCompose<Enc, OuterOp>` | outer op applied to an encoded negation, producing a non-encoded result |

*Terminal and fallback:*

| Classification | Meaning |
| --- | --- |
| `TerminalConstructor<Op>` | `Terminal<Op>` — unconditional intern |
| `Rearrangement<NormalizedMatch, NormalizedAction>` | valid rewrite not fitting a named role; library still normalizes, conflict-checks, and lowers the rule |

`Rearrangement` is the principled catch-all. It is **not** an
escape hatch: the library has full structural access to the rule
and can verify everything except its algebraic role. The goal is
to minimize `Rearrangement`s; every rule in the current EML theory
classifies to a named category, with the exception noted under
"Sub rule coverage" below.

#### Dispatch

`ClassifyRule<Theory, R>` is implemented as a lazy
`first_with_type<Probe, Fallback>` chain in
`rewrite/classify.cuh`. The probe order is most-specific-first:
deeper structural patterns (`InverseCancel`, `InversePair`,
`HomomorphismWithInv`) come before their simpler counterparts;
theory-parameterized classifications precede the generic
fallback. Classifier predicates are mutually exclusive, so the
chain is functionally equivalent to an `if constexpr` ladder.

Adding a category that overlaps an existing one requires inserting
the probe at the correct position in the chain.

#### `ConstantReturn` non-linearity gate

The `classify_constant_return` binary probe matches
`Shape<Op, Var<N0>, Var<N1>> → Return<Canonical<ResultSeed>>` under
a `requires (N0 != N1)` clause. The gate ensures the non-linear
`Shape<Op, Var<N>, Var<N>> → Return<Canonical<Seed>>` form — which
is `SelfResult<Op, Canonical<Seed>>` — is not silently absorbed as
`ConstantReturn` if a refactor later reorders the probe chain so
that `ConstantReturn` sits above `SelfResult`. Without the gate,
such a reorder would shift the classification of `sub_self` and
similar self-collision rules and quietly invalidate their
classification pins.

#### Classification under scope

Classification captures the algebraic role of `(Match, Action)`;
it does not fold in the `Scoped<D, ...>` wrapper. A rule like
`Scoped<FiniteDomain, Rule<Shape<Mul, Exactly<Zero>, Var<0>>, Return<Canonical<Zero>>, ...>>`
classifies as `Absorber<Mul, LeftSide, CanonRatZero, CanonRatZero>`.
The scope is tracked separately via `ScopeOf<Program, Rule>`
(`rewrite/scope.cuh`), which walks from the program root to the
rule leaf, intersecting every enclosing `Scoped<D, ...>`.

Audits consult classification and scope jointly:

- `NoConflictingRules` compares classifications *and* requires the
  scopes to overlap (`Overlaps_v<S1, S2>`).
- `CommutativeMonoid<Theory, Op>` requires both sides of an
  Identity classification to be present regardless of their scope.
  The natural reading is "this operator is a commutative monoid on
  whatever domain the identities are scoped to." A stricter
  `UnconditionalCommutativeMonoid<Theory, Op>` exists for callers
  that need the total-domain guarantee; EML's Mul and Add identity
  rules both satisfy the stricter form.
- `AbelianGroup<Theory, Op>` similarly requires either an
  `InverseCancel` classification or a declared
  `NegationEncoding`; scope is reported but not required to match
  the identity's scope.

#### Commutative match canonicalization

Commutative operators canonicalize their children's order at
intern time by kind-level priority
(`Undef`/`NegInf`/`PosInf` < `Rat` < `Var*` < compound ops).
Rules are written in canonical form only; a single
`Shape<Mul, Exactly<One>, Var<0>>` covers both `Mul(1, x)` and
`Mul(x, 1)` because both canonicalize to the same interned node.

Non-commutative operators (`Sub`, `Recip`, `Exp`, `Ln`) do not
canonicalize child order; their rules preserve the natural
argument positions.

### Scope algebra

Domains are compile-time predicates over arity + child-kind tuples
(`rewrite/domain.cuh`). Every domain satisfies `DomainC`:

```cpp
namespace rewrite {

template <class D>
concept DomainC = requires {
    typename D::tag;  // unique identity; used for equality in Intersect
} && requires {
    { D::template covers<unary_t, std::tuple<int>> }
        -> std::convertible_to<bool>;
};

namespace domain {
    struct AnyDomain {
        using tag = AnyDomain;
        template <class Arity, class Kinds> static constexpr bool covers = true;
    };

    struct NeverDomain {
        using tag = NeverDomain;
        template <class Arity, class Kinds> static constexpr bool covers = false;
    };

    template <class D1, class D2>
    struct Conjunction {
        using tag = Conjunction;
        template <class Arity, class Kinds>
        static constexpr bool covers =
            D1::template covers<Arity, Kinds>
         && D2::template covers<Arity, Kinds>;
    };
}

}
```

`Intersect<D1, D2>` is a library trait. It has library-level
defaults handling `AnyDomain` / `NeverDomain` / reflexivity;
theories specialize it for domain pairs known to be disjoint or
otherwise simplifiable. Pairs the theory does not specialize fall
through to `Conjunction<D1, D2>` — conservative, overlap-preserving.

**Emptiness and overlap.** The single mechanism theories use to
declare disjointness is specializing `Intersect<D1, D2>` to
produce `NeverDomain`. From that, the library derives:

```cpp
namespace rewrite::domain {
    template <class D>
    inline constexpr bool is_empty_v = std::is_same_v<D, NeverDomain>;

    template <class S1, class S2>
    inline constexpr bool Overlaps_v = !is_empty_v<Intersect_t<S1, S2>>;
}
```

`NormalizeProgram` drops any `Scoped<D, P>` with `is_empty_v<D>`
true; `NoConflictingRules` uses `Overlaps_v<S1, S2>`.

### Scope extraction from Programs

`ScopeOf_t<Program, Rule>` (`rewrite/scope.cuh`) walks a canonical
program from its root to a specific Rule leaf, accumulating scopes
via `Intersect`. The walk returns `NeverDomain` if the target is
not found on any path.

`ScopeOf_t<CanonicalProgramFor_t<Theory, Op>, R>` is the canonical
scope of a rule; audits consult it when computing overlap.
`CollectShapeOrigins_t<Theory, Sig>` walks every rule in every
operator's canonical program, producing `ShapeOrigin<Op, Rule, Shape>`
triples for `BackendCoversTheory` to consume.

### Concepts

Beyond `DomainC`, the library's concept set
(`rewrite/concepts.cuh`):

```cpp
namespace rewrite {

template <class M>
concept MatchC =
    detail::is_var_v<M> || detail::is_any_kind_v<M> ||
    detail::is_exactly_v<M> || detail::is_rat_lit_v<M> ||
    detail::is_shape_v<M> || detail::is_same_id_v<M> ||
    detail::is_where_v<M> || detail::is_satisfies_v<M>;

template <class A>
concept ActionC = (detail::is_return_v<A> || detail::is_normalize_v<A>)
               && detail::is_valid_expr_v<typename detail::inner_of_action<A>::type>;

template <class P>
concept PredicateC =
    detail::is_library_predicate_v<P>
    || (detail::is_predicate_combinator_v<P>
        && detail::predicate_args_satisfy_v<P>);

template <class F>
concept ComputeC =
    detail::is_library_primitive_v<F>
    || (detail::is_compose_v<F> && detail::compose_types_match_v<F>);

template <class Sig>
concept SignatureC = requires {
    typename Sig::ops;    // std::tuple<Op...>
    typename Sig::kinds;  // std::tuple<Kind...> — union of per-op KindsAllowed
} && detail::every_op_has_arity_v<typename Sig::ops>
  && detail::every_op_has_kinds_v<typename Sig::ops>;

template <class R>
concept RuleC = requires {
    typename R::match;
    typename R::action;
    typename R::meta;
} && MatchC<typename R::match>
   && ActionC<typename R::action>
   && detail::all_refs_bound_v<typename R::action, typename R::match>;

template <class P>
concept ProgramC = detail::is_well_formed_program_v<P>;
// Well-formed: every leaf satisfies RuleC or TerminalC; every Scoped's
// domain satisfies DomainC; the outermost Seq ends with exactly one
// Terminal<Op>.

template <class T>
concept TheoryC = /* has Sig satisfying SignatureC + ProgramFor<Op>
                     for every Op ∈ Sig::ops */;

}
```

These concepts are the public contract; the `detail::` traits are
the implementation. Each concept has a corresponding audit in
Part V that produces a named error type on violation.

### Shape tags

Lowering shapes are the vocabulary the backend consumes
(`rewrite/shape.cuh`):

```cpp
namespace rewrite::shapes {
    struct PureReturn {};                               // Return<Ref<N>> or Return<Canonical<S>>
    template <class F>          struct ReturnCompute{}; // Return<Compute<F, flat-args>>
    template <class Op>         struct TailInto     {}; // Normalize<Build<Op, flat-args>>
    template <class Plan>       struct CallTree     {}; // CPS-transformed tree
}
```

`CallChain<OpChain...>` was part of the initial vocabulary but no
EML rule ever classified to it — `CallTree` with zero saved frames
is strictly more general. It has been deleted from the library
(shape, lower, konts); restore if a future theory needs linear
Normalize-chains as a distinct shape.

#### Terminal placement invariant

The `Terminal<Op>` element in every `ProgramFor<Op>` MUST sit at
the outermost `Seq`, not inside any `Scoped<D, ...>` or
`Guarded<G, ...>` wrapper. The reason is structural:
`NormalizeProgram` folds `Scoped<D1, Scoped<D2, ...>>` through
`Intersect<D1, D2>` and drops `Scoped<NeverDomain, ...>` to
`Seq<>`. A `Terminal` nested in such a scope would silently
disappear when the scope reduces to empty.

The `program_well_formed_v<P>` predicate — consumed by
`ProgramC<P>` and by `CanonicalProgramFor_t`'s internal
`static_assert` — enforces this: a malformed placement surfaces
`errors::TerminalNotLast<Op, Program>` at the theory's concept-check
or canonical-form site.

`ShapeOf<NormalizedAction>` maps a normalized action to a shape
tag via structural pattern dispatch. `CallTree<Plan>` covers
actions with multiple Normalize levels; `Plan` is a CPS-transformed
type-level sequence of stages.

`CollectShapeOrigins_t<Theory, Sig>` walks every rule in every
operator's canonical program, producing `ShapeOrigin<Op, Rule, Shape>`
triples. `CollectShapes_t` is the deduplicated shape projection. The
backend's `SupportedShapes` must cover `CollectShapes_t`;
`BackendCoversTheory` (Part V) enforces this with per-origin
diagnostics.

### The two interpreter scaffolds

The library ships two catamorphism scaffolds over the Program AST.

**`InterpretForRuntime`** (`rewrite/interpret_runtime.cuh`) is the
Decision-emitting catamorphism. It drives the kernel's runtime
rewriting. Backends provide handlers for matching
(`MatchAppliesAt`, `MatchExtractBindings`, `MatchValueCheck`) and
lowering (`Backend::Lower<ShapeTag>`); the scaffold walks
`CanonicalProgramFor_t<Theory, Op>`, invokes handlers per rule,
and emits a `Decision` for the first-fired rule (or signals the
caller should fall through to the backend's `TerminalEmit<Op>`).

**`InterpretForStatic`** (`rewrite/interpret_static.cuh`) is the
string/data-producing catamorphism. Backends provide a Renderer
with `render_rule` / `render_terminal` / `render_scoped_open/close`
/ `render_guarded_open/close` / `render_seq_open/close/sep`
methods. The scaffold walks the same AST but consumes only
structural data — no `State*`, no `Expr`, no `Decision`.

Four concrete renderers ship in `rewrite/renderers.cuh`:

- `RuleNameDumper` — emits one line per rule tag. Proves the
  scaffold walks the full AST.
- `ClassificationReport` — emits
  `<rule_name> -> <classification_tag>` per rule. Shows the
  classifier's decision per rule.
- `MeasureReport` — emits
  `<rule_name>  class=<MeasureClass> match=<N> action=<M> delta=<±K>`
  per rule. Uses `ExpectedMeasureClass_t` + the `match_nodes` /
  `action_nodes` traits from audits.cuh. When `MeasureConsistency`
  fails, this report names exactly which rule(s) have the
  unexpected node-count delta.
- `CostReport` — emits `<rule_name>  shape=<ShapeTag> cost=<N>`
  per rule. Cost weights: `PureReturn` = 0, `ReturnCompute` = 1,
  `TailInto<Op>` = 2, `CallTree<Plan>` = 2 + (#stages). Useful for
  the CPU-side planner when choosing between candidate rewrites.

All four renderers are exercised by `theory/common/standard_audits.cuh`, which
instantiates the scaffold on `EmlTheory::ProgramFor<Mul>` and
asserts the returned type is `std::string`. Additional interpreters
(egglog generator, docs emitter) are additive files consuming the
same scaffold — `ClassificationReport` and `MeasureReport` serve
as templates.

### Structural construction surface

With the DSL closed over primitive vocabularies, the remaining
places where authors supply names (not bodies) are structural
choices the library verifies:

| Construct | What authors choose | What the library verifies |
| --- | --- | --- |
| `Build<Op, Args...>` | Op + child expressions | Arity matches, child kinds legal for Op |
| `Compute<Prim, Args...>` | One of `computes::*` (or `Compose` over them) | `Prim` is library-provided; input kinds match |
| `Where<Pred>` / `Satisfies<N, Pred>` | Structural predicate expression over `predicates::*` | `Pred` is library-provided (or a combinator over library predicates); bound-var kinds match predicate inputs |
| `Lower<Shape>` (library-owned) | — | Every shape in `CollectShapes_t` has a `Lower` specialization |

The remaining irreducible trust surface is:

- **`intern_for<Op>`** correctness — named invariants I1–I3,
  CI-property-tested.
- **`ArityOf<Op>` / `KindsAllowed<Op>`** specializations
  (one line per operator).
- **`NegationEncoding`** declaration (one line per theory,
  consistency-audited).
- **Library primitives** (`computes::*`, `predicates::*`) —
  library-owned, verified once per primitive.

Each trust point is library-owned or one-line-per-theory, and
each has a named audit.

### Compute: primitive vocabulary

`Compute<Prim, Args...>` takes a library-provided primitive or a
`Compose` over them (`rewrite/computes.cuh`). There is no
author-supplied `apply` body.

```cpp
namespace rewrite::computes {

template <class Rat>
struct RatAdd_ {
    using rat_kind     = Rat;
    using input_kinds  = std::tuple<Rat, Rat>;
    using output_kind  = Rat;
    using inverse_prim = RatNeg_<Rat>;          // consumed by InverseOf audit
    template <class StateT, class ExprT>
    [[nodiscard]] __device__ static ExprT apply(StateT* s, ExprT a, ExprT b);
};
// RatSub_<Rat>, RatMul_<Rat>, RatNeg_<Rat> follow the same pattern.
// Every call site spells the instantiation explicitly — there are
// no unparameterized aliases. `library_primitives` keys on
// EML-Rat instantiations as a canonical representative for the
// library-eager property audit; each theory validates its own
// Rat instantiations redundantly via `ComputePrimitiveConsistent_v`
// in `theory/xxx/compute_properties.cuh`.

template <class Outer, class... Inners> struct Compose {};

}
```

Each theory's TheoryTraits exposes `using Rat = syntax::xxx::Rat`,
and the shared rule templates instantiate the primitive against the
theory's Rat: `act::Compute<comp::RatMul_<typename T::Rat>, …>`. The
`inverse_prim` member alias on each primitive is how
`property_well_formed<Prim, InverseOf<Other>>` verifies the inverse
relationship — `is_same_v<Other, typename Prim::inverse_prim>` —
instead of a library_primitives tuple-membership test. This keeps the
audit Rat-polymorphic by construction: a TT rule using
`RatAdd_<syntax::tt::Rat>` refers to its own `RatNeg_<syntax::tt::Rat>`,
and no cross-Rat lookup can silently drift.

The four primitives are implemented in
`rewrite/computes.cuh::detail::library_primitives`; adding a
primitive to that tuple automatically routes it through
`is_library_primitive_v`, the property well-formedness fold, and
the Rust test-coverage manifest in `tests/compute_primitives.rs`.

Each primitive declares a tuple of algebraic properties
(`properties_of<Prim>`). The library ships:

- `CommutativeIn<I, J>` — argument positions I, J may be swapped.
- `IdentityOn<Seed>` — full (two-sided) identity.
- `RightIdentityOn<Seed>` — one-sided identity; requires binary
  primitive.
- `AbsorberOn<Seed>` — two-sided absorber.
- `InverseOf<OtherPrim>` — `Prim(x, OtherPrim(x))` = identity.
- `Involution` — `Prim(Prim(x)) = x` (unary).

Theory-independent properties (Commutativity, Involution,
InverseOf) are declared in `rewrite/computes.cuh::properties_of`.
Theory-chosen seeds (IdentityOn / AbsorberOn / RightIdentityOn)
live in `theory/eml/compute_properties.cuh::theory_properties_of`
and concatenate with library properties via `all_properties_of_t`.

The `ComputePrimitiveConsistent<Prim>` audit verifies every
declared property is structurally well-formed against the
primitive's `input_kinds` / `output_kind`: `CommutativeIn<I, J>`
requires `I < arity && J < arity && kinds[I] == kinds[J]`;
`IdentityOn<Seed>` requires `Seed::kind == output_kind`; etc.
Failure surfaces
`errors::ComputePrimitiveMalformed<Prim, Property>` in the compile
trace.

Runtime semantic verification over a bounded rational domain
lives in `tests/compute_primitives.rs` (enumerates
|num|, |denom| ≤ 64 against the Rust reference implementation).

#### Backend bridges for Compute

Compute primitives need an Expr to return on overflow and a way to
intern freshly-computed values. Two customization points:

```cpp
namespace rewrite::computes {

template <class State>
struct OverflowPolicy {
    // Primary template unspecialized; theories opt in.
};

template <class StateT>
struct BackendRatIntern {
    static_assert(sizeof(StateT) == 0,
                  "Theory must specialize rewrite::computes::BackendRatIntern");
};

template <class StateT>
[[nodiscard]] __device__ auto rat_arith_result(StateT* s, int v)
    -> decltype(BackendRatIntern<StateT>::intern_rat(s, static_cast<int8_t>(v)))
{
    if (v < -128 || v > 127) [[unlikely]] {
        s->overflow = true;
        return OverflowPolicy<StateT>::undef_expr();
    }
    return BackendRatIntern<StateT>::intern_rat(s, static_cast<int8_t>(v));
}

}
```

EML specializes both in `theory/eml/compute_properties.cuh`:
`OverflowPolicy<backend::gpu::State>::undef_expr()` returns
`theory::eml::CanonUndef::expr()`;
`BackendRatIntern<backend::gpu::State>::intern_rat(s, v)` interns
a Rat node through the pool.

### Predicates: primitive vocabulary

`Where<Pred>` and `Satisfies<N, Pred>` take a structural predicate
expression over library primitives (`rewrite/predicates.cuh`).

```cpp
namespace rewrite::predicates {

template <class K>            struct KindEquals  {};
struct IsFinite   {};
struct IsInfinite {};
struct IsUndef    {};
struct IsRat      {};

template <auto V>             struct RatEqualsLit {};
template <auto Lo, auto Hi>   struct RatInRange   {};
struct RatPositive  {};
struct RatNegative  {};
struct RatZero      {};
struct RatNonZero   {};

struct RatEq   {};
struct RatLess {};

template <class P1, class P2> struct And {};
template <class P1, class P2> struct Or  {};
template <class P>            struct Not {};
template <class... Ps>        struct All {};
template <class... Ps>        struct Any {};

}
```

The library's match evaluator interprets each primitive — a small
switch over the predicate's tag type, no user callbacks involved.
Adding a new predicate is a library change, scoped and audited.

### Plan metaprogram

`CallTree<Plan>` encodes a tree-structured action's lowering. The
library defines Plan element types and resolvers in
`rewrite/plan.cuh`; the backend runs a metaprogram on raw action
trees to produce canonical Plans.

#### Placeholder grammar

Plan element types separate binding-time and continuation-time
references via two distinct placeholder kinds:

```cpp
namespace rewrite::plan {

template <size_t N> struct Slot {};        // Bindings[N] at CALL-site resolution
template <size_t I> struct SavedRef {};    // SavedFrame.slots[I] at continuation-fire time
struct Result {};                          // Expr the inner call's DONE delivered
template <class... Elems> struct BuildArgs {};

}
```

Disjoint placeholder sets keep the resolver library type-safe:
`resolve_head` never sees `SavedRef` or a raw `Result` outside the
forwarded-head case; `resolve_barg` never sees `Slot`.

#### Plan structure

```cpp
namespace rewrite::plan {

template <class Alg, class HeadExpr, class Saved, class BuildOp,
          class BArgs, class CarrySaved = std::tuple<>>
struct Stage;

template <class Alg, class HeadExpr, class Saved>
struct Tail;

template <class... Elems> struct Seq {};

struct Identity {};  // BuildOp sentinel — combine forwards SavedRef<0> raw
                     // rather than interning a fresh Op node.

}
```

A Stage has six parameters:

- `Alg` — operator whose Alg the stage calls (value-level index via
  `backend::gpu::eml::alg_index_v<Alg>`).
- `HeadExpr` — the expression to normalize (read from `Bindings` at
  CALL-site, or `Result` to forward the previous stage's combined
  value).
- `Saved` — tuple of `Slot<N>` placeholders copied into the
  `SavedFrame` at CALL time.
- `BuildOp` — operator to `Build` when the continuation fires. A
  sentinel `plan::Identity` signals "forward SavedRef<0> raw
  without interning" (used by `PlanRecipMul` to avoid triggering
  `recip_recip`).
- `BArgs` — `BuildArgs<...>` with each positional argument resolved
  via `SavedRef<I>`, `Canonical<S>`, or `Result`.
- `CarrySaved` — tuple of placeholders populated into the *next*
  frame (not the current one). Default is empty; used by
  `PlanRecipMul` to thread `r_a` across the second Recip stage.

#### Resolver library

Stage methods (`prepare_head`, `prepare_saved`, `carry`, `combine`)
have generic implementations on the primary template, backed by
three structural resolvers (`resolve_head<E>`, `resolve_barg<A>`,
`fill_saved<Saved>`). The resolver library is ~80 lines of
`if constexpr` template code; NVCC inlines per instantiation, so
emitted PTX matches hand-written lowering.

#### `derive::build_to_plan` metaprogram

`backend/gpu/eml/supported_shapes.cuh::derive::build_to_plan<Build>`
converts a raw `expr::Build<...>` action tree into a canonical
`plan::Seq<Stage..., Tail>` type. Algorithm:

- **Base case (all args flat):** single `Tail<AlgFor<Op>, Head, ()>`.
- **Single non-flat arg at position K:** recurse on the non-flat
  arg, splice in a `Stage` that saves the flat args and posts
  `BuildOp=Op` with `Result` at position K.
- **Two non-flat args, both unary `Build<UnaryOp, FlatArg>` with
  flat inner args:** emit the 3-entry `Identity + CarrySaved` form
  (`recursive_two_unary`). The first stage uses
  `BuildOp=plan::Identity` and forwards the flat arg of the second
  unary call raw; `CarrySaved=<Result>` populates the next frame's
  slot with `r_inner1`. The second stage then builds
  `OuterOp(SavedRef<0>=r_inner1, Result=r_inner2)`.
- **Two non-flat args, right side is two-level-unary** (A0 =
  `Build<op1, flat>`, A1 = `Build<op2_outer, Build<op2_inner, flat>>`):
  emit the 4-entry `recursive_two_right_deep` form. Inserts an
  extra stage between s1 (op2_inner) and the Tail for op2_outer's
  dispatch, with `r_op1(flat)` carried via `SavedRef<0>` through
  both middle stages. Verified by the `SyntheticRightDeep`
  `static_assert` in `supported_shapes.cuh`.
- **Two non-flat args, left side is two-level-unary:** mirror of
  the above (`recursive_two_left_deep`). Verified by
  `SyntheticLeftDeep`.
- **Two non-flat args, both sides deep, or deeper than two-level
  unary:** routes to `errors::UnsupportedPlanShape<Build>` via the
  `recursive_two_unsupported` fallback. The error template is
  instantiated only when a downstream `canonical_plan` /
  `Backend::Lower<ShapeTag>` site consumes the type — that use point fires
  the `static_assert(sizeof(Build) == 0)` inside the error
  template. Hand-write a `canonical_plan<MyBuild>` specialization
  to bypass. Verified by the `SyntheticBothDeep` assertion, which
  confirms the routing without consuming the error type.

Current raw action trees and their derived plans are pinned by
`static_assert`s in `supported_shapes.cuh`, so any regression in
the metaprogram fails at compile time with the offending `Raw*`
named in the trace.

#### Plan canonicalization for deduplication

Two Plans with the same structural shape — up to variable
renaming — canonicalize to identical types and share a
`CallTree<Plan>` shape tag (and hence a `TreeKont<Stage, Rest>`
index). `Slot<N>` indices are assigned by the order Refs appear in
the action (left-to-right traversal); `SavedRef<I>` by position in
the Saved tuple.

#### Example: `sub_ln_ln`

The action
`Normalize<Build<Ln, Normalize<Build<Mul, Ref<0>, Normalize<Build<Recip, Ref<1>>>>>>>`
derives to:

```
plan::Seq<
    plan::Stage<AlgRecip, Slot<1>,
                std::tuple<Slot<0>>,
                Mul,
                BuildArgs<SavedRef<0>, Result>>,
    plan::Stage<AlgMul,   Result,
                std::tuple<>,
                Ln,
                BuildArgs<Result>>,
    plan::Tail<AlgLn,     Result,
                std::tuple<>>
>
```

### `max_saved_slots_v` and `SavedFrame` sizing

The library computes the SavedFrame size from the theory's
CallTree plans:

```cpp
namespace rewrite {
template <class SupportedShapes>
inline constexpr size_t max_saved_slots_v = /* ... */;
}
```

For EML, `max_saved_slots_v` evaluates to 1 (both `Saved` and
`CarrySaved` tuples are size 1 in the deepest plan). The
EML-specific `kMaxSavedSlots` alias in
`backend/gpu/eml/rewrite_logic.cuh` pins
`backend::gpu::SavedFrameN<N>` to this concrete size. The
theory's `audits.cuh` cross-checks with a `static_assert` that
`kMaxSavedSlots == rewrite::max_saved_slots_v<SupportedShapes>`.

`max_plan_stages_v<SupportedShapes>` is a separate aggregator the
theory uses to bound `HYLO_STACK_SIZE`.

### `ChildExprs` and `Bindings`

Two aggregate types connect the trampoline, matcher, and lower:

```cpp
namespace rewrite {

template <class... ChildKinds>
struct ChildExprs {
    Expr values[sizeof...(ChildKinds)];
    __device__ Expr& operator[](size_t i);
};

template <size_t N>
struct Bindings {
    Expr values[N];
    __device__ Expr& operator[](size_t i);
};

template <class M>
inline constexpr size_t bound_var_count_v = /* ... */;

}
```

`ChildExprs` is populated by the alg-dispatch bridge before
calling `InterpretForRuntime`. `Bindings` is produced by
`MatchExtractBindings` and consumed by `MatchValueCheck` and
`Lower::emit`.

---

## Part IV: The GPU backend

The backend splits into a generic layer (`backend::gpu::`) hosting
runtime primitives and library-parameterized templates, and an
EML-specific layer (`backend::gpu::eml::`) hosting every type that
names a `theory::eml::*` or `syntax::eml::*` symbol.

### Runtime primitives (generic)

`backend/gpu/decision.cuh`:

```cpp
namespace backend::gpu {

template <size_t N>
struct SavedFrameN {
    syntax::eml::Expr slots[N];
};

template <class SavedFrame>
struct DecisionT {
    enum Kind : uint8_t { DONE, TAIL, CALL };
    Kind               kind;
    uint8_t            alg;
    uint8_t            cont;
    bool               prebuilt;   // val is a pre-built Op node; decode children
    syntax::eml::Expr  val;
    syntax::eml::Expr  arg2;
    SavedFrame         frame;
};

}
```

The `prebuilt` bit distinguishes two conventions:

- **Operands form** — `(val, arg2)` are the two operands; the alg
  handler dispatches on their kinds. Used by `TAIL` and by the
  initial `hylo` entry.
- **Prebuilt form** — `val` is an Op expression already interned in
  the pool; the alg handler decodes its children. Used by
  `TreeKont::handle` when chaining stages, because the combine step
  interned a Build node.

`SavedFrameN<kMaxSavedSlots>` and `DecisionT<SavedFrame>` are
pinned to concrete aliases by the EML layer (`Decision`,
`SavedFrame`, `Frame`).

### `hylo` trampoline (generic)

`backend/gpu/hylo.cuh` implements the trampoline as a template
over `(Decision, Frame, AlgDispatch, KontDispatch)`:

```cpp
template <class Decision, class Frame, class AlgDispatch, class KontDispatch>
__noinline__ __device__
syntax::eml::Expr hylo_run(State* s, uint8_t initial_alg,
                           syntax::eml::Expr a, syntax::eml::Expr b = {}) {
    Frame conts[HYLO_STACK_SIZE];
    int sp = 0;
    Decision d = AlgDispatch::run(s, initial_alg, a, b, /*prebuilt=*/false);
    for (;;) {
        switch (d.kind) {
            case Decision::TAIL:
                d = AlgDispatch::run(s, d.alg, d.val, d.arg2, d.prebuilt);
                break;
            case Decision::CALL:
                if (sp >= HYLO_STACK_SIZE) [[unlikely]]
                    return set_overflow(s, OverflowReason::HyloStack);
                conts[sp++] = {d.cont, d.frame};
                d = AlgDispatch::run(s, d.alg, d.val, d.arg2, d.prebuilt);
                break;
            case Decision::DONE:
                if (sp == 0) return d.val;
                Frame f = conts[--sp];
                d = KontDispatch::run(s, f.kont_index, d.val, f.saved);
                break;
        }
    }
}
```

### Synthesized continuations (generic)

`backend/gpu/konts.cuh` defines:

```cpp
template <class Stage, class Rest> struct TreeKont {
    template <class Decision, class SF, class KontsTuple>
    [[nodiscard]] __device__ static Decision
    handle(State* s, syntax::eml::Expr result, const SF& frame) {
        syntax::eml::Expr combined =
            Stage::template combine<State, syntax::eml::Expr, SF>(s, result, frame);
        constexpr bool combined_pre_built =
            rewrite::plan::stage_combines_to_prebuilt_v<Stage>;

        if constexpr (rewrite::plan::detail::plan_is_empty_v<Rest>) {
            // Terminal stage: DONE(combined).
        } else {
            using Next = rewrite::plan::detail::plan_head_t<Rest>;
            if constexpr (detail::is_tail_v<Next>) {
                // TAIL into Next's alg.
            } else {
                // CALL with TreeKont<Next, NextRest>; carry forward state.
            }
        }
    }
};
```

`stage_combines_to_prebuilt_v<Stage>` is false when the stage's
`BuildOp` is `plan::Identity` (combine forwards raw); true
otherwise (combine interned a fresh node). The prebuilt bit
threads through the CALL and lets the next alg's `AlgEntry`
decide whether to decode children or dispatch on operand kinds.

`KontsFor<ShapeTag>` yields `std::tuple<>` for flat shapes
(`PureReturn`, `ReturnCompute`, `TailInto`) and one
`TreeKont<Stage_i, Rest_i>` per Stage in `CallTree<Plan>`.
`CollectKontsFromShapes<SupportedShapes>` concatenates and
deduplicates the resulting tuples.

`kont_dispatch_impl<0, KontsTuple, Decision, SavedFrame>::run` is a
recursive `if constexpr` chain NVCC compiles to a jump table. The
final `__builtin_unreachable` is guarded by construction: every
emitted `idx` is `index_of_v<K, KontsTuple>`, which is in range.

### EML-specific layer (`backend::gpu::eml::`)

**Alg-tag registry** (`alg.cuh`):

```cpp
struct AlgMul {}; struct AlgSub {}; struct AlgAdd {};
struct AlgLn {}; struct AlgExp {}; struct AlgRecip {};

using Algs = std::tuple<AlgMul, AlgSub, AlgAdd, AlgLn, AlgExp, AlgRecip>;

template <class AlgTag>
inline constexpr uint8_t alg_index_v = detail::index_of<AlgTag, Algs>::value;

template <class Op> using alg_tag_for = /* std::conditional_t chain */;
```

**Concrete runtime types** (`rewrite_logic.cuh`):

```cpp
constexpr size_t kMaxSavedSlots =
    rewrite::max_saved_slots_v<SupportedShapes>;

using SavedFrame = backend::gpu::SavedFrameN<kMaxSavedSlots>;
using Decision   = backend::gpu::DecisionT<SavedFrame>;

struct Frame { uint8_t kont_index; SavedFrame saved; };

__device__ Decision done(syntax::eml::Expr v);
template <class Alg> __device__ Decision tail(syntax::eml::Expr x,
                                              syntax::eml::Expr y = {});
```

The `kMaxSavedSlots` constant is derived from the library
aggregator, so adding or removing a CallTree plan automatically
adjusts the saved-frame size.

**`SupportedShapes` registry** (`supported_shapes.cuh`):

```cpp
using SupportedShapes = std::tuple<
    rewrite::shapes::PureReturn,

    rewrite::shapes::ReturnCompute<rewrite::computes::RatAdd_<syntax::eml::Rat>>,
    rewrite::shapes::ReturnCompute<rewrite::computes::RatSub_<syntax::eml::Rat>>,
    rewrite::shapes::ReturnCompute<rewrite::computes::RatMul_<syntax::eml::Rat>>,
    rewrite::shapes::ReturnCompute<rewrite::computes::RatNeg_<syntax::eml::Rat>>,

    rewrite::shapes::TailInto<syntax::eml::Mul>,
    rewrite::shapes::TailInto<syntax::eml::Sub>,
    rewrite::shapes::TailInto<syntax::eml::Add>,
    rewrite::shapes::TailInto<syntax::eml::Ln>,
    rewrite::shapes::TailInto<syntax::eml::Exp>,
    rewrite::shapes::TailInto<syntax::eml::Recip>,

    rewrite::shapes::CallTree<derive::build_to_plan<RawSubLnLn>::type>,
    rewrite::shapes::CallTree<derive::build_to_plan<RawAddLnLn>::type>,
    rewrite::shapes::CallTree<derive::build_to_plan<RawRecipMul>::type>,
    rewrite::shapes::CallTree<derive::build_to_plan<RawSubZeroLn>::type>,
    rewrite::shapes::CallTree<derive::build_to_plan<RawSubSubZeroYC>::type>
>;

using AllKonts =
    typename backend::gpu::CollectKontsFromShapes<SupportedShapes>::type;
```

`canonical_plan<RawShape>` specializations (declared in
`namespace rewrite`) route every raw action tree through
`derive::build_to_plan`; the hand-specialized form that existed
earlier has been retired in favor of the uniform derivation.

The `recursive_two_right_deep` and `recursive_two_left_deep`
branches of `derive::build_to_plan` each carry a
`static_assert(!rewrite::plan::has_unwrap_rule<op_outer>::value)`
guard on the outer operator of the deep side. If the guarded op
declared `has_unwrap_rule`, pre-building its node in a Stage's
`combine` and then dispatching `AlgFor<op_outer>` with
`prebuilt == true` would fire the unwrap path (see `AlgEntry<Op>`
above) and strip a level. The localized guard gives a synthesis-
site diagnostic; theory-wide enforcement is the
`UnwrapRulePlanSafety<SupportedShapes>` audit.

**`Lower<Backend, ShapeTag>` specializations** (`backend/gpu/lower.cuh`):
generic lowerers for `PureReturn`, `ReturnCompute`, `TailInto`, and
`CallTree`, emitting a `Decision` via DONE, TAIL, or CALL-with-Kont.
`Lower<CallTree<Plan>>` resolves the head and saved frame for the
first stage via `resolve_head` / `fill_saved` and emits a `CALL` with
the synthesized `TreeKont<HeadStage, Rest>`.

**`MatchAppliesAt` / `MatchExtractBindings` / `MatchValueCheck`**
(`backend/gpu/match_eval.cuh`): the pool-walking matcher machinery.
`MatchExtractBindings` is compile-time-resolved; depth is bounded
by the Match's structural depth.

**`AlgEntry<Op>`** (`handlers.cuh`): unified binary/unary entry
parameterized on `rewrite::ArityOf<Op>`. Accepts the `prebuilt` bit
and dispatches:

- `prebuilt == false`: dispatch on `a.kind` (and `b.kind` for
  binary) via `DispatchBinOp<Op>` / `DispatchUnOp<Op>`.
- `prebuilt == true`: decode the pre-built Op node. For binary,
  pull `lhs` / `rhs` out of the pool; for unary, unwrap the child
  unless `rewrite::plan::has_unwrap_rule<Op>::value` is true (in
  which case the plan must never pre-build that node — EML only
  sets this for `Recip`).

**`AlgDispatchEntry`** (`handlers.cuh`): the top-level
runtime-to-compile-time bridge. Walks the `Algs` tuple with
`if` + `if constexpr`, routing on the runtime `alg` index to the
right `AlgEntry<Op>::apply`. NVCC compiles the chain to a jump
table.

**`EmlBackend`** (`handlers.cuh`): the `BackendBundle`
instantiation that bundles every handler `InterpretForRuntime` asks
for:

```cpp
struct EmlBackend
  : backend::gpu::BackendBundle<
        EmlBackend, theory::eml::EmlTheory, eml_tag,
        State, Decision, SavedFrame, Frame, Algs, SupportedShapes,
        AllKonts, Mul, Sub, Add, Ln, Exp, Recip> {};
```

**`EmlRuntime`** (`handlers.cuh`): the semantic-operation interface
the search basis sees. Exposes `mul`, `sub`, `add`, `recip`, `ln`,
`exp`, `init`, `is_undef`, `overflowed`, `undef_expr`. Binary ops
go through `hylo_run`; unary ops (`Ln`, `Exp`) dispatch directly
via `InterpretForRuntime` because they never TAIL/CALL and skip
the trampoline overhead.

### Handler dispatch flow

`hylo_run` drives the loop. For each `TAIL` / `CALL`, it invokes
`AlgDispatch::run(s, alg_idx, val, arg2, prebuilt)`. The EML alg
dispatch:

1. Finds `AlgEntry<Op>` for the requested alg index.
2. Uses `visit_expr(a, DispatchBinOp<Op>{s, b})` (or the unary
   variant) to materialize the child kinds at compile time.
3. Falls through to `InterpretOp_t<EmlBackend, EmlTheory, Op,
   A, B>::try_fire`, which walks the canonical program and fires
   the first matching rule.
4. On no match, runs `TerminalEmit<Op>::run(s, cs)`, which
   interns the node as-is.

**Instantiation count.** For EML (4 binary + 2 unary ops, 12
kinds): 4 × 12² + 2 × 12 ≈ 600 `InterpretOp_t` instantiations,
each fully compile-time-pruned. In practice only a handful of
rules survive per triple; overall `try_fire` surface is well
below the compile-time budget.

---

## Part V: The EML theory

### Domain predicates

```cpp
namespace theory::eml::domain {

struct HasUndef {
    using tag = HasUndef;
    template <class Arity, class Kinds>
    static constexpr bool covers =
        rewrite::detail::any_is_v<syntax::eml::Undef, Kinds>;
};

struct FiniteDomain {
    using tag = FiniteDomain;
    template <class Arity, class Kinds>
    static constexpr bool covers =
        rewrite::detail::none_is_v<syntax::eml::NegInf, Kinds> &&
        rewrite::detail::none_is_v<syntax::eml::PosInf, Kinds> &&
        rewrite::detail::none_is_v<syntax::eml::Undef,  Kinds>;
};

struct HasOneInfinite {
    using tag = HasOneInfinite;
    template <class Arity, class Kinds>
    static constexpr bool covers =
        rewrite::detail::count_is_v<is_infinite, Kinds> == 1;
};

}

namespace rewrite::domain {

template <> struct Intersect<theory::eml::domain::FiniteDomain,
                             theory::eml::domain::HasOneInfinite>
    { using type = NeverDomain; };
// ... reflexive + FiniteDomain × HasUndef disjointness specializations.

}
```

### `EmlTheory`

```cpp
namespace theory::eml {

struct EmlTheory {
    using Sig = rewrite::Signature<Mul, Sub, Add, Ln, Exp, Recip>;

    using NegationEncoding = rewrite::encoding::Negation<
        match::Shape<Sub, match::Exactly<CanonRatZero>, match::Var<0>>,
        Add
    >;

    template <class Op> struct ProgramFor;
};

}
```

### `ProgramFor<Op>` declarations

Every rule is a structural DSL expression in `theory/eml/theory.cuh`.
The catalog in Appendix C enumerates every rule with its
classification. For illustration, the Mul program:

```cpp
template <>
struct EmlTheory::ProgramFor<Mul> {
    using type = rewrite::Seq<
        MulUndefPropagation,                             // Scoped<HasUndef>
        // Infinity interaction rules (11 total)…
        Rule<..., meta::Tag<"mul_neginf_neginf">>,
        // …
        Rule<..., meta::Tag<"mul_posinf_x">>,
        Rule<mat::Shape<Mul, RatVar<0>, RatVar<1>>,
             act::Return<act::Compute<comp::RatMul_<typename T::Rat>, ...>>,
             meta::Tag<"mul_rat_rat">>,
        Rule<mat::Shape<Mul, mat::Exactly<CanonRatOne>, mat::Var<0>>,
             act::Return<act::Ref<0>>,
             meta::Tag<"mul_identity">>,
        Scoped<FiniteDomain, Rule<..., meta::Tag<"mul_absorber">>>,
        Scoped<FiniteDomain, Rule<..., meta::Tag<"mul_neg_one_bridge">>>,
        Scoped<FiniteDomain, Rule<..., meta::Tag<"mul_inverse_cancel">>>,
        rewrite::Terminal<Mul>
    >;
};
```

Every rule carries a `meta::Tag<"...">`; the `AllRulesNamed` audit
catches any refactor that leaves a rule with `DefaultMeta`.

### The audit block

At the end of `theory/common/standard_audits.cuh`, after all `ProgramFor<Op>`
declarations and the `NegationEncoding`:

```cpp
// Structural audits
static_assert(rewrite::TheoryExhaustiveFor<EmlTheory::Sig, EmlTheory>::value);
static_assert(rewrite::NoConflictingRules<EmlTheory, EmlTheory::Sig>::value);
static_assert(rewrite::NegationEncodingConsistent<EmlTheory>::value);

// Algebraic audits
static_assert(rewrite::CommutativeMonoid<EmlTheory, Mul>::value);
static_assert(rewrite::CommutativeMonoid<EmlTheory, Add>::value);
static_assert(rewrite::AbelianGroup<EmlTheory, Mul>::value);
static_assert(rewrite::AbelianGroup<EmlTheory, Add>::value);
static_assert(rewrite::DistinctIdentityAbsorber<EmlTheory, Mul>::value);
static_assert(rewrite::UnconditionalCommutativeMonoid<EmlTheory, Mul>::value);
static_assert(rewrite::UnconditionalCommutativeMonoid<EmlTheory, Add>::value);
static_assert(rewrite::NoCircularHomomorphisms<EmlTheory>::value);

// Backend coverage + shape hygiene
static_assert(rewrite::BackendCoversTheory_v<
                  backend::gpu::eml::EmlBackend, EmlTheory, EmlTheory::Sig>);
static_assert(rewrite::NoDuplicateShapes_v<
                  backend::gpu::eml::EmlBackend::SupportedShapes>);

// Measure + structural pinning
static_assert(rewrite::MeasureConsistency<EmlTheory, EmlTheory::Sig>::value);
static_assert(rewrite::UnwrapRuleConsistent<EmlTheory, EmlTheory::Sig>::value);
static_assert(rewrite::BuildArityConsistent<EmlTheory, EmlTheory::Sig>::value);
static_assert(rewrite::PlanInvariants_v<
                  backend::gpu::eml::EmlBackend::SupportedShapes>);
static_assert(rewrite::AllRulesNamed<EmlTheory, EmlTheory::Sig>::value);

// kMaxSavedSlots / HYLO_STACK_SIZE cross-checks
static_assert(rewrite::max_saved_slots_v<SupportedShapes> == kMaxSavedSlots);
static_assert(rewrite::max_plan_stages_v<SupportedShapes> <= HYLO_STACK_SIZE);

// NormalizeProgram idempotence (per op)
static_assert(is_idempotent_for_op<Mul>);
// ... Sub / Add / Ln / Exp / Recip

// Per-rule classification pins: reordering classifier probes or
// reshaping a rule's Action breaks the match here first.
static_assert(classifies_as_v<rule_at_t<13, Mul>,
    Identity<Mul, LeftSide, CanonRatOne>>,
    "mul_identity classification drifted");
// ... pins for mul_inverse_cancel, add_identity, add_ln_ln,
// sub_ln_ln, sub_x_sub_zero_y, recip_recip, recip_mul, ln_exp, exp_ln.

// InterpretForStatic scaffold instantiation probes for the two
// renderers — proves the scaffold compiles cleanly for this theory.
using StaticDumpProbe =
    rewrite::InterpretForStatic<rewrite::renderers::RuleNameDumper,
                                EmlTheory, EmlTheory::ProgramFor<Mul>::type>;
static_assert(std::is_same_v<decltype(StaticDumpProbe::run()), std::string>);
using StaticClassifyProbe =
    rewrite::InterpretForStatic<rewrite::renderers::ClassificationReport,
                                EmlTheory, EmlTheory::ProgramFor<Mul>::type>;
static_assert(std::is_same_v<decltype(StaticClassifyProbe::run()), std::string>);
```

Each of the dual-`static_assert` blocks asserts both `::value` and
`std::is_same_v<diagnostic, void>`, so a failure surfaces the
specific named error type (e.g., `errors::MissingProgramFor`,
`errors::ConflictingRules`, `errors::MeasureMismatch`) in NVCC's
compile trace.

---

## Part VI: Audits and error messages

### Named error types

Instantiation-trace diagnostics name the library's error types
with their failing arguments spelled out
(`rewrite/errors.cuh`). Each error is a deliberately-unsatisfied
`static_assert` inside a helper template whose class name is
searchable:

```cpp
namespace rewrite::errors {

template <class Op, class Rule, class MissingShape>
struct BackendDoesNotSupportShape { /* ... */ };

template <class Op, class RuleA, class RuleB>
struct ConflictingRules { /* ... */ };

template <class Op>
struct MissingProgramFor { /* ... */ };

template <class Op, class Program>
struct TerminalNotLast { /* ... */ };

template <class Theory>
struct NegationEncodingInverseLawMissing { /* ... */ };
// (plus NegationEncodingDoubleNegationMissing,
//  NegationEncodingInverseOpMissing)

template <class Theory, class Op, class Side>
struct MissingIdentity { /* ... */ };

template <class Theory, class Op>
struct MissingInverseCancel { /* ... */ };

template <class Theory, class Op, class Seed>
struct IdentityAbsorberCollision { /* ... */ };

template <class Outer, class Inner, class Wrap>
struct CircularHomomorphism { /* ... */ };

template <class Rule, class Expected, class Actual>
struct MeasureMismatch { /* ... */ };

template <class Shape>
struct DuplicateSupportedShape { /* ... */ };

template <class Theory, class Op,
          bool DeclaredUnwrap, bool HasSelfInverseRule>
struct UnwrapRuleMismatch { /* ... */ };

template <class Build>
struct UnsupportedPlanShape { /* ... */ };

template <class Op, class... Args>
struct InvalidBuildArity { /* ... */ };

template <class Stage, size_t Index, size_t SavedSize>
struct PlanSavedRefOutOfBounds { /* ... */ };

template <class Rule>
struct RuleMissingName { /* ... */ };

template <class RuleA, class RuleB>
struct DuplicateRuleName { /* ... */ };

template <class Meta>
struct AllowListEntryUnused { /* ... */ };

template <class Theory, class Rule, class Classification>
struct MissingExpectedMeasureClass { /* ... */ };

template <class Stage, class BuildOp, class ExpectedIC, class ActualIC>
struct PlanBuildArityMismatch { /* ... */ };

template <class Stage>
struct CanonicalInPlanSaved { /* ... */ };

template <class Stage, class Op>
struct UnsafeUnwrapBuildOpInPlan { /* ... */ };

template <class Prim, class Property>
struct ComputePrimitiveMalformed { /* ... */ };

template <class F, class TestCase>
struct ComputeTestVectorFailed { /* ... */ };

}
```

### The audit set

Every audit is a template in `rewrite/audits.cuh` (or, for
standard-theory pins, in `theory/common/standard_audits.cuh`).

| Audit | What it checks | Error type |
| --- | --- | --- |
| `TheoryExhaustiveFor<Sig, Theory>` | Every op in Sig has a `ProgramFor` | `MissingProgramFor<Op>` |
| `NoConflictingRules<Theory, Sig>` | No two rules with equivalent normalized matches + overlapping scopes + different classifications | `ConflictingRules<Op, RuleA, RuleB>` |
| `ProgramC<Program>` (implicit per op) | Exactly one `Terminal`; it is last | `TerminalNotLast<Op, Program>` |
| `NegationEncodingConsistent<Theory>` | If `NegationEncoding` declared: `InverseOp(Form(x), x) → 0` exists; double-negation rule exists; `InverseOp` has a program | `NegationEncoding*` errors |
| `CommutativeMonoid<Theory, Op>` | Left + Right `Identity` classifications present (any scope) | `MissingIdentity<Theory, Op, Side>` |
| `UnconditionalCommutativeMonoid<Theory, Op>` | Identity rule's scope is `AnyDomain` | stricter variant of MissingIdentity |
| `AbelianGroup<Theory, Op>` | `CommutativeMonoid` + `InverseCancel` or `NegationEncoding` | `MissingInverseCancel<Theory, Op>` |
| `DistinctIdentityAbsorber<Theory, Op>` | Identity seed ≠ Absorber seed | `IdentityAbsorberCollision<Theory, Op, Seed>` |
| `NoCircularHomomorphisms<Theory>` | No Inward + Outward pair for same (Outer, Inner, Wrap) | `CircularHomomorphism<Outer, Inner, Wrap>` |
| `BackendCoversTheory_v<Backend, Theory, Sig>` | Every origin shape is in `SupportedShapes` | `BackendDoesNotSupportShape<Op, Rule, Shape>` |
| `NoDuplicateShapes_v<SupportedShapes>` | No structural duplicates in the backend's shape tuple | `DuplicateSupportedShape<Shape>` |
| `MeasureConsistency<Theory, Sig>` | Every rule's classification-implied measure matches its AST node-count delta | `MeasureMismatch<Rule, Expected, Actual>` |
| `UnwrapRuleConsistent<Theory, Sig>` | `plan::has_unwrap_rule<Op>` matches whether `ProgramFor<Op>` contains a self-`InversePair` rule | `UnwrapRuleMismatch<...>` |
| `BuildArityConsistent<Theory, Sig>` | Every `expr::Build<Op, Args...>` has `sizeof...(Args) == ArityOf<Op>` | `InvalidBuildArity<...>` |
| `PlanInvariants_v<SupportedShapes>` | Every `SavedRef<I>` in a Plan has `I < |Stage::saved|` | `PlanSavedRefOutOfBounds<...>` |
| `AllRulesNamed<Theory, Sig>` | Every rule carries `meta::Tag<"...">` (not `DefaultMeta`) | `RuleMissingName<Rule>` |
| `NoUnclassifiedRules<Theory, Sig, AllowList>` | Every rule classifies to a named structural tag (not `Rearrangement`), with explicit opt-outs in `AllowList` (a `std::tuple<Meta...>`) | `UnclassifiedRule<Rule>` |
| `RuleNamedUnique<Theory, Sig>` | Every rule's `meta::Tag` is unique across the theory | `DuplicateRuleName<RuleA, RuleB>` |
| `AllowListMembersExist<Theory, Sig, AllowList>` | Every entry in a `NoUnclassifiedRules` allow-list matches an actual rule's `meta::Tag` | `AllowListEntryUnused<Meta>` |
| `EveryClassificationHasMeasure<Theory, Sig>` | For every rule classified as something other than `Rearrangement` / `TerminalConstructor`, `ExpectedMeasureClass` is not `Unknown` | `MissingExpectedMeasureClass<Theory, Rule, Classification>` |
| `PlanInternBoundByOpArity<SupportedShapes>` | Every Stage's `BuildOp` arity equals its `BArgs` count (or 1 when `BuildOp == plan::Identity`) | `PlanBuildArityMismatch<Stage, BuildOp, ExpectedIC, ActualIC>` |
| `PlanSavedCanonicalFreeness<SupportedShapes>` | Every Stage/Tail `Saved` tuple contains only `Slot<N>` (the grammar permits `SavedRef`/`Result`/`Canonical` in `CarrySaved`, not `Saved`) | `CanonicalInPlanSaved<Stage>` |
| `UnwrapRulePlanSafety<SupportedShapes>` | No Stage's `BuildOp` declares `plan::has_unwrap_rule<Op>::value == true` (pre-building would trigger the unwrap rule under `prebuilt` dispatch) | `UnsafeUnwrapBuildOpInPlan<Stage, Op>` |
| `ComputeC<F>` (implicit) | `F` is a library primitive or `Compose` over them | compile error at use site |
| `ComputePrimitiveConsistent<F>` | Every property in `all_properties_of_t<F>` is structurally well-formed | `ComputePrimitiveMalformed<F, Property>` |

`MeasureConsistency` classifies each rule's measure impact:
`StrictDecrease` (Identity / Absorber / SelfResult / InverseCancel
/ InversePair / ConstantEval / Propagation),
`PreserveWithSecondary` (Homomorphism / HomomorphismWithInv —
preserves node count, decreases a secondary measure),
`PreserveEncoding` (NegationCompose / NegationInteraction),
`Unknown` (skipped: Rearrangement, Distribution, Terminal).

### `BackendCoversTheory` diagnostics

Walks every rule-origin, checks its shape is in the backend's
`SupportedShapes`, and on miss instantiates
`BackendDoesNotSupportShape<Op, Rule, Shape>`:

```
error: static assertion failed: ...
  in instantiation of 'rewrite::errors::BackendDoesNotSupportShape<
     theory::eml::Mul,
     rewrite::Rule<match::Shape<Mul, ...>, action::Normalize<...>,
                   meta::Tag<"mul_some_rule">>,
     rewrite::shapes::CallTree<plan_depth_5<...>>>'
```

The user sees the operator, the rule's name, and the missing
shape in one place.

### `NoConflictingRules` precision

Match equivalence is **structural equality on normalized Match
types**. Under the semantic child ordering commitment (Part I),
commutative operators canonicalize their child order at intern
time, so a single `Shape<Mul, Exactly<One>, Var<0>>` is the
canonical form matching both `Mul(1, x)` and `Mul(x, 1)` — there
are no mirror-pair distinct matches to reconcile.

Scope overlap uses `rewrite::domain::Overlaps_v<S1, S2>`, which is
`!std::is_same_v<Intersect_t<S1, S2>, NeverDomain>`. Because
`Intersect` falls back to `Conjunction<D1, D2>` when theories do
not specialize, two scopes whose disjointness the theory has not
declared count as overlapping — conservative, and catches
conflicts the theory did not anticipate.

Two rules conflict when:

1. Their normalized matches are structurally equal, AND
2. Their scopes overlap (`Overlaps_v<S1, S2>` is true), AND
3. Their classifications differ.

### Audit negative-test harness

Each audit's correctness requires that it FAILS when given a
theory that breaks its invariant. `crates/gpu-search/tests/audit_negatives.rs`
walks fragments under `tests/audit_negatives/`, invokes `nvcc` on
each, and asserts (a) the compile fails and (b) the expected
error-template name appears in the output. The test skips
cleanly if `nvcc` is unavailable, so CUDA-less CI reports a pass.

Current fragments cover: `property_well_formed`,
`MissingProgramFor`, and the most common audit violations.
Adding a new audit means adding a matched pair — the audit
itself and a negative fragment that trips it.

### Algebra-law audits

`rewrite/algebra_laws.cuh` pins the Seq-monoid and Scoped-functor
identities as compile-time `static_assert`s:

- Seq left/right identity and associativity (under
  `detail::flatten_seq_t`).
- Scoped functor: `AnyDomain` is identity, `NeverDomain` is zero,
  composition folds into `Intersect`.
- Mixed Seq + Scoped interaction (flatten descends into Scoped;
  `NeverDomain` absorbs outward).

These laws make refactorings — "flatten this Seq," "collapse
nested scopes," "move a rule to a universal fragment" — obviously
semantics-preserving, and any regression in `NormalizeProgram`
surfaces at build time.

---

## Part VII: The categorical structure

The rewrite library is not accidentally tree-shaped. It is a free
algebra over the operations of the rewrite language, with
interpreters as catamorphisms:

- `Program` is a real AST with a published grammar.
- `Seq` forms a monoid under concatenation (identity: `Seq<>`;
  associativity collapses to flat form via `NormalizeProgram`).
  Pinned as `static_asserts` in `algebra_laws.cuh`.
- `Scoped` is functorial in its inner Program (nested scopes
  intersect; `AnyDomain` is identity; `NeverDomain` is zero).
  Also pinned.
- `InterpretForRuntime` and `InterpretForStatic` are both
  catamorphisms over the same AST; additional interpreters
  (docs, egglog, measure checker) are additive files.

The monoid and functor laws on the AST make refactorings
obviously semantics-preserving. That is what makes the algebraic
framing worth adopting in implementation, not just as exposition.

### Parser-combinator correspondence

| Parser combinators | Rewrite library | Meaning |
| --- | --- | --- |
| `p1 <\|> p2` | `Seq<R1, R2>` | Ordered alternative |
| `empty` / `fail` | `Seq<>` | Never fires |
| `pure x` | `Terminal<Op>` | Always fires, constant result |
| `between l p r` | `Scoped<D, R>` | Context-wrapped applicability |
| `guarded pred p` | `Guarded<G, R>` | Runtime predicate gate |
| `p1 *> p2` | Nested `Normalize` chains | Sequential semantic actions |

Applicative-functor structure is present. Monad structure is
deliberately absent: rewrites do not bind the result of one rule
into the match of the next. The chosen strategy is
innermost-first, single-pass.

### Interpreter consumers

Two interpreters are live today:

- **Runtime** — `InterpretForRuntime` drives the kernel.
- **Static** — `InterpretForStatic` with `RuleNameDumper`,
  `ClassificationReport`, `MeasureReport`, and `CostReport`
  renderers. All four are exercised in `theory/common/standard_audits.cuh` as
  scaffold probes.

Plausible future interpreters consuming
`CanonicalProgramFor_t<Theory, Op>` without touching the library
core:

- **Docs emitter** — folds the AST to Markdown/LaTeX; each `Rule`
  emits its `Meta::name` plus a rendering of `Match → Action`.
- **Egglog generator** — folds to `.egg` forms; each `Rule` emits
  a `(rewrite lhs rhs :ruleset basis)` form with `:subsume`
  derived from `Return` vs `Normalize`.
- **Cost estimator** — folds to a `PreShape → PostCost` function
  for the CPU-side planner.

Each is a single file consuming `InterpretForStatic`; adding one
is purely additive.

---

## Part VIII: Risks and remaining work

### Risk: PTX divergence from hand-written

The library promises compile-time erasure. The guarantee rests on:

- `if constexpr` in `applies` constexpr bools discards inapplicable
  branches before code generation.
- `__forceinline__` on every `try_fire`, `run`, and `Lower::emit`.
- Fully template-resolved dispatch; no runtime dispatch on
  Program node types.

**Failure mode**: NVCC gives up inlining deep template chains.
Symptoms: extra local memory spills, lower IPC, register increase.

**Mitigation**: within-commit bisection. Swap one operator's
`ProgramFor` specialization at a time back to a minimal
terminal-only body, rerun the gate (search + `ncu`), identify the
offender, add `__always_inline__` to the offending method.

### Risk: compile-time blow-up

Type-level classification, shape extraction, normalization, and
audits all happen at compile time. For EML (6 operators, ~15
rules per operator, 5 distinct CallTree shapes), the
`InterpretOp_t` instantiation count is ~600 triples × several
rules each ≈ 2500 `try_fire` instantiations.

Kernel entry points are split across generated search/pilot/frontier TUs in
`OUT_DIR` and standalone support TUs such as `kernel_scatter_ep.cu`.
Each TU compiles independently, so adding a new kernel or growing one
does not inflate the others' compile time. The build.rs runs `nvcc` in
parallel (serial under `GPU_SEARCH_SERIAL_NVCC=1`).

If a single TU ever exceeds the budget, split it further — one TU
per operator's `alg_handler_for<Op>` works on CUDA 12 + sm_89 via
`-rdc=true` with `nvlink` at the final stage. Including multiple
`.cuh` headers into one `.cu` does *not* stratify instantiation;
only separate TUs help, because NVCC memoizes per-TU, not across
headers in one TU.

### Risk: NVCC language-feature gaps

The design uses C++20 features NVCC may not uniformly support on
sm_89 with the CUDA 12.x toolchain:

- **Compile-time string NTTPs** (`meta::Tag<"mul_rat_rat">`) —
  require C++20 class-type NTTPs. NVCC 12.2+ supports; older 12.x
  versions have patchy behavior.
- **Concept-with-`requires`-body lambdas** — used in several
  audits.
- **`__host__ __device__ constexpr`** for `Compute::apply` — the
  same function body must compile identically for host (test
  verification) and device (runtime execution).
- **Recursive template instantiation depth** — `Konts` dispatch
  and `InterpretForRuntime` Seq recursion hit NVCC's
  template-recursion limit if theories grow very large. Current
  budget: well below the default 900.

**Mitigation**: `rewrite/_nvcc_smoke.cu` exercises every C++20
feature the library depends on at scale (string NTTPs, concepts
with lambdas, template-list metaprogramming up to 256 types,
`__host__ __device__ constexpr`, fold expressions). It builds as
part of the library's normal compilation; a regression in NVCC
support fails at build time before the kernels compile.

### Risk: ordering dependence

Ordered first-match dispatch means rule order affects performance
and (in principle) correctness. Mitigations:

1. `NoConflictingRules` rejects any two rules with equivalent
   normalized matches and different classifications.
2. `Terminal<Op>` is required last in every program (`ProgramC`).
3. `Meta::priority` is reserved for declaring intent; the library
   can reorder to respect declared priorities if a use case
   materializes.

### Risk: debuggability

When a simplification fires wrong, the stack trace points into a
fully instantiated interpreter such as
`InterpretForRuntime<EmlBackend, EmlTheory, Mul, Rat, Var>::run`.
Mitigations:

- Every `Rule` carries `Meta::name` (enforced by `AllRulesNamed`).
- `rule-tracing` Cargo feature: each fired rule `printf`s its name
  and `(Op, A, B)`. Release builds strip it (the feature gates
  `-DKERNEL_TRACE_RULES` in build.rs).
- `rule_tracing.rs` parses the printf stream on the CPU side;
  `tests/rule_tracing_e2e.rs` exercises the full pipeline (builds
  with `--features rule-tracing` into a separate target
  directory, runs a small search, asserts expected rule firings).

### Risk: rule contradiction

Two rules declaring contradictory behavior. Mitigations (layered):

1. `NoConflictingRules` compile-time audit.
2. `DistinctIdentityAbsorber` and similar algebraic audits.
3. Property-based fuzzing (CPU) with invariant checks.
4. Differential testing against egglog via `equiv_audit.rs`
   (runs egglog over frontier layers and flags missed
   equivalences).

### Risk: the abstraction becomes the product

Real risk. Mitigation: the library is sized to the rule set it
serves. Features not currently needed (e.g., `Guarded<G, R>` with
concrete Guards beyond `Scoped<Domain, ...>`; `Mirror<R>`
combinator for mirror-pair rules) are reserved as API surface but
unimplemented. Value is measured by reduced duplication, explicit
canonical-form commitment, named-and-audited rule set, and
mechanically synthesized Kont registry. Further abstraction waits
for real consumers.

### Remaining work

Items named in the design but not implemented today:

- **`Guarded<G, R>`** — kept in the Program grammar because the
  Interpret scaffold handles it uniformly, but no concrete Guard
  types ship. The first rule that needs a gate not expressible
  as a Match predicate (e.g., a cross-operand state invariant the
  matcher cannot observe) lands its Guard type then. Otherwise
  `Guarded` is deletable in a follow-up.
- **`Mirror<R>` combinator** — not needed under the post-intern
  semantic ordering commitment. Left out intentionally; add if a
  future theory needs to author rules in both orientations (e.g.,
  a non-commutative basis with symmetric-in-one-direction rules).
- **Additional `rewrite::computes::*` primitives** — `RatRecip`,
  `RatAbs`, `RatFromInt`, `RatCompare` are reserved in the
  vocabulary discussion but not shipped. Adding one is a library
  change: add the primitive to `computes.cuh`, wire it into
  `detail::library_primitives`, and add a matching semantic test
  in `tests/compute_primitives.rs`.
- **Egglog and docs renderers** — each is one file over
  `InterpretForStatic`. `ClassificationReport`, `MeasureReport`, and
  `CostReport` ship today and serve as templates; an egglog
  generator (emitting `(rewrite lhs rhs :ruleset basis)` forms)
  and a Markdown / LaTeX docs renderer are additive follow-ups.
- **`sub_x_sub_zero_y` classification precision** — currently
  named in the classification pins; confirm it continues to
  classify as `NegationCompose<NegEnc, Sub>` across classifier
  refactors.
- **Shrink the zero-`Rearrangement` allow-list** —
  `theory/common/standard_audits.cuh::StandardRearrangementAllowList` currently
  contains 6 Sub-rules with nested Shape matches the classifier
  doesn't recognize (`sub_zero_sub_zero_x`, `sub_zero_ln`,
  `sub_x_sub_x_y`, `sub_sub_xy_sub_xz`, `sub_sub_x_y_x`,
  `sub_sub_zero_y_c`). Each entry is a candidate for either a
  classifier extension (e.g., a `NestedSubRewrite` family) or a
  rule reshape; removing every entry is the zero-`Rearrangement`
  milestone.
- **Full plan-stitching in `derive::build_to_plan`** —
  `recursive_two_right_deep` / `recursive_two_left_deep` cover the
  "one side is two-level-unary" case, but both-sides-deep and
  three-or-more-level-unary Builds route to
  `errors::UnsupportedPlanShape<Build>`. A future extension would
  stitch two recursive sub-plans via `CarrySaved` threading; see
  the `recursive_two_unsupported` branch for the fall-through path
  and `supported_shapes.cuh`'s `SyntheticBothDeep` static_assert
  for the routing proof.

#### Multi-basis status

The abstraction-first pieces for TT search have landed:

- **Arbitrary-arity base support**. `expr_dag::Base` exposes
  `arity()`, `bytecode.rs` enumerates tree shapes via Fuss-Catalan
  counts (ordinary Catalan for EML's binary case), and
  `rewrite_search_kernel.cuh` pops a compile-time-known basis arity
  into a fixed-size child array before calling `Basis::combine`.
  Host search/generation steps K by `base.arity()`, and CPU enumeration uses
  generated `StaticKernelBase<IDX, ARITY, UNDEF_LEFT>` specializations rather
  than dedicated EML/TT evaluators.

- **Shared `theory::common::standard_rules::` layer** (landed).
  EML and TT import the same rule templates parameterized over
  `TheoryTraits` (which each theory's `EmlTheory`/`TtTheory`
  struct exposes). The shared layer now includes the algebraic core:
  special-value propagation, signed-infinity multiplication,
  negation-encoding bridges, nested-Sub simplifications, log
  homomorphisms, and reciprocal distribution. Basis-specific code stays
  focused on declaring syntax, seeds, domains, and backend shape
  support.
  `rewrite::computes::theory_properties_of<Prim, Theory>` takes
  a Theory parameter so EML and TT specializations coexist in a
  single TU.

- **Rat primitive parameterization** (landed). The library's
  Rat-arithmetic primitives are class templates on the Rat kind
  (`RatAdd_<Rat>`, etc.), with each primitive exposing its own
  `inverse_prim` member alias for the `InverseOf` audit. Each
  theory instantiates against its own `Rat` kind
  (`syntax::eml::Rat` vs `syntax::tt::Rat`), so the
  `ComputePrimitiveConsistent_v<Prim_<Theory::Rat>, Theory>`
  audit is live for both theories (TT's was previously suppressed
  because library primitives hardcoded `output_kind = syntax::eml::Rat`).
  Every call site spells the instantiation explicitly; there are
  no unparameterized short-name aliases.

- **TT GPU backend plus ternary search/pilot/frontier kernels**. The TT theory
  (`syntax/tt/`, `theory/tt/`) and backend shape layer
  (`backend/gpu/tt/`) now instantiate the generic runtime scaffolding:
  TT has a `SupportedShapes` tuple, `canonical_plan<Raw*>`
  specializations for its CallTree rules, `TtBackend`, and backend-side
  shape/plan audits. TT search and pilot entrypoint TUs are generated
  from `BasisSpec` plus the generated TT search-basis header, loaded as their own
  CUBIN/PTX images, and `tree-search --base tt --gpu` routes to those
  kernels. TT pilot shares the generic pilot loop and basis-derived
  pool fingerprinting. TT frontier uses a generated frontier entrypoint
  TU plus the arity-aware host frontier loop:
  valid TT frontier sizes satisfy `K = 3*n + 1`, witness leaves use the
  basis-independent concrete alphabet `{NegInf, Zero, One, PosInf, Vars...}`,
  and target fingerprints use TT disc constants.

EML and TT equiv-audit are wired through the generated kernel-rule
oracle. The Rust renderer is checked against `tests/egglog_emit/driver.cu`,
which emits the C++ template renderer's
`rewrite::renderers::egglog_preamble<Theory>()` plus
`rewrite::render_theory<EgglogRuleRenderer, Theory, Theory::Sig>()`.
The Rust audit path expands each search-basis witness inline into the
kernel canonical algebra (`Rat BigRat`, indexed `Var`, `Ln`, `Recip`)
rather than emitting `(EML ...)` or `(T ...)` constructors, because
those are search-basis operators and not canonical-form kinds. A
regression test compares each checked-in file byte-for-byte against
the C++ renderer output so theory edits cannot silently drift from
the host oracle.

Several concerns previously tracked here are now enforced
structurally and need no separate follow-up:

- TT CallTree-shape rules (`sub_ln_ln`, `add_ln_ln`, and
  `recip_mul` as `Distribution<Recip, Mul>`, plus `sub_zero_ln`
  and `sub_sub_zero_y_c`) are covered by
  `backend/gpu/tt/supported_shapes.cuh` and audited through
  `BackendCoversTheory`.

- Unreachable `UnsupportedPlanShape<Build>` routing and absent
  exercise: `PlanInternBoundByOpArity` and
  `PlanSavedCanonicalFreeness` walk every live Stage in
  `SupportedShapes`, so any admitted Plan is arity- and
  grammar-checked at theory-compile time.
- Non-`Slot` (`Canonical<Seed>`) elements slipping into a Stage's
  `Saved` tuple: `PlanSavedCanonicalFreeness` rejects them with
  `CanonicalInPlanSaved<Stage>`.
- Non-linear `Var<N>×Var<N>` rules silently absorbed as
  `ConstantReturn` instead of `SelfResult`: the `classify_constant_return`
  binary probe now carries `requires (N0 != N1)`, and
  `EveryClassificationHasMeasure` independently flags any rule
  that lands outside a measure-bearing class.
- Allow-list drift across operators (an entry naming a tag that
  no longer exists in any `ProgramFor<Op>`):
  `AllowListMembersExist` fails with `AllowListEntryUnused<Meta>`.
- `BuildOp` that declares `has_unwrap_rule` being spliced into a
  Plan Stage (which would fire the unwrap path under `prebuilt`
  dispatch): `UnwrapRulePlanSafety` rejects it theory-wide, and
  the `derive::build_to_plan` metaprogram's
  `recursive_two_right_deep` / `recursive_two_left_deep` branches
  carry `static_assert(!has_unwrap_rule_v<op_outer>)` guards for
  a localized diagnostic at the synthesis site.

### Risk: `Target` / `build_target` integration

`StandardTargets<Basis> = std::tuple<...>` in the generated target
header describes search endpoints (the expressions the search compares
against), not rewrite rules. The rewrite framework must not accidentally
absorb them into its machinery.

**Mitigation**: `Target` types stay outside the `rewrite::` and
`backend::gpu::` namespaces. The two systems communicate only
through interned `Expr` handles.

---

## Appendix A: Glossary

| Term | Meaning |
| --- | --- |
| Action | Control wrapper over an expression: `Return<E>` or `Normalize<E>`. |
| AST (for rewrites) | The tree type defined by `Program ::= Seq \| Scoped \| Guarded \| Rule \| Terminal`. |
| Basis | The set of operators + rules for a target language (EML here; future trig, boolean, etc.). |
| Bindings | `Bindings<N>` — tuple of Exprs indexed by normalized `Var<N>` positions; produced by `MatchExtractBindings`, consumed by `MatchValueCheck` and `Lower`. |
| Canonical form | The normal form an expression rewrites to, given the theory's rules. |
| Canonical seed | A declared fixed pool slot for a canonical value (`CanonRatZero`, `CanonRatOne`, `CanonUndef`, etc.). |
| `CarrySaved` | `Stage` parameter that populates the *next* frame's slots at CALL time (rather than the current one). Used by `PlanRecipMul`. |
| Catamorphism | A structural recursion over an algebraic data type. `InterpretForRuntime` and `InterpretForStatic` are catamorphisms over the Program AST. |
| `ChildExprs<Ks...>` | Aggregate of operand Exprs with compile-time kinds; populated by the alg-dispatch bridge, consumed by `InterpretForRuntime`. |
| Classification | Library-computed tag naming a rule's algebraic role, derived from normalized (Match, Action). |
| `ClassifyRule` | Priority template returning the classification tag for a rule. |
| Combinator | A constructor of the rewrite AST that takes inner programs (`Seq`, `Scoped`, `Guarded`). |
| Compute | An expression-algebra leaf representing a computation over bound values. The primitive must be one of `rewrite::computes::*` or a `Compose` over them. |
| Decision | The return type of alg/kont handlers: `{DONE, TAIL, CALL}` with payloads. Templated over `SavedFrame`. |
| `derive::build_to_plan` | Metaprogram that converts a raw `expr::Build<...>` action tree into a canonical `plan::Seq<Stage..., Tail>`. |
| Domain | A compile-time predicate over arity + child-kind tuples, used by `Scoped`; satisfies `DomainC`. |
| `EmlBackend` | Aggregate bundling every handler (`MatchAppliesAt`, `MatchExtractBindings`, `MatchValueCheck`, `Lower`, `TerminalEmit`) that `InterpretForRuntime` consumes. |
| `EmlRuntime` | Semantic-operation interface (`mul`, `sub`, `add`, `ln`, `exp`, `recip`, `init`, `is_undef`, `overflowed`, `undef_expr`) the search basis sees. |
| Equation | A symmetric mathematical statement (`Ln(Mul a b) = Add(Ln a, Ln b)`). Has no preferred direction. |
| Expression | RHS semantic algebra: `Ref`, `Canonical`, `Build`, `Compute`. Backend-agnostic. |
| Expr (GPU) | The 2-byte type-erased expression handle in the runtime (`syntax::eml::Expr`). |
| Free algebra | The algebraic structure generated by a signature with no additional axioms. Programs form a free algebra. |
| Guard | A runtime predicate with a static `check(...)` method; used by `Guarded<G, R>`. |
| Homomorphism | A structure-preserving map between algebraic structures. |
| Interpreter | A catamorphism over the Program AST producing a specific artifact. |
| `InterpretForRuntime` | Decision-emitting catamorphism; drives the kernel's runtime rewriting. |
| `InterpretForStatic` | String/data-producing catamorphism; drives docs, egglog, measure-checker interpreters. |
| Intern | Pool deduplication. `intern_for<Op>(s, cs)` is the arity-polymorphic wrapper. |
| Intersect | `rewrite::domain::Intersect<D1, D2>` — library trait theories specialize to declare disjoint or simplifying domain pairs. |
| Involution | An operation that is its own inverse: `F(F(x)) = x`. |
| Kind | A constructor type (`Mul`, `Sub`, `Ln`, `Rat`, `Undef`, ...). |
| Kont | Synthesized continuation type for a CALL decision. Registered in `AllKonts` with a compile-time index. |
| Lowering | Translation of a semantic Action to execution-layer `Decision`. Library-parameterized via `Lower<Backend, ShapeTag>` specializations. |
| Match | A pattern that recognizes an expression shape. Expressed in the Match DSL. |
| `MatchAppliesAt` | Backend handler returning compile-time applicability of a Match at `(Op, ChildKinds...)`. |
| `MatchExtractBindings` | Backend handler that walks the pool following Match's Shape structure and returns `Bindings<N>`. |
| `MatchValueCheck` | Backend handler that evaluates a Match's runtime leaves (`Exactly`, `RatLit`, `SameId`, `Where`, `Satisfies`) against `Bindings`. |
| Meta | A `Rule`'s metadata: `meta::Tag<"...">`, optional priority. |
| Monoid | An algebraic structure with associative binary op and identity. `Seq` is a monoid under concatenation. |
| NegationEncoding | Theory-level declaration that a specific Match pattern encodes negation in the basis. |
| `NeverDomain` | The empty domain; `Intersect<...>` produces it when the theory declares a pair disjoint; `NormalizeProgram` drops `Scoped<NeverDomain, P>`. |
| Normalization | Library passes (`NormalizeRule`, `NormalizeProgram`) producing canonical AST forms consumed by downstream machinery. |
| Orientation | The direction a rewrite fires. Part of classification (`Homomorphism<..., Inward>` vs `..., Outward`). |
| `Plan` | `plan::Seq<Stage..., Tail>` — CPS-transformed encoding of a `CallTree<...>` action, one stage per Normalize level. |
| `plan::Identity` | BuildOp sentinel that tells `combine` to forward `SavedRef<0>` raw rather than interning a fresh Op node. |
| Predicate (`predicates::*`) | A library-provided structural predicate (`IsFinite`, `RatEqualsLit<V>`, ...) plus combinators (`And`, `Or`, `Not`, `All`, `Any`). Used in `Where` and `Satisfies`. |
| `prebuilt` bit | Decision field distinguishing operands form (kind-dispatched) from prebuilt form (interned Op node; decode children). Threaded through `hylo` into `AlgEntry`. |
| Pool | The per-thread fixed-size `Node[POOL_SIZE]` storing all live expressions. |
| Program | The AST representing an operator's complete rewrite behavior. |
| Reduction measure | The quantity a rewrite decreases (or preserves, for encoding interactions) for termination. Implied by classification. |
| Renderer | A type with `render_rule` / `render_terminal` / `render_scoped_*` / `render_guarded_*` / `render_seq_*` methods consumed by `InterpretForStatic`. |
| `resolve_head` / `resolve_barg` / `fill_saved` | Library-internal resolvers realizing `Plan` stages: `resolve_head` evaluates a `HeadExpr` from `Bindings`; `resolve_barg` evaluates a `BArg` from `SavedFrame` + incoming result; `fill_saved` populates a `SavedFrame` from `Bindings`. |
| Rule | The leaf of the rewrite AST: `Rule<Match, Action, Meta>`. |
| `SavedFrame` | Fixed-size `Expr` array carrying a continuation's saved operands; sized by `max_saved_slots_v`. |
| `SavedRef<I>` | Placeholder in a `Plan` `BArg` standing for position I in the `SavedFrame`. Valid only in BArgs (read at continuation-fire time). |
| Scope | A rule's effective domain: the `Intersect` of every enclosing `Scoped<D, ...>`. Computed by `ScopeOf<Program, Rule>`. |
| Shape | Lowering-time classification of an Action (`PureReturn`, `TailInto<Op>`, `CallTree<Plan>`, etc.). |
| `ShapeOf` | Library trait returning the shape tag for a normalized Action. |
| Signature | Minimal operator declaration: `Signature<Op...>` + `ArityOf<Op>` + `KindsAllowed<Op>` specializations. |
| `Slot<N>` | Placeholder in a `Plan` `HeadExpr` / `Saved` standing for `Bindings[N]`. Valid at CALL-site resolution. |
| Stage | `plan::Stage<Alg, HeadExpr, Saved, BuildOp, BArgs, CarrySaved>` — one continuation level of a CPS Plan. |
| State | Per-thread rewrite state: pool + pool_size + overflow flag. |
| Syntax | Kind declarations + `ArityOf` + `KindsAllowed` specializations. Separate from theory. |
| Terminal | The unconditional fallback rewrite `Terminal<Op>` that interns the node as-is. Always last in a Seq. |
| Theory | A named collection of rewrites + canonical form + encoding declarations (`EmlTheory`). |
| `TreeKont<Stage, Rest>` | Synthesized continuation type for tree-shaped `CallTree<Plan>` shapes; handles one stage of the plan. |

## Appendix B: File map

### Library (`rewrite/`)

| File | Role |
| --- | --- |
| `signature.cuh` | `ArityOf`, `KindsAllowed`, `Signature`, arity tags |
| `program.cuh` | Program AST (`Seq`, `Scoped`, `Guarded`, `Rule`, `Terminal`) |
| `match.cuh` | Match AST (`Var`, `AnyKind`, `Exactly`, `RatLit`, `Shape`, `SameId`, `Where`, `Satisfies`) |
| `expr.cuh` | Expression algebra (`Ref`, `Canonical`, `Build`, `Compute`) |
| `action.cuh` | Action wrappers (`Return`, `Normalize`) |
| `meta.cuh` | Meta types (`Tag<"...">`, priority, `DefaultMeta`) |
| `domain.cuh` | `DomainC`, `AnyDomain`, `NeverDomain`, `Conjunction`, `Intersect`, `Overlaps_v` |
| `scope.cuh` | `ScopeOf_t<Program, Rule>`, `ShapeOrigin`, `CollectShapeOrigins_t` |
| `normalize.cuh` | `NormalizeRule`, `NormalizeProgram`, `CanonicalProgramFor_t` |
| `classify.cuh` | `ClassifyRule` + classification tag types |
| `shape.cuh` | Shape tags, `ShapeOf`, `canonical_plan<Build>` CP, `CollectShapes` |
| `plan.cuh` | `Stage`, `Tail`, `Seq`, `Slot`, `SavedRef`, `Result`, `BuildArgs`, `Identity`, resolvers, `has_unwrap_rule`, `BackendInternFor`, `max_saved_slots_v`, `max_plan_stages_v`, `stage_combines_to_prebuilt_v` |
| `computes.cuh` | `RatAdd_<Rat>/Sub/Mul/Neg` (Rat-kind-parameterized primitives), `Compose`, `properties::*`, `properties_of<Prim>`, `theory_properties_of<Prim, Theory>`, `OverflowPolicy<State>`, `BackendRatIntern<State>`, `rat_arith_result`, `ComputePrimitiveConsistent<Prim, Theory>` |
| `predicates.cuh` | Predicate primitives + boolean combinators |
| `encoding.cuh` | `encoding::Negation<Form, InverseOp>` |
| `concepts.cuh` | `DomainC`, `MatchC`, `ActionC`, `PredicateC`, `ComputeC`, `SignatureC`, `RuleC`, `ProgramC`, `TheoryC` |
| `audits.cuh` | `TheoryExhaustiveFor`, `NoConflictingRules`, `NegationEncodingConsistent`, `CommutativeMonoid`, `UnconditionalCommutativeMonoid`, `AbelianGroup`, `DistinctIdentityAbsorber`, `NoCircularHomomorphisms`, `BackendCoversTheory`, `NoDuplicateShapes`, `MeasureConsistency`, `UnwrapRuleConsistent`, `BuildArityConsistent`, `AllRulesNamed`, `PlanInvariants`, `NoUnclassifiedRules`, `RuleNamedUnique`, `AllowListMembersExist`, `EveryClassificationHasMeasure`, `PlanInternBoundByOpArity`, `PlanSavedCanonicalFreeness`, `UnwrapRulePlanSafety` |
| `algebra_laws.cuh` | Seq-monoid and Scoped-functor identities |
| `errors.cuh` | Named error types |
| `interpret_runtime.cuh` | `InterpretForRuntime` scaffold |
| `interpret_static.cuh` | `InterpretForStatic` scaffold |
| `renderers.cuh` | `RuleNameDumper`, `ClassificationReport`, `MeasureReport`, `CostReport` |
| `_nvcc_smoke.cu` | NVCC C++20 feature smoke test |

### Generic backend (`backend/gpu/`)

| File | Role |
| --- | --- |
| `decision.cuh` | `SavedFrameN<N>`, `DecisionT<SF>` |
| `hylo.cuh` | Generic `hylo_run` trampoline |
| `konts.cuh` | `TreeKont`, `KontsFor`, `CollectKontsFromShapes`, `kont_dispatch_impl`, `index_of_v` |
| `bindings.cuh` | Tag-keyed `ChildExprs` and `Bindings` aggregates |
| `resolve.cuh` | Generic `resolve_value<Tag, E>` expression resolver |
| `match_eval.cuh` | Generic match applicability, binding extraction, and value-check machinery |
| `lower.cuh` | Generic `Lower<Backend, ShapeTag>` specializations |
| `runtime_types.cuh` | Generic `RuntimeTypes<Tag, SupportedShapes>` deriving `kMaxSavedSlots`, `SavedFrame`, `Decision`, and `Frame` |
| `alg_dispatch.cuh` | Generic `TerminalEmit`, `KontDispatch`, and `AlgDispatch` |
| `dispatch_common.cuh` | Generic op dispatch visitors, `StandardDispatchPolicy`, and `Runtime` |
| `backend_bundle.cuh` | CRTP associated-type bundle shared by EML, TT, and future backends |

### EML backend (`backend/gpu/eml/`)

| File | Role |
| --- | --- |
| `alg.cuh` | `AlgMul/Sub/Add/Ln/Exp/Recip`, `Algs` tuple, `alg_index_v`, `alg_tag_for<Op>` |
| `rewrite_logic.cuh` | EML aliases for generic `RuntimeTypes<eml_tag, SupportedShapes>` |
| `supported_shapes.cuh` | `SupportedShapes` tuple; `derive::build_to_plan` metaprogram; Raw* action-tree shapes + metaprogram verification; `canonical_plan<RawShape>` specializations; `AllKonts`, `all_kont_index_v` |
| `handlers.cuh` | `EmlBackend` instantiation of `BackendBundle`; `KontDispatch`, `AlgDispatchEntry`, and `EmlRuntime` aliases |

### Theory (`theory/eml/`)

| File | Role |
| --- | --- |
| `seeds.cuh` | `CanonRatZero`, `CanonRatOne`, `CanonUndef`, `CanonNegInf`, `CanonPosInf` + `EXPR_UNDEF` |
| `domains.cuh` | `HasUndef`, `FiniteDomain`, `HasOneInfinite` + `Intersect` specializations |
| `theory.cuh` | `EmlTheory`, `NegationEncoding`, `ProgramFor<Op>` for each operator, universal `UndefPropagation` prefixes |
| `compute_properties.cuh` | `theory_properties_of<Prim>` (IdentityOn, AbsorberOn, RightIdentityOn), `OverflowPolicy<backend::gpu::State>`, `BackendRatIntern<State>`, `BackendInternFor<State>` |
| `plan_properties.cuh` | `rewrite::plan::has_unwrap_rule<Op>` specializations (currently `<Recip>` only) |
| `audits.cuh` | Theory-side `static_assert` audit block + classification pins + NormalizeProgram idempotence probes + `InterpretForStatic` scaffold probes |

### Theory (`theory/tt/`) — TT basis (ternary T)

The TT basis supports the ternary search operator
`T(x, y, z) = exp(x) · ln(z) · recip(ln(x)) · recip(exp(y))`. The
canonical-form alphabet is a parallel of EML's (Mul, Sub, Add, Ln,
Exp, Recip) — T itself is the search atom, not a canonical-form kind.
This sub-tree exists at the rewrite-library and backend-shape levels
and is exercised by the dedicated TT search and pilot kernels. The
current search target catalog mirrors EML's unary/binary targets;
three-variable target plumbing is a later extension.

| File | Role |
| --- | --- |
| `seeds.cuh` | Generated canonical seeds for TT's configured variable count |
| `domains.cuh` | Same `HasUndef` / `FiniteDomain` / `HasOneInfinite` family, on `syntax::tt::*` kinds |
| `theory.cuh` | `TtTheory` + `ProgramFor<Op>` for each canonical-form op, importing the shared EML-shaped algebraic rules and TT's syntax/seeds/domains |
| `compute_properties.cuh` | `theory_properties_of<Prim>` on TT seeds plus `OverflowPolicy`, `BackendRatIntern`, and `BackendInternFor` bridges for TT State |
| `plan_properties.cuh` | `has_unwrap_rule<syntax::tt::Recip>` |
| `audits.cuh` | TT audit block: theory-level audits plus backend shape/plan audits (`BackendCoversTheory`, `NoDuplicateShapes`, `PlanInvariants`, `PlanInternBoundByOpArity`, `PlanSavedCanonicalFreeness`, `UnwrapRulePlanSafety`) against `backend::gpu::tt::SupportedShapes` |

Compilation of TT's audit block is verified by `tests/tt_theory_audits.rs`,
which nvcc-compiles `tests/tt_theory_audits/driver.cu` to PTX and
asserts every `static_assert` passes.

### TT backend (`backend/gpu/tt/`)

| File | Role |
| --- | --- |
| `alg.cuh` | TT `Algs` tuple and `alg_index_v` / `alg_tag_for<Op>` aliases |
| `pool.cuh` | TT `PoolPolicy`, `State`, `init_state`, witness leaf mapping, and generic pool-helper re-exports |
| `traits.cuh` | `BasisTraits<tt_tag>` specialization |
| `supported_shapes.cuh` | TT `SupportedShapes`; Raw CallTree action shapes; `canonical_plan<RawShape>` specializations; `AllKonts` |
| `rewrite_logic.cuh` | TT aliases for generic `RuntimeTypes<tt_tag, SupportedShapes>` |
| `handlers.cuh` | `TtBackend` instantiation of `BackendBundle`; `KontDispatch`, `AlgDispatchEntry`, and `TtRuntime` aliases |

### Syntax (`syntax/`)

| File | Role |
| --- | --- |
| `core.cuh` | Basis-agnostic Kind-options vocabulary |
| `eml/kinds.cuh` | EML kind tags, `Kinds` tuple, `KindTraits`, `KindPriority`, `commutative_needs_swap` |
| `eml/expr.cuh` | Runtime `Expr` / `Id<K>` / `Node` handles |
| `eml/arity.cuh` | `rewrite::ArityOf<Op>` / `KindsAllowed<Op>` specializations |
| `eml/dispatch.cuh` | `visit_expr` kind-visitor (compile-time exhaustiveness checked) |
| `tt/kinds.cuh` | TT kind tags (parallel to EML, sharing indexed `Var`) + `Kinds` tuple + priority table |
| `tt/expr.cuh` | TT runtime `Expr` / `Id<K>` / `Node` handles (parallel to EML's) |
| `tt/arity.cuh` | `rewrite::ArityOf` / `KindsAllowed` / `IsCommutative` specializations for TT's ops |
| `tt/dispatch.cuh` | `visit_expr` kind-visitor over `syntax::tt::Kinds` |

### Kernel TUs + shared runtime

| File | Role |
| --- | --- |
| `rewrite_search_kernel.cuh` | Shared search loop (Basis/Runtime template) |
| `rewrite_kernel_config.cuh` | `POOL_SIZE`, `MAX_LEAVES`, `INTERN_CAP`, `HYLO_STACK_SIZE` |
| `backend/gpu/pool_machine.cuh` | `FlatPool<Policy>`, `intern_unary`, `intern_binary`, `intern_for<Op>`, `set_overflow`; per-basis `pool.cuh` generates `State` and `init_state` |
| generated search-basis header | Leaf alphabet, basis `combine`, `Target` dispatch |
| `kernel_pilot_fingerprint.cuh` | Basis-generic `pool_subtree_hash` + pilot implementation template |
| `kernel_frontier.cuh` | Frontier implementation template |
| generated `kernel_<base>_search_<policy>` TU | search kernel entries (`search_kernel_<base>_<policy>_vars<N>_batched`) |
| generated `kernel_<base>_pilot_<policy>` TU | pilot kernel entries (`pilot_fingerprint_kernel_<base>_<policy>_vars<N>_batched`) |
| generated `kernel_<base>_frontier` TU | frontier kernel entries (`frontier_join_kernel_<base>_arity<N>`) |
| generated `kernel_<base>_frontier_fp64` TU | Scheme A frontier entries (`frontier_join_kernel_<base>_arity<N>_fp64`, feature `scheme-a`) |
| `kernel_scatter_ep.cu` | Radix scatter entries (`scatter_kernel_{naive,warp_aggregated,count_only,scatter_offsets}`) |

### Tests

| File | Role |
| --- | --- |
| `tests/intern_invariants.rs` | Rust reference port verifying pool invariants I1–I3 |
| `tests/compute_primitives.rs` | Exhaustive property verification for `RatAdd_<Rat>/Sub/Mul/Neg` over `|num|, |denom| ≤ 64` |
| `tests/audit_negatives.rs` + `tests/audit_negatives/` | Compiles broken theory fragments with nvcc; asserts expected audit errors |
| `tests/kernel_hash_crosscheck.rs` | GPU vs CPU 128-bit FNV-1a fingerprint cross-check |
| `tests/rule_tracing_e2e.rs` | Rebuilds with `--features rule-tracing`, exercises rule-firing printf pipeline |
| `tests/ptx_invariants.rs` | Inspects compiled PTX blobs (no GPU required) |
| `tests/renderer_witness.rs` + `tests/renderer_witness/` | nvcc-compiles a host driver that exercises MeasureReport / CostReport at runtime; greps stdout for expected substrings |
| `tests/tt_theory_audits.rs` + `tests/tt_theory_audits/` | nvcc-compiles TT's audit block standalone; verifies theory and backend-shape audits outside the full kernel build |
| `tests/tt_search_basis.rs` + `tests/tt_search_basis/` | nvcc-compiles and launches a small TT runtime driver; checks T-basis identities, target construction, search leaf alphabets, witness mapping, and TT commutative canonicalization on a CUDA device |

### Build

`build.rs` compiles one search and pilot PTX/CUBIN pair per registered
kernel basis and leaf policy, plus one frontier pair per basis and the
checked-in scatter TUs. Runtime launchers load the embedded CUBIN by default
to avoid driver PTX JIT; PTX remains
available for invariants and explicit `KERNEL_PTX_*` debug overrides.
With `--features scheme-a`, the script adds an extra PTX/CUBIN pair for
the 64-bit frontier variant:

| Source | PTX env var | CUBIN env var |
| --- | --- | --- |
| generated EML minimal search TU | `GPU_SEARCH_KERNEL_EML_SEARCH_MINIMAL_PTX` | `GPU_SEARCH_KERNEL_EML_SEARCH_MINIMAL_CUBIN` |
| generated EML full search TU | `GPU_SEARCH_KERNEL_EML_SEARCH_FULL_PTX` | `GPU_SEARCH_KERNEL_EML_SEARCH_FULL_CUBIN` |
| generated TT minimal search TU | `GPU_SEARCH_KERNEL_TT_SEARCH_MINIMAL_PTX` | `GPU_SEARCH_KERNEL_TT_SEARCH_MINIMAL_CUBIN` |
| generated TT full search TU | `GPU_SEARCH_KERNEL_TT_SEARCH_FULL_PTX` | `GPU_SEARCH_KERNEL_TT_SEARCH_FULL_CUBIN` |
| generated EML minimal pilot TU | `GPU_SEARCH_KERNEL_EML_PILOT_MINIMAL_PTX` | `GPU_SEARCH_KERNEL_EML_PILOT_MINIMAL_CUBIN` |
| generated EML full pilot TU | `GPU_SEARCH_KERNEL_EML_PILOT_FULL_PTX` | `GPU_SEARCH_KERNEL_EML_PILOT_FULL_CUBIN` |
| generated TT minimal pilot TU | `GPU_SEARCH_KERNEL_TT_PILOT_MINIMAL_PTX` | `GPU_SEARCH_KERNEL_TT_PILOT_MINIMAL_CUBIN` |
| generated TT full pilot TU | `GPU_SEARCH_KERNEL_TT_PILOT_FULL_PTX` | `GPU_SEARCH_KERNEL_TT_PILOT_FULL_CUBIN` |
| generated EML frontier TU | `GPU_SEARCH_KERNEL_EML_FRONTIER_PTX` | `GPU_SEARCH_KERNEL_EML_FRONTIER_CUBIN` |
| generated TT frontier TU | `GPU_SEARCH_KERNEL_TT_FRONTIER_PTX` | `GPU_SEARCH_KERNEL_TT_FRONTIER_CUBIN` |
| generated EML fp64 frontier TU | `GPU_SEARCH_KERNEL_EML_FRONTIER_FP64_PTX` | `GPU_SEARCH_KERNEL_EML_FRONTIER_FP64_CUBIN` (feature `scheme-a`) |
| generated TT fp64 frontier TU | `GPU_SEARCH_KERNEL_TT_FRONTIER_FP64_PTX` | `GPU_SEARCH_KERNEL_TT_FRONTIER_FP64_CUBIN` (feature `scheme-a`) |
| `src/kernel_scatter_ep.cu` | `GPU_SEARCH_KERNEL_SCATTER_PTX` | `GPU_SEARCH_KERNEL_SCATTER_CUBIN` |

`LIBRARY_PRIMITIVE_COUNT` is extracted from
`rewrite/computes.cuh` and passed to the Rust side so the test
manifest in `tests/compute_primitives.rs` can refuse to compile
until a matching semantic test ships for every new primitive.
`CARGO_FEATURE_RULE_TRACING=1` feeds `-DKERNEL_TRACE_RULES` into
the per-TU nvcc invocation. Parallel compilation is the default;
`GPU_SEARCH_SERIAL_NVCC=1` serializes for debugging.

## Appendix C: Rule inventory

This appendix enumerates every rule in `theory/eml/theory.cuh`
with its meta::Tag and classification. Every rule classifies to a
named category.

### Rule counts

| Op | Body rules | Of which Scoped | Undef prop | Terminal | Notes |
| --- | ---: | ---: | :---: | :---: | --- |
| `Mul` | 16 | 3 (FiniteDomain) | yes | yes | Inf × {Inf, 0, Rat-signed, Var}, `mul_rat_rat`, identity, absorber, -1 bridge, Recip inverse cancel |
| `Sub` | 17 | 0 | yes | yes | Rat × Rat, Inf cases, `sub_self`, zero shortcuts, nested-Sub simplifications, `sub_ln_ln` |
| `Add` | 9 | 0 | yes | yes | Rat × Rat, Inf cases, identity, `add_inverse`, Sub(0,X) compose (two orderings), `add_ln_ln` |
| `Ln` | 7 | 0 | — | yes | `ln_exp`, Undef/NegInf/PosInf/One/Zero/RatNegative special values |
| `Exp` | 5 | 0 | — | yes | `exp_ln`, Undef/NegInf/PosInf/Zero special values |
| `Recip` | 8 | 0 | — | yes | `recip_recip`, Undef/±Inf/Zero/One/-1 special values, `recip_mul` distribution |

Plus three `UndefPropagation` rules (one each for Mul/Sub/Add,
`Scoped<HasUndef>`) and six `Terminal<Op>` constructors.
`add_self` (`Add(x, x)`) was removed because the framework
encoding normalized to `Mul(1, x)` which simplifies to `x` via
`mul_identity` rather than the arithmetically correct `2x`;
`Add(x, x)` now falls through to `Terminal<Add>` and stays as
`Add(x, x)`, which is semantically safe.

### Pattern catalog

| Pattern | Classification | Framework representation |
| --- | --- | --- |
| Undef propagation (Mul, Add, Sub) | `Propagation<Op, Undef, CanonUndef>` | `Scoped<HasUndef, Rule<Shape<Op, Var<0>, Var<1>>, Return<Canonical<CanonUndef>>, ...>>` |
| `MulCase<Rat, Rat>` constant | `ConstantEval<Mul, computes::RatMul_<Rat>>` | `Rule<Shape<Mul, RatVar<0>, RatVar<1>>, Return<Compute<computes::RatMul_<typename T::Rat>, Ref<0>, Ref<1>>>, ...>` |
| `Mul(1, x) → x` (covers both orderings) | `Identity<Mul, LeftSide, CanonRatOne>` | `Rule<Shape<Mul, Exactly<CanonRatOne>, Var<0>>, Return<Ref<0>>, ...>` |
| `Mul(0, x) → 0` (finite, covers both orderings) | `Absorber<Mul, LeftSide, CanonRatZero, CanonRatZero>` | `Scoped<FiniteDomain, Rule<..., Return<Canonical<CanonRatZero>>, ...>>` |
| `Mul(-1, x) → Sub(0, x)` (covers both orderings) | `NegationInteraction<NegEncoding, Mul, Build<Sub, Zero, Ref<0>>>` | `Rule<Shape<Mul, RatLit<Rat, -1>, Var<0>>, Normalize<Build<Sub, Canonical<CanonRatZero>, Ref<0>>>, ...>` |
| `x * Recip(x) → 1` (canonical form; post-intern Var precedes Recip) | `InverseCancel<Mul, Recip, LeftSide, CanonRatOne>` | `Rule<Shape<Mul, Var<0>, Shape<Recip, Var<0>>>, Return<Canonical<CanonRatOne>>, ...>` |
| `Recip(Mul(a, b))` | `Distribution<Recip, Mul>` | `Rule<Shape<Recip, Shape<Mul, Var<0>, Var<1>>>, Normalize<Build<Mul, Normalize<Build<Recip, Ref<0>>>, Normalize<Build<Recip, Ref<1>>>>>, ...>` |
| `Ln(Exp(x)) → x` | `InversePair<Ln, Exp>` | `Rule<Shape<Ln, Shape<Exp, Var<0>>>, Return<Ref<0>>, ...>` |
| `Exp(Ln(x)) → x` | `InversePair<Exp, Ln>` | analogous |
| `Recip(Recip(x)) → x` | `InversePair<Recip, Recip>` | analogous; drives `has_unwrap_rule<Recip>` |
| `Add(Ln a, Ln b)` | `Homomorphism<Add, Mul, Ln, Inward>` | `Rule<Shape<Add, Shape<Ln, Var<0>>, Shape<Ln, Var<1>>>, Normalize<Build<Ln, Normalize<Build<Mul, Ref<0>, Ref<1>>>>>, ...>` |
| `Sub(Ln a, Ln b)` | `HomomorphismWithInv<Sub, Mul, Ln, Recip>` | `Rule<..., Normalize<Build<Ln, Normalize<Build<Mul, Ref<0>, Normalize<Build<Recip, Ref<1>>>>>>>, ...>` |
| `Sub(x, Sub(0, y)) → Add(x, y)` | `NegationCompose<NegEncoding, Sub>` | `Rule<Shape<Sub, Var<0>, Shape<Sub, Exactly<CanonRatZero>, Var<1>>>, Normalize<Build<Add, Ref<0>, Ref<1>>>, ...>` |
| `Add(Sub(0, x), y) → Sub(y, x)` (covers both orderings) | `NegationInteraction<NegEncoding, Add, Build<Sub, Ref<1>, Ref<0>>>` | analogous |
| `Add(x, Sub(0, x)) → 0` (non-linear) | `NegationInteraction<NegEncoding, Add, Return<Canonical<CanonRatZero>>>` | `Rule<Shape<Add, Var<0>, Shape<Sub, Exactly<CanonRatZero>, Var<0>>>, Return<Canonical<CanonRatZero>>, ...>` |
| `Sub(x, x) → 0` | `SelfResult<Sub, Canonical<CanonRatZero>>` | `Rule<Shape<Sub, Var<0>, Var<0>>, Return<Canonical<CanonRatZero>>, ...>` |
| Terminal intern | `TerminalConstructor<Op>` | `Terminal<Op>` |

**Note on mirror collapse.** Under the semantic child ordering
(Part I), commutative operators canonicalize their children at
intern time. Rules marked "covers both orderings" fire on both
input orders because post-intern both produce the same canonical
shape.

### Rule classification vocabulary

For doc cross-references:

- **Universal rule.** Applies across all operators of a given
  arity (e.g., undef propagation). Lives in a shared `Seq`
  prepended to each operator's program.
- **Reusable algebraic rule.** Instance of a named classification
  (`Identity`, `Absorber`, `InverseCancel`, `SelfResult`,
  `InversePair`, `Homomorphism`, `HomomorphismWithInv`,
  `Distribution`).
- **Constant evaluation rule.** `ConstantEval<Op, F>` where `F`
  is one of `rewrite::computes::*`.
- **Domain-refined rule.** An algebraic rule that holds only in a
  subset of kind pairs. Wrapped in `Scoped`.
- **Encoding-interaction rule.** `NegationInteraction` or
  `NegationCompose`; fires only when the theory declares an
  encoding.
- **Terminal rule.** Unconditional fallback: intern the node
  as-is. Always last.
