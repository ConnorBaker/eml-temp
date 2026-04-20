# GPU Rewrite Kernel: Abstraction Design

This is the living design document for the GPU search kernel's abstraction
layers. It captures: (a) the refactor that landed; (b) the commitment to a
specific canonical form and reduction measure for the EML basis; (c) the
four-layer architecture (syntax / rewrite library / GPU backend / EML theory);
(d) the library's DSLs, normalization, classification, shape extraction,
and audit machinery; (e) the backend's `Lower` interface and synthesized
continuation registry; (f) the theory's declarations and audit block;
(g) the categorical destination; (h) the adversarial analysis.

The framework lives inside `crates/gpu-search/src/` but in separate
directories mirroring its layers, so a future extraction of the `rewrite::`
library to a standalone crate is a physical move, not a redesign.

## Constraints

- **Single basis per binary.** We compile one kernel per basis; coexistence
  of multiple bases in one translation unit is not a goal.
- **Compile-time erasure.** All abstraction machinery resolves at template
  instantiation time. The generated PTX must match — within inliner noise —
  what a hand-written specialized kernel would produce.
- **Exact symbolic reasoning.** No floating-point arithmetic, no
  approximations. The kernel does structural term rewriting; every hit is
  exact.
- **Correct-by-construction.** Missing cases, missing implementations, and
  silent fall-throughs are compile errors, not runtime bugs.
  `__builtin_unreachable` paths that depend on author vigilance are
  avoided. Remaining unreachables are guarded by structural invariants
  (e.g., an index is in range by construction through `static_assert`).
- **Closed DSL.** Every construct authors write is built from
  library-provided primitives plus structural combinators. No
  author-written `apply` body, no author-written predicate body, no
  per-rule opaque mechanism. `Compute` takes one of
  `rewrite::computes::*` (or a `Compose` over them); `Where` /
  `Satisfies` take one of `rewrite::predicates::*` (or a boolean
  combinator). The remaining runtime trust base is the pool layer
  (`intern_for<Op>` in `flat_pool_machine.cuh`), whose invariants are
  named and CI-property-tested, not ad-hoc.
- **Layered.** Syntax, rewrite library, backend, and theory live in
  separate directories, separate namespaces, and separate type languages.
  A theory's rewrites are not properties of syntax tags.

## Status snapshot

| Piece | State |
| --- | --- |
| Type-list `Alg` / `Kont` / `Target` + generated dispatch | Landed (Part I). |
| `AlgC` / `KontC` / `EmlTargetC` concept audits | Landed. |
| Canonical-form commitment (Part II) | Adopted. |
| Four-layer architecture (Part III) | Adopted. |
| Rewrite library — AST, DSL, normalization, classification, shape extraction, audits (Part IV) | Planned; atomic drop. |
| Synthesized Kont registry replacing hand-coded tags (Part V) | Part of the atomic drop. |
| `InterpretForStatic` scaffold (docs / egglog / measure checker) | API reserved; no consumer at landing. |

Baseline performance (mul K=17, sm_89) is 77 ms / 37 regs / 82% occupancy.
Every abstraction step must preserve this envelope, verified with `ncu`
and `cargo bench -p tree-search` before/after.

---

## Part I: The refactor that landed

Pre-refactor, three places in the kernel relied on `__builtin_unreachable`
default arms after plain `enum`-valued switches:

1. `Alg` (`RECIP / MUL / SUB / ADD`) dispatched in `hylo` via `switch (alg)`.
2. `Kont` (`K_LN / K_MUL / K_RECIP_MUL / K_MUL_LN / K_NEG`) in the hylo
   unwind loop.
3. `Target` (`EXP / LN / NEG / ...`) in `build_target`.

All three would silently `__builtin_unreachable` on a missing arm.

For each, we replaced the plain enum + switch with:

- A tuple of tag structs (`Algs = std::tuple<AlgRecip, AlgMul, AlgSub, AlgAdd>`).
- Each tag carries a static `apply(...)` (or `build(...)`) with a signature
  mandated by a concept (`AlgC`, `KontC`, `EmlTargetC`).
- A `static_assert` fold over the tuple enforces every listed tag satisfies
  the concept.
- Runtime dispatch is a template-generated recursive `if`-chain over the
  tuple that compiles down to the same jump table as the original switch.

Construction flipped from value-level to type-level:
`tail(Alg::SUB, x, y)` → `tail<AlgSub>(x, y)`,
`call(Alg::RECIP, x, K_MUL_LN, saved)` → `call<AlgRecip, KontMulLn>(x, saved)`.

Every `Kont` handler returns a `Decision` with unified semantics (`DONE` /
`TAIL` / `CALL`). The `hylo` body collapsed to one switch inside a single
`for(;;)`:

```cpp
Expr hylo(State* s, Alg initial_alg, Expr a, Expr b = {}) {
    Frame conts[HYLO_STACK_SIZE];
    int sp = 0;
    Decision d = alg_dispatch(s, initial_alg, a, b);
    for (;;) {
        switch (d.kind) {
            case Decision::TAIL: d = alg_dispatch(s, d.alg, d.val, d.arg2); break;
            case Decision::CALL: {
                if (sp >= HYLO_STACK_SIZE) [[unlikely]] { s->overflow = true; return EXPR_UNDEF; }
                conts[sp++] = {d.cont, d.saved};
                d = alg_dispatch(s, d.alg, d.val, d.arg2);
                break;
            }
            case Decision::DONE: {
                if (sp == 0) return d.val;
                Frame f = conts[--sp];
                d = kont_dispatch(s, f.k, d.val, f.saved);
                break;
            }
        }
    }
}
```

### Verification at landing

- PTX compile: clean.
- `cargo build --release -p tree-search --features gpu`: clean.
- `cargo test`: 3/3 (bytecode tests).
- `search 17 mul --gpu`: 8 hits at K=17, identical to baseline.
- `bench mul --max-k 17 --runs 3`: 77.95 ms, 37 regs, 82% occupancy, 74%
  L1, 100% L2 — within noise of the 77 ms / 38 reg / 82% baseline.

### What this does not address

The control-flow layer is clean. The *simplification rules themselves* —
the case specializations inside `MulCase`, `SubCase`, etc. — are still
hand-written per kind-pair. Common algebraic properties (identity,
absorber, inverse cancellation) are repeated across operators.
Context-dependent rules live in different specializations picked by
`requires` clauses but the underlying semantic equation is never named.
The rest of this document addresses that layer.

---

## Part II: Canonical form and reduction measure

Before specifying the rewrite framework, we fix the canonical form of the
EML basis and the reduction measure rewrites are expected to decrease.
These commitments are what the framework encodes; it cannot derive them.

### The EML canonical form

Logarithms canonicalize *inward*. The existing rules establish this:

| Existing rewrite | Location | Direction |
| --- | --- | --- |
| `Add(Ln a, Ln b) → Ln(Mul(a, b))` | `eml_rewrite_theory.cuh:446-448` | inward |
| `Sub(Ln a, Ln b) → Ln(Mul(a, Recip(b)))` | `eml_rewrite_theory.cuh:394-396` | inward |
| `Ln(Exp x) → x` | `eml_rewrite_theory.cuh` | peel |
| `Exp(Ln x) → x` | `eml_rewrite_theory.cuh` | peel |

The opposite orientation (`Ln(Mul a b) → Add(Ln a, Ln b)`) does not fire.
These are mathematically equivalent equations; the rewrite system commits
to one direction, recorded as part of each rule's computed classification
(Part IV).

### Canonical child ordering for commutative operators

Commutative operators canonicalize their children's order at intern time
by **semantic priority**, not pool index. Priority is a total order on
kinds:

| Priority band | Kinds |
| --- | --- |
| 0–2 (special) | `Undef`, `NegInf`, `PosInf` |
| 3 (literals) | `Rat` |
| 4–5 (variables) | `Var0`, `Var1` |
| 10+ (compound) | `Recip`, `Ln`, `Exp`, `Mul`, `Sub`, `Add`, ... |

Within a band, tie-breaks are deterministic and stateless (Rat literals
compare by value; Vars by index; compound expressions by a structural
hash). The ordering depends only on the structure of the Exprs, not on
their allocation order.

Consequence: `Mul(1, x)` and `Mul(x, 1)` both canonicalize to `Mul(1, x)`
because `Rat` has priority 3 and `Var0` has priority 4. Rules author in
the canonical form only — `Shape<Mul, Exactly<One>, Var<0>> → Return<Ref<0>>`
covers both input orderings. The mirror pairs that a pool-index ordering
would force disappear.

This is a change from the prior kernel's commutative canonicalization
(which sorted by pool index). The commutative-child sort happens inside
`intern_for<Op>` for every commutative `Op`; see Part V for the
implementation.

### Basis encodings

Some rewrites exist because the EML basis lacks a primitive. Negation
has no operator; it is encoded as `Sub(0, x)`. Rather than treat this as
a one-off escape hatch, the theory declares the encoding once at the
theory level:

```cpp
using NegationEncoding = rewrite::encoding::Negation<
    /*Form=*/ match::Shape<Sub, match::Exactly<CanonRatZero>, match::Var<0>>,
    /*InverseOp=*/ Add
>;
```

With this declaration, the library structurally classifies rules
involving the encoding (`NegationInteraction`, `NegationCompose`) and
audits the theory's rule set for consistency with the declaration
(Part VII). Distribution rules like `Recip(Mul(a, b)) → Mul(Recip(a), Recip(b))`
are not encodings but genuine algebraic properties; they classify as
`Distribution<Recip, Mul>`.

### Reduction measure

The framework commits to **node count** as the primary reduction measure
for termination.

- **Strict contractions.** `Identity`, `Absorber`, `SelfResult`,
  `InverseCancel`, `InversePair`. Each strictly decreases node count; the
  library infers this from the classification.
- **Structural rearrangements.** `Homomorphism` / `HomomorphismWithInv`
  rewrites preserve node count but decrease a secondary measure (the
  number of top-level non-`Ln` operators).
- **Encoding-interaction rewrites.** `NegationCompose` /
  `NegationInteraction` are classified as measure-preserving bridges
  within the declared encoding. Non-cyclicity is structural (the
  rewritten shape does not contain the encoding's form as a subpattern).

Every classification implies a reduction-measure class; authors neither
assert nor override the measure. A future `MeasureInterp` (Part VIII)
verifies each classification's measure is consistent with its `Match →
Action` node-count change.

### Confluence

The current rule set is confluent by author construction. The framework
does not check confluence statically. Conflict detection
(`NoConflictingRules`) catches the most common violation: two rules with
equivalent normalized matches, overlapping scopes, and different
classifications. For semantic confluence we rely on the CPU-side fuzzer
and the overflow counter in the kernel.

---

## Part III: Architecture — four layers

The system splits into four namespaces and four directories with strict
concept boundaries. The backend and theory each have a generic shell and
an EML-specific inner directory, but the layering is:
**syntax → rewrite library → backend → theory** with dependencies flowing
rightward only.

```
crates/gpu-search/src/
├── syntax/                         # namespace: syntax::
│   └── eml/                        # namespace: syntax::eml::
│       [pure kind tags (Mul, Ln, Rat, ...) + ArityOf / KindsAllowed
│        specializations — no theory, backend, or rewrite dependency]
│
├── rewrite/                        # namespace: rewrite::
│   [AST, DSL, normalization, classification, shape extraction,
│    interpreter scaffolds, audits, named errors — basis-agnostic,
│    backend-agnostic; consumes syntax::]
│
├── backend/                        # namespace: backend::
│   └── gpu/                        # namespace: backend::gpu::
│       │  [generic GPU runtime templates: DecisionT, SavedFrameN,
│       │   TreeKont, generic dispatch machinery —
│       │   theory-independent; consumes rewrite::]
│       └── eml/                    # namespace: backend::gpu::eml::
│           [EML-specific: Algs registry, SupportedShapes, concrete
│            Decision / SavedFrame / Konts aliases, Lower specializations
│            that reference theory::eml / syntax::eml types, EmlBackend
│            aggregate — consumes rewrite::, backend::gpu::, theory::eml::,
│            syntax::eml::]
│
├── theory/                         # namespace: theory::
│   └── eml/                        # namespace: theory::eml::
│       [EmlTheory::ProgramFor<Op> declarations, NegationEncoding,
│        domains, canonical seeds, Compute types with test vectors,
│        audit block — consumes rewrite:: and syntax::eml::
│        (re-exports kinds via namespace-level `using`)]
│
├── flat_pool_machine.cuh           # pool + intern (unchanged)
├── rewrite_search_kernel.cuh       # generic search loop (unchanged)
├── kernel_search.cu                # kernel entry: search (baseline)
├── kernel_pilot.cu                 # kernel entry: pilot (fingerprints)
└── kernel_frontier_ep.cu           # kernel entry: frontier-DP join
```

### Layer responsibilities

**`rewrite::` library** owns the algebra, normalization, classification,
shape extraction, and audit machinery. It is **backend-agnostic**:
no reference to `State*`, `Decision`, `hylo`, or any GPU-specific
machinery appears in `rewrite::`. Two customization points bridge to
concrete backends without naming them: `BackendRatIntern<StateT>`
(theory supplies `intern_rat`) and `BackendInternFor<StateT>` (theory
supplies an arity-polymorphic `for_op<Op>`). The library is a
candidate for extraction to a standalone crate once a second consumer
materializes.

Syntax-layer references (kind tags like `syntax::eml::Rat` as
`input_kinds` / `output_kind` aliases on Compute primitives) ARE
permitted: "which kinds a primitive consumes" is inherent syntax
information. What's forbidden is function-signature dependence on
specific `ExprT` or `StateT` types — those always flow as deduced or
explicit template parameters so the library stays basis-neutral. A
fully syntax-decoupled library would require per-theory kind
universes and is out of scope for the initial drop.

**`backend::gpu::`** owns the generic GPU runtime: `Decision`, `hylo`,
`Alg` dispatch, the generic continuation machinery (`TreeKont`), and the generic `kont_dispatch`. It consumes `rewrite::`
AST and shape-tag types but names no theory-specific types. This layer
is (mostly) theory-portable: a second basis using the same GPU runtime
would reuse it.

**`backend::gpu::eml::`** is the thin theory-specific backend layer
that instantiates the generic machinery for EML. It declares
`SupportedShapes` (whose entries reference `theory::eml::*` types),
specializes `Lower<ShapeTag>` for the shapes the EML theory uses, and
exposes an `EmlBackend` aggregate type with the handler bundle
(`MatchAppliesAt`, `MatchExtractBindings`, `MatchValueCheck`, `Lower`)
that `InterpretForRuntime` consumes. This is where the backend's and
theory's type universes meet; keeping it physically isolated prevents
the generic GPU runtime from accumulating per-theory includes.

**`theory::eml::`** owns the basis declarations: `EmlTheory::ProgramFor<Op>`
for each operator, the `NegationEncoding` declaration, domain and
canonical seed definitions, `Compute` types with `consteval`-verified
test vectors, and the audit block of `static_assert`s that proves the
theory is internally consistent and covered by the backend.

**`syntax::eml::`** is the syntax layer: pure kind tags
(`Mul`, `Ln`, `Rat`, etc.) plus `rewrite::ArityOf<Op>` specializations.
Syntax has no rewrite content, no backend content, no theory content.
Theory and backend `using`-import the tags they need from `syntax::eml::`
(e.g., `theory::eml` aliases them via `using syntax::eml::Mul;` at
namespace scope). The convention throughout the examples: unqualified
`Mul` / `Sub` / `Ln` / etc. inside `theory::eml::` or `backend::gpu::eml::`
scopes refer to the `syntax::eml::` declarations.

**`flat_pool_machine.cuh`** and the kernel-level files are unchanged
runtime primitives.

### Cross-layer handshakes

The four layers communicate through a small set of compile-time
interfaces:

- `rewrite::ArityOf<Op>` — syntax provides; library consumes for
  arity-polymorphic machinery.
- `rewrite::shapes::*` — library vocabulary for lowering shapes; backend
  whitelists its `SupportedShapes`; library's `BackendCoversTheory`
  audits coverage.
- `backend::gpu::eml::Lower<ShapeTag>::emit` — backend provides; library's
  runtime interpreter invokes.
- `rewrite::CanonicalProgramFor_t<Theory, Op>` — library computes from
  the theory's `ProgramFor<Op>`; all audits and interpreters consume
  through this alias, never through raw `ProgramFor`.

---

## Part IV: The rewrite library

### The three ASTs

Three parallel free algebras, each with a library-provided AST,
normalization pass, and concept set.

**Program** — the control/combinator layer:

```cpp
namespace rewrite {
    template <class... Rs>           struct Seq      {};  // ordered first-match
    template <class Domain, class R> struct Scoped   {};  // applicability filter
    template <class Guard, class R>  struct Guarded  {};  // runtime predicate gate
    template <class M, class A, class Meta = DefaultMeta>
                                     struct Rule     {};
    template <class Op>              struct Terminal {};  // unconditional fallback
}
```

Grammar: `Program ::= Seq(Program*) | Scoped(D, P) | Guarded(G, P) |
Rule(M, A, Meta) | Terminal(Op)`. An operator's rewrite behavior is one
Program.

**Match** — pattern recognition:

```cpp
namespace rewrite::match {
    template <int N>                    struct Var       {};
    template <class K>                  struct AnyKind   {};
    template <class Seed>               struct Exactly   {};
    template <class K, auto V>          struct RatLit    {};
    template <class Op, class... Ps>    struct Shape     {};  // arbitrarily nestable
    template <int M, int N>             struct SameId    {};  // linearity constraint
    template <class Pred>               struct Where     {};  // structural predicate leaf
    template <int N, class Pred>        struct Satisfies {};  // predicate on bound var
}
```

The DSL is closed. Arbitrary nesting of `Shape` is allowed. Linearity on
shared `Var<N>` indices is enforced at compile time during normalization.
`Where` and `Satisfies` take predicate types satisfying `PredicateC` —
a typed callback contract, not an opaque escape.

#### Match: compile-time vs. runtime evaluation

Match evaluation splits into two phases. The compile-time phase
determines *applicability*: given an operator and its child kinds as
template parameters, can this rule's structural skeleton possibly fire?
The runtime phase extracts and checks values.

| Construct | Evaluated at | Semantics |
| --- | --- | --- |
| `Shape<Op, Ps...>` outer | compile-time | `Op` equals the current operator; arity matches |
| `Shape<_, Ps...>` child positions | compile-time | each `Pi` structurally matches its positional child kind |
| `AnyKind<K>` | compile-time | child's kind-type equals `K` |
| `Var<N>` | compile-time (binding) | unconditional; binds the child Expr into `Bindings[N]` |
| `Exactly<Seed>` | runtime | bound Expr handle equals the seed's declared Expr |
| `RatLit<K, V>` | compile + runtime | compile-time kind equals `K`; runtime pool value equals `V` |
| `SameId<M, N>` | runtime | `Bindings[M] == Bindings[N]` (handle identity, post-intern) |
| `Where<Pred>` | compile + runtime | `Pred` is a structural predicate expression over library primitives; the library interprets its tree against `Bindings` |
| `Satisfies<N, Pred>` | compile + runtime | same, applied to `Bindings[N]` |

This split drives the handler contracts on the backend side
(`MatchAppliesAt` / `MatchExtractBindings` / `MatchValueCheck`,
specified in Part V). Compile-time checks run via `if constexpr` in
`InterpretForRuntime`'s Seq walk; rules whose skeleton can't match are
discarded before code generation and contribute no runtime cost.

**Expression / Action** — RHS construction, split from control strategy:

```cpp
namespace rewrite::expr {
    template <int N>                   struct Ref       {};  // Nth bound Match var
    template <class Seed>              struct Canonical {};  // declared canonical constant
    template <class Op, class... Args> struct Build     {};  // construct Op(args...)
    template <class Prim, class... Args>
                                       struct Compute   {};  // computation over library primitives
}

namespace rewrite::action {
    template <class E> struct Return    {};  // result is E; no further rewriting
    template <class E> struct Normalize {};  // result is E; re-enter simplifier on it
}
```

`Compute<Prim, Args...>` requires `Prim` to be a member of
`rewrite::computes::*` (the library-provided primitive vocabulary) or a
`Compose<Outer, Inner...>` over them. Authors cannot supply an arbitrary
type with an `apply` body (see "Compute: primitive vocabulary" below).

The expression algebra is reusable across interpreters; the action wrapper
encodes the operational strategy. The split keeps `expr::` interpretable
by interpreters (docs, egglog) that don't care about control flow.

### Signature and arity

Arity is a first-class syntactic property. The signature is minimal:
operators and their arities.

```cpp
namespace rewrite {
    struct nullary_t {};
    struct unary_t   {};
    struct binary_t  {};
    // future: template <size_t N> struct n_ary_t {};

    template <class Op> struct ArityOf;       // specialized per operator (in syntax)
    template <class Op> struct KindsAllowed;  // specialized per operator: std::tuple of
                                              // kinds each child position may take

    // Aggregates ops + the derived kind universe (union of per-op child kinds).
    template <class... Ops>
    struct Signature {
        using ops   = std::tuple<Ops...>;
        using kinds = typename detail::union_of_t<
            typename KindsAllowed<Ops>::type...>;  // deduplicated union
    };
}
```

`ArityOf<Op>` and `KindsAllowed<Op>` specializations live in
`syntax/eml/arity.cuh`:

```cpp
namespace rewrite {
    template <> struct ArityOf<syntax::eml::Mul>   { using type = binary_t; };
    template <> struct ArityOf<syntax::eml::Sub>   { using type = binary_t; };
    template <> struct ArityOf<syntax::eml::Add>   { using type = binary_t; };
    template <> struct ArityOf<syntax::eml::Ln>    { using type = unary_t;  };
    template <> struct ArityOf<syntax::eml::Exp>   { using type = unary_t;  };
    template <> struct ArityOf<syntax::eml::Recip> { using type = unary_t;  };

    // The kind universe each child position may take (for all ops, child
    // kinds are drawn from the same EML alphabet). Per-op specializations
    // let future ops carry sort-like restrictions without rebasing the kind
    // universe.
    template <class Op>
    struct KindsAllowed {
        using type = std::tuple<
            syntax::eml::Rat, syntax::eml::Var0, syntax::eml::Var1,
            syntax::eml::Undef, syntax::eml::NegInf, syntax::eml::PosInf,
            syntax::eml::Mul, syntax::eml::Sub, syntax::eml::Add,
            syntax::eml::Ln, syntax::eml::Exp, syntax::eml::Recip>;
    };
}
```

Seeds and sorts are intentionally not in the signature. Seeds are
theory-level canonical constants; sorts are not needed for the current
kernel. Both can be added later without breaking the signature contract.

### Normalization

`NormalizeRule` canonicalizes Match and Action jointly: `Var` indices are
renumbered to contiguous 0..N-1 in left-to-right traversal order,
preserving shared bindings; `Ref`s in the Action are renamed to match;
validation ensures every `Ref` targets a bound `Var`.

```cpp
namespace rewrite {
    template <class R>
    struct NormalizeRule {
        using M    = typename R::match;
        using A    = typename R::action;
        using Meta = typename R::meta;

        using VarMap = typename detail::collect_vars<M>::type;
        using NormM  = typename detail::rewrite_match<M, VarMap>::type;
        using NormA  = typename detail::rewrite_action<A, VarMap>::type;

        static_assert(detail::all_refs_bound_v<NormA, VarMap>,
                      "Action references a Var not bound by the Match");

        using type = Rule<NormM, NormA, Meta>;
    };

    template <class R>
    using NormalizeRule_t = typename NormalizeRule<R>::type;
}
```

`NormalizeProgram` flattens nested `Seq`, drops `Scoped<AnyDomain, P>`,
intersects nested scopes (`Scoped<D1, Scoped<D2, P>>` →
`Scoped<Intersect<D1, D2>, P>`), normalizes every contained Rule, and
enforces program invariants (exactly one `Terminal<Op>`, and it is last).

```cpp
namespace rewrite {
    template <class P>
    struct NormalizeProgram {
        using flattened = typename detail::flatten_seq<P>::type;
        using scoped    = typename detail::simplify_scope<flattened>::type;
        using type      = typename detail::normalize_rules<scoped>::type;

        static_assert(detail::terminal_is_last<type>::value,
                      "Terminal<Op> must be the last element of the outermost Seq");
        static_assert(detail::exactly_one_terminal<type>::value,
                      "Exactly one Terminal<Op> is permitted per program");
    };

    template <class Theory, class Op>
    using CanonicalProgramFor_t =
        typename NormalizeProgram<
            typename Theory::template ProgramFor<Op>::type>::type;
}
```

All downstream consumers — classification, audits, both interpreter
scaffolds — read `CanonicalProgramFor_t<Theory, Op>`. Raw `ProgramFor<Op>`
is never consumed directly. The compiler memoizes the instantiation per
translation unit.

### Classification

Classification is library-computed from the normalized `(Match, Action)`
pair. Author metadata is restricted to `name` (trace/debug) and
optional `priority` (ordering hint, semantically neutral). Nothing
load-bearing is author-declared.

#### Classification tag types

```cpp
namespace rewrite::classification {
    // Side for Identity, Absorber, InverseCancel's outer asymmetry.
    struct LeftSide  {};
    struct RightSide {};

    // Direction for Homomorphism orientation.
    struct Inward  {};  // Wrap(a) Outer Wrap(b) → Wrap(a Inner b)
    struct Outward {};  // reverse — not used in EML

    // Nesting for InverseCancel (which operand contains the Inv).
    struct LeftNested  {};  // Op(Inv(x), x)
    struct RightNested {};  // Op(x, Inv(x))
}
```

These carry no data; they are tag types used to parametrize the
classification family (`Identity<Op, Side, Seed>`,
`Homomorphism<..., Direction>`, `InverseCancel<..., Config>`, etc.).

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

*Homomorphism family:*

| Classification | LHS | RHS |
| --- | --- | --- |
| `Homomorphism<Outer, Inner, Wrap, Direction>` | `Shape<Outer, Shape<Wrap, Var<0>>, Shape<Wrap, Var<1>>>` (Inward) | `Normalize<Build<Wrap, Normalize<Build<Inner, Ref<0>, Ref<1>>>>>` |
| `HomomorphismWithInv<Outer, Inner, Wrap, Inv>` | same LHS | `Normalize<Build<Wrap, Normalize<Build<Inner, Ref<0>, Normalize<Build<Inv, Ref<1>>>>>>>` |
| `Distribution<Outer, Inner>` | `Shape<Outer, Shape<Inner, Var<0>, Var<1>>>` | `Normalize<Build<Inner, Normalize<Build<Outer, Ref<0>>>, Normalize<Build<Outer, Ref<1>>>>>` |

*Encoding family* (theory-parameterized; fires only if the theory
declares a `NegationEncoding`):

| Classification | Recognized pattern |
| --- | --- |
| `NegationInteraction<Enc, OuterOp, Rewrite>` | rules whose Match contains `Enc::form` as a subpattern |
| `NegationCompose<Enc, OuterOp>` | outer op applied to an encoded negation, producing a non-encoded result |

*Terminal and fallback:*

| Classification | Meaning |
| --- | --- |
| `TerminalConstructor<Op>` | `Terminal<Op>` — unconditional intern |
| `Rearrangement<NormalizedMatch, NormalizedAction>` | valid rewrite not fitting a named role; library still normalizes, conflict-checks, and lowers the rule |

`Rearrangement` is the principled catch-all. It is **not** an escape
hatch: the library has full structural access to the rule and can verify
everything except its algebraic role. The goal is to reach zero
`Rearrangement`s on the current rule set (see Appendix C).

#### Dispatch

`ClassifyRule<Theory, R>` is a priority template over the normalized rule:

```cpp
namespace rewrite {
    template <class Theory, class R>
    struct ClassifyRule {
    private:
        using NR = NormalizeRule_t<R>;

        static consteval auto classify() {
            if constexpr (detail::is_terminal_v<NR>)                     return detail::classify_terminal<NR>{};
            else if constexpr (detail::is_inverse_cancel_v<NR>)          return detail::classify_inverse_cancel<NR>{};
            else if constexpr (detail::is_inverse_pair_v<NR>)            return detail::classify_inverse_pair<NR>{};
            else if constexpr (detail::is_hom_with_inv_v<NR>)            return detail::classify_hom_with_inv<NR>{};
            else if constexpr (detail::is_homomorphism_v<NR>)            return detail::classify_homomorphism<NR>{};
            else if constexpr (detail::is_distribution_v<NR>)            return detail::classify_distribution<NR>{};
            else if constexpr (detail::is_neg_compose_v<Theory, NR>)     return detail::classify_neg_compose<Theory, NR>{};
            else if constexpr (detail::is_neg_interaction_v<Theory, NR>) return detail::classify_neg_interaction<Theory, NR>{};
            else if constexpr (detail::is_propagation_v<NR>)             return detail::classify_propagation<NR>{};
            else if constexpr (detail::is_absorber_v<NR>)                return detail::classify_absorber<NR>{};
            else if constexpr (detail::is_identity_v<NR>)                return detail::classify_identity<NR>{};
            else if constexpr (detail::is_self_result_v<NR>)             return detail::classify_self_result<NR>{};
            else if constexpr (detail::is_constant_eval_v<NR>)           return detail::classify_constant_eval<NR>{};
            else                                                         return detail::classify_rearrangement<NR>{};
        }

    public:
        using type = decltype(classify());
    };

    template <class Theory, class R>
    using ClassifyRule_t = typename ClassifyRule<Theory, R>::type;
}
```

Priority is most-specific-first: deeper structural patterns
(`InverseCancel`, `InversePair`, `HomomorphismWithInv`) come before their
simpler counterparts; theory-parameterized classifications precede the
generic fallback. A library-internal coverage audit confirms the
vocabulary is exhaustive for every synthetic (Op, seed-combo, ref-combo)
pattern up to a bound.

**Implementation note.** `src/rewrite/classify.cuh` implements this
dispatch via a lazy `first_with_type<Probe, Fallback>` chain that
resolves the OUTERMOST matching probe — functionally equivalent to
the `if constexpr` form above because the classifier predicates are
mutually exclusive. The `else` branches in the source read from
`classify_identity_*` (outermost) down to `classify_constant_eval`
(innermost), terminating at `fallback_rearrangement`. Adding a
category that overlaps an existing one requires inserting the probe
at the correct position in the chain.

#### Classification under scope

Classification captures the algebraic role of `(Match, Action)`; it does
not fold in the `Scoped<D, ...>` wrapper. A rule like
`Scoped<FiniteDomain, Rule<Shape<Mul, Exactly<Zero>, Var<0>>, Return<Canonical<Zero>>, ...>>`
classifies as `Absorber<Mul, LeftSide, CanonRatZero, CanonRatZero>`.
The scope is tracked separately via `ScopeOf<Program, Rule>`, which
walks up from the leaf to collect all enclosing `Scoped<D, ...>`
domains, intersecting them (defined below in "Scope extraction from
Programs").

Audits consult classification and scope jointly:

- `NoConflictingRules` compares classifications *and* requires the
  scopes to overlap (`Overlaps_v<S1, S2>`, see "Scope algebra" below).
- `CommutativeMonoid<Theory, Op>` requires `Identity<Op, LeftSide, _>`
  and `Identity<Op, RightSide, _>` to be present regardless of their
  scope. The natural reading is "this operator is a commutative monoid
  on whatever domain the identities are scoped to." If the identities
  are unconditional (`AnyDomain` scope), the monoid is total; if scoped,
  it's a monoid on the subdomain. A stricter
  `UnconditionalCommutativeMonoid<Theory, Op>` concept is available for
  callers that need the total-domain guarantee.
- `AbelianGroup<Theory, Op>` similarly requires an `InverseCancel`
  classification in the program; scope is reported but not required to
  match the identity's scope.

#### Commutative match canonicalization

The initial drop adopts the **semantic child ordering** commitment from
Part II. Commutative operators canonicalize their children's order at
intern time by kind-level priority (`Undef`/`NegInf`/`PosInf` < `Rat` <
`Var*` < compound ops). Rules are written in canonical form only; a
single `Shape<Mul, Exactly<One>, Var<0>>` covers both `Mul(1, x)` and
`Mul(x, 1)` because both canonicalize to the same interned node.

Mirror pairs in the prior pre-intern design collapse to single rules.
The rule inventory (Appendix C) drops ~6 entries under this change.
The `Mirror<R>` combinator once reserved for lifting authors out of
writing both sides is no longer needed and is not included.

Non-commutative operators (`Sub`, `Recip`, `Exp`, `Ln`) do not
canonicalize child order; their rules preserve the natural argument
positions.

### Scope algebra

Domains are compile-time predicates over arity + child-kind tuples.
Every domain satisfies `DomainC`:

```cpp
namespace rewrite {

template <class D>
concept DomainC = requires {
    typename D::tag;  // unique identity; used for equality in Intersect
} && requires {
    // Every domain declares `covers<Arity, Kinds>` as a constexpr bool.
    { D::template covers<unary_t, std::tuple<int>> } -> std::convertible_to<bool>;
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

    // Library default: intersection of two predicates conjoins them.
    template <class D1, class D2>
    struct Conjunction {
        using tag = Conjunction;
        template <class Arity, class Kinds>
        static constexpr bool covers =
            D1::template covers<Arity, Kinds> && D2::template covers<Arity, Kinds>;
    };
}

}
```

`Intersect<D1, D2>` is a library trait. It has library-level defaults
handling `AnyDomain` / `NeverDomain` / reflexivity; theories specialize
it for domain pairs known to be disjoint or otherwise simplifiable.
Pairs the theory doesn't specialize fall through to the `Conjunction`
default.

```cpp
namespace rewrite::domain {

template <class D1, class D2> struct Intersect { using type = Conjunction<D1, D2>; };

template <class D> struct Intersect<AnyDomain, D>    { using type = D; };
template <class D> struct Intersect<D, AnyDomain>    { using type = D; };
template <class D> struct Intersect<NeverDomain, D>  { using type = NeverDomain; };
template <class D> struct Intersect<D, NeverDomain>  { using type = NeverDomain; };
template <class D> struct Intersect<D, D>            { using type = D; };

template <class D1, class D2>
using Intersect_t = typename Intersect<D1, D2>::type;

}
```

**Emptiness and overlap.** The single mechanism theories use to declare
disjointness is specializing `Intersect<D1, D2>` to produce
`NeverDomain`. From that, the library derives:

```cpp
namespace rewrite::domain {
    template <class D>
    inline constexpr bool is_empty_v = std::is_same_v<D, NeverDomain>;

    template <class S1, class S2>
    inline constexpr bool Overlaps_v = !is_empty_v<Intersect_t<S1, S2>>;
}
```

Theories specialize `Intersect`, not `is_empty`. That keeps emptiness
and intersection in one vocabulary and avoids divergence between two
ways of declaring the same fact. `NormalizeProgram` drops any
`Scoped<D, P>` with `is_empty_v<D>` true; `NoConflictingRules` uses
`Overlaps_v<S1, S2>`. Because `Intersect` defaults to `Conjunction<D1, D2>`
(a non-empty type) when theories don't specialize, two scopes whose
disjointness the theory hasn't declared are treated as overlapping —
conservative, and catches conflicts the theory didn't anticipate.

### Scope extraction from Programs

Rules carry their scope implicitly through enclosing `Scoped<D, P>`
wrappers. `ScopeOf<Program, Rule>` walks a canonical program from its
root to a specific Rule leaf, accumulating scopes via `Intersect`:

```cpp
namespace rewrite {

namespace detail {

// Walks Program looking for Target; AccumulatedScope threads enclosing
// Scoped<D, ...> intersections down the recursion. Returns NeverDomain
// when Target is not found on the path.
template <class Program, class Target,
          class AccumulatedScope = domain::AnyDomain>
struct scope_of { using type = domain::NeverDomain; };

// Rule leaf matches: return the accumulated scope.
template <class M, class A, class Meta, class Acc>
struct scope_of<Rule<M, A, Meta>, Rule<M, A, Meta>, Acc> { using type = Acc; };

// Seq: search each alternative; first match wins.
template <class First, class... Rest, class Target, class Acc>
struct scope_of<Seq<First, Rest...>, Target, Acc> {
    using type = typename detail::first_non_never<
        typename scope_of<First,           Target, Acc>::type,
        typename scope_of<Seq<Rest...>,    Target, Acc>::type
    >::type;
};
template <class Target, class Acc>
struct scope_of<Seq<>, Target, Acc> { using type = domain::NeverDomain; };

// Scoped: intersect the accumulator with D, recurse.
template <class D, class Inner, class Target, class Acc>
struct scope_of<Scoped<D, Inner>, Target, Acc>
    : scope_of<Inner, Target, domain::Intersect_t<Acc, D>> {};

// Guarded: not a scope; pass through.
template <class G, class Inner, class Target, class Acc>
struct scope_of<Guarded<G, Inner>, Target, Acc>
    : scope_of<Inner, Target, Acc> {};

// Terminal: not a Rule; doesn't match.
template <class Op, class Target, class Acc>
struct scope_of<Terminal<Op>, Target, Acc> { using type = domain::NeverDomain; };

}

template <class Program, class Rule>
using ScopeOf_t = typename detail::scope_of<Program, Rule>::type;

}
```

`ScopeOf_t<CanonicalProgramFor_t<Theory, Op>, R>` is the canonical
scope of a rule: the intersection of every `Scoped<D, ...>` wrapper
between the program's root and `R`'s position. `NoConflictingRules`
consults it when computing overlap; audits that tolerate scope (like
`CommutativeMonoid`) report it back to callers via the result type.

### Concepts

Beyond `DomainC`, the library's concept set:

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
// Library predicates: rewrite::predicates::*. Combinators:
// And, Or, Not, All, Any. No author-provided check body.

template <class F>
concept ComputeC =
    detail::is_library_primitive_v<F>
    || (detail::is_compose_v<F> && detail::compose_types_match_v<F>);
// Library primitives: rewrite::computes::*. Compose recursively takes
// ComputeC inners. No author-provided apply body.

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
// Terminal<Op>. Violations produce named error types via the audits.

}
```

These concepts are the public contract; the `detail::` traits are the
implementation. Each concept has a corresponding audit in Part VII
that produces a named error type on violation, so "this type does not
satisfy ConceptC" diagnostics point at the specific violating clause.

### Shape tags

Lowering shapes are the vocabulary the backend consumes.

```cpp
namespace rewrite::shapes {
    struct PureReturn {};                               // Return<Ref<N>> or Return<Canonical<S>>
    template <class F>          struct ReturnCompute{}; // Return<Compute<F, flat-args>>
    template <class Op>         struct TailInto     {}; // Normalize<Build<Op, flat-args>>
    template <class Plan>       struct CallTree     {}; // CPS-transformed tree
}
```

`CallChain<OpChain...>` was part of the initial vocabulary but no EML
rule ever classified to it — `CallTree` with zero saved frames is
strictly more general. Deleted from the library (`shape.cuh`,
`konts.cuh`, `lower.cuh`) along with its associated `ChainKont`
synthesis. Restore if a future theory needs linear Normalize-chains as
a distinct shape.

#### Terminal placement invariant

The `Terminal<Op>` element in every `ProgramFor<Op>` MUST sit at the
outermost `Seq`, not inside any `Scoped<D, ...>` or `Guarded<G, ...>`
wrapper. The reason is structural: `NormalizeProgram` folds
`Scoped<D1, Scoped<D2, ...>>` through `Intersect<D1, D2>` and drops
`Scoped<NeverDomain, ...>` to `Seq<>`. A Terminal nested in such a
scope would silently disappear when the scope reduces to empty,
leaving the op's ProgramFor without its Terminal fallback.

The `program_well_formed_v<P>` predicate — consumed by
`ProgramC<P>` (concepts.cuh) and by `CanonicalProgramFor_t`'s
internal `static_assert` — enforces this: a malformed placement
surfaces `errors::TerminalNotLast<Op, Program>` at the theory's
concept-check or canonical-form site.

`ShapeOf<NormalizedAction>` maps a normalized action to a shape tag via
structural pattern dispatch. `CallTree<Plan>` covers actions with multiple
non-flat arguments (e.g., `SubCase<Ln, Ln>`); `Plan` is a CPS-transformed
type-level sequence of stages, each carrying its saved arguments and its
post-operation.

`CollectShapeOrigins_t<Theory, Sig>` walks every rule in every operator's
canonical program, producing `ShapeOrigin<Op, Rule, Shape>` triples.
`CollectShapes_t` is the deduplicated shape projection. The backend's
`SupportedShapes` must cover `CollectShapes_t`; the audit
`BackendCoversTheory` (Part VII) enforces this.

### The two interpreter scaffolds

The library ships two catamorphism scaffolds over the Program AST,
sharing an internal structural walk but exposing distinct interfaces.

**`InterpretForRuntime`** is the Decision-emitting catamorphism. It
drives the kernel's runtime rewriting. Backends provide handlers for
matching (`MatchAppliesAt`, `MatchExtractBindings`, `MatchValueCheck`)
and lowering (`Lower<ShapeTag>`). The scaffold walks
`CanonicalProgramFor_t<Theory, Op>`, invokes handlers per rule, and
emits a `Decision` for the first-fired rule (or falls through to
`Terminal<Op>`).

```cpp
namespace rewrite {
    template <class Backend, class Theory, class Op, class... ChildKinds>
    struct InterpretForRuntime;
}
```

**`InterpretForStatic`** is the string/data-producing catamorphism.
Backends provide `render_rule`, `render_match`, `render_action`,
`render_meta`. The scaffold walks the same AST but consumes only the
structural data — no `State*`, no `Expr`, no `Decision`. It is reserved
for docs emitters, egglog generators, measure checkers, and cost
estimators. No consumer at the initial drop; reserving the API ensures
future interpreters are additive.

```cpp
namespace rewrite {
    template <class Renderer, class Theory, class Op>
    struct InterpretForStatic;
}
```

### Structural construction surface

With the DSL closed over primitive vocabularies, the remaining places
where authors supply names (not bodies) are structural choices the
library verifies:

| Construct | What authors choose | What the library verifies |
| --- | --- | --- |
| `Build<Op, Args...>` | Op + child expressions | Arity matches, child kinds legal for Op |
| `Compute<Prim, Args...>` | One of `computes::*` (or `Compose` over them) | `Prim` is library-provided; input kinds match |
| `Where<Pred>` / `Satisfies<N, Pred>` | Structural predicate expression over `predicates::*` | `Pred` is library-provided (or a combinator over library predicates); bound-var kinds match predicate inputs |
| `Lower<Shape>` (library-owned) | — | Every shape in `CollectShapes_t` has a `Lower` specialization |

The remaining irreducible trust surface is:

- **`intern_for<Op>`** correctness — named invariants I1–I3, CI-property-tested.
- **`ArityOf<Op>` / `KindsAllowed<Op>`** specializations (one line per operator).
- **`NegationEncoding`** declaration (one line per theory,
  consistency-audited).
- **Library primitives** (`computes::*`, `predicates::*`) — library-owned,
  verified once per primitive.

Each trust point is library-owned or one-line-per-theory, and each has a
named audit. There is no author-supplied body affecting rewrite
correctness.

### Compute: primitive vocabulary

`Compute<Prim, Args...>` takes a library-provided primitive or a
`Compose` over them. There is no author-supplied `apply`. The library
ships the full primitive set once, verifies each primitive exhaustively
and symbolically, and exposes the vocabulary for theories to use.

```cpp
namespace rewrite::computes {

// Rational arithmetic primitives. Each has a declared input kind list,
// output kind, and a set of library-verified properties.
struct RatAdd     {};   // (Rat, Rat) → Rat
struct RatSub     {};   // (Rat, Rat) → Rat
struct RatMul     {};   // (Rat, Rat) → Rat
struct RatNeg     {};   // (Rat) → Rat

// Composition: Compose<Outer, Inner0, Inner1, ...> applies Outer to the
// outputs of Inner0, Inner1, ... each of which is itself a Compute primitive
// (or another Compose). Types are checked: each Inner's output kind must
// match Outer's corresponding input kind.
template <class Outer, class... Inners> struct Compose {};

}
```

Current EML theory only needs the four rational arithmetic primitives
above. Future primitives considered but not shipped at landing:
`RatRecip` (Rat → Rat), `RatAbs` (Rat → Rat), `RatFromInt`
(IntLit → Rat), `RatCompare` (Rat, Rat → SignKind returning -1/0/1).
Each added primitive must land a `properties_of<Prim>` specialization
and a `tests/compute_primitives.rs` case — the library audit machinery
is set up for them, they just aren't needed yet.

Concept:

```cpp
namespace rewrite {

template <class F>
concept ComputeC =
    detail::is_library_primitive_v<F>
    || (detail::is_compose_v<F> && detail::compose_types_match_v<F>);

}
```

No author-facing `F::apply`, no author test vectors. Every primitive's
correctness is library-owned:

- **Exhaustive testing at CI time** over a bounded domain (`|num|, |denom| ≤ 64`
  for Rat primitives — ~10^8 pairs per binary op, feasible as a CI job).
- **Symbolic verification** of algebraic properties (`CommutativeIn<0, 1>`
  for `RatMul` and `RatAdd`; `IdentityOn<Rat{1, 1}>` for `RatMul`;
  `AbsorberOn<Rat{0, 1}>` for `RatMul`; `InverseOf<RatNeg>` for `RatAdd`
  under the appropriate domain; etc.). The property set is encoded in
  `rewrite::computes::properties_of<Prim>` and audited by the library's
  `ComputePrimitiveConsistent<Prim>` concept — run once per primitive,
  verified via the same exhaustive testing plus algebraic-law checkers.
- **Compose inherits properties by algebraic rule** — the library proves
  that `Compose<Outer, Inner...>` has certain properties when Outer and
  each Inner have them.

Theory authors never write correctness-affecting code. A theory that
needs a computation the primitive vocabulary doesn't provide must land
the new primitive in `rewrite::computes::` as a library change, where
it's audited once for everyone.

Usage in rules looks like:

```cpp
Rule<match::Shape<Mul, match::Var<0>, match::Var<1>>,
     action::Return<action::Compute<computes::RatMul,
                                     action::Ref<0>, action::Ref<1>>>,
     meta::Tag<"mul_rat_rat">>
```

### Predicates: primitive vocabulary

`Where<Pred>` and `Satisfies<N, Pred>` take a structural predicate
expression over library primitives — not an arbitrary `check` method.

```cpp
namespace rewrite::predicates {

// Kind inspection (compile-time on the bound var's kind).
template <class K>            struct KindEquals  {};
struct IsFinite   {};   // kind is not NegInf, PosInf, or Undef
struct IsInfinite {};   // kind is NegInf or PosInf
struct IsUndef    {};
struct IsRat      {};

// Rat-value inspection (runtime pool read; no side effects).
template <auto V>             struct RatEqualsLit {};
template <auto Lo, auto Hi>   struct RatInRange   {};
struct RatPositive  {};
struct RatNegative  {};
struct RatZero      {};
struct RatNonZero   {};

// Relational (runtime, pure).
struct RatEq   {};   // applied to Bindings via Where<RatEq<Ref<M>, Ref<N>>>
struct RatLess {};

// Boolean combinators.
template <class P1, class P2> struct And {};
template <class P1, class P2> struct Or  {};
template <class P>            struct Not {};
template <class... Ps>        struct All {};  // short-circuiting n-ary And
template <class... Ps>        struct Any {};  // short-circuiting n-ary Or

}
```

`PredicateC<P>` is structural:

```cpp
template <class P>
concept PredicateC =
    detail::is_library_predicate_v<P>
    || (detail::is_predicate_combinator_v<P> &&
        detail::predicate_args_satisfy_v<P>);
```

The library's match evaluator interprets each primitive — a small switch
over the predicate's tag type, no user callbacks involved. Adding a new
predicate is a library change, scoped and audited.

### The remaining runtime trust base

`intern_for<Op>` is the pool's API, not a DSL construct. It's the one
piece of runtime code the framework trusts as a base layer. Rather than
treating it as ambient, the framework names its invariants:

- **(I1) Idempotence.** `intern_for<Op>(s, args)` returns the same Expr
  on repeated calls within a thread's lifetime.
- **(I2) Commutative canonicalization.** For commutative `Op`,
  `intern_for<Op>(s, {a, b}) == intern_for<Op>(s, {b, a})` via the
  semantic child ordering (Part II).
- **(I3) Consistency.** The Expr returned maps to a Node with `node_op(n)
  == Op` and children matching the canonicalized arguments.

These are named invariants, property-tested in CI against
`flat_pool_machine.cuh`. They are not compile-time closed (no template
can verify a runtime pool implementation), but they are audited, not
ambient.

### Trust grading summary

After the closure, the trust surface grades as:

| Construct | Verification |
| --- | --- |
| `Compute<Prim, Args...>` where `Prim ∈ computes::*` or `Compose` thereof | Library-owned: exhaustive testing + symbolic property verification |
| `Where<Pred>` / `Satisfies<N, Pred>` where `Pred` is a structural predicate expression | Library-owned: tag-dispatched interpretation, no user code |
| `Lower<Shape>` (library-owned specialization) | Signature + author review; no per-theory extension |
| `intern_for<Op>` (`flat_pool_machine.cuh`) | Named invariants I1–I3; CI property tests |

Every item is library-owned or invariant-bound. No author-supplied body
affects rewrite correctness.

---

## Part V: The GPU backend

The backend splits into a generic layer (`backend::gpu::`) hosting
runtime primitives and library-parameterized templates, and an
EML-specific layer (`backend::gpu::eml::`) hosting every type that
names a `theory::eml::*` or `syntax::eml::*` symbol.

### Runtime primitives

Runtime types split between the generic and EML-specific backend layers.

**Generic (`backend::gpu::`)** — templates and free functions whose
definitions don't depend on the theory's concrete shape set:

```cpp
namespace backend::gpu {

// SavedFrame size depends on the theory; the generic layer provides a
// template, and the EML layer pins it to a concrete alias.
template <size_t N>
struct SavedFrameN {
    Expr slots[N];
};

// Decision is also templated over SavedFrame so TreeKont /
// kont_dispatch_impl can operate without knowing the concrete slot count.
template <class SavedFrame>
struct DecisionT {
    enum Kind : uint8_t { DONE, TAIL, CALL };
    Kind        kind;
    uint8_t     alg;      // alg index, for TAIL and CALL
    uint8_t     cont;     // kont index, for CALL
    Expr        val;      // primary value: result on DONE, head on TAIL/CALL
    Expr        arg2;     // second argument for binary TAIL
    SavedFrame  frame;    // saved state for CALL
};

// Helper constructors take the concrete DecisionT<SavedFrame> from the
// point of use; expressed via CTAD at the call site in Lower specializations.
template <class SF> __device__ DecisionT<SF> done(Expr v);
template <class SF> __device__ DecisionT<SF> tail (uint8_t alg, Expr a, Expr b = {});
template <class SF> __device__ DecisionT<SF> call (uint8_t alg, uint8_t cont,
                                                    Expr head, const SF& frame = {});

// Arity-polymorphic intern: dispatches on ArityOf<Op> to the underlying
// intern_unary / intern_binary in flat_pool_machine.cuh. Honors the
// commutative-canonicalization invariant (I2) — for commutative Ops,
// children are sorted by semantic priority (Part II) before interning.
template <class Op, class... Ks>
__device__ Expr intern_for(State* s, const rewrite::ChildExprs<Ks...>& cs);

}
```

**EML-specific (`backend::gpu::eml::`)** — concrete aliases pinning the
generic templates to this basis's sizes, plus the alg-tag registry
naming theory ops:

```cpp
namespace backend::gpu::eml {

// kMaxSavedSlots is defined alongside SupportedShapes (below) after the
// Plan section. The forward reference here just says: pinned once
// SupportedShapes is declared.
using SavedFrame = backend::gpu::SavedFrameN<kMaxSavedSlots>;
using Decision   = backend::gpu::DecisionT<SavedFrame>;

struct Frame {
    uint8_t    kont_index;
    SavedFrame saved;
};

// Alg-tag registry: one tag per theory op, in a fixed order. The index
// is the Decision::alg value.
struct AlgMul   {};
struct AlgSub   {};
struct AlgAdd   {};
struct AlgLn    {};
struct AlgExp   {};
struct AlgRecip {};

using Algs = std::tuple<AlgMul, AlgSub, AlgAdd, AlgLn, AlgExp, AlgRecip>;

template <class AlgTag>
inline constexpr uint8_t alg_index_v =
    rewrite::detail::index_of<Algs, AlgTag>::value;

template <class Op>
using alg_tag_for =
    std::conditional_t<std::is_same_v<Op, theory::eml::Mul>,   AlgMul,
    std::conditional_t<std::is_same_v<Op, theory::eml::Sub>,   AlgSub,
    std::conditional_t<std::is_same_v<Op, theory::eml::Add>,   AlgAdd,
    std::conditional_t<std::is_same_v<Op, theory::eml::Ln>,    AlgLn,
    std::conditional_t<std::is_same_v<Op, theory::eml::Exp>,   AlgExp,
    std::conditional_t<std::is_same_v<Op, theory::eml::Recip>, AlgRecip,
    void>>>>>>;  // void triggers SFINAE failure for unrecognized ops

}
```

All Lower specializations in the generic layer use `backend::gpu::eml::`
names (via `using namespace` at the call site or explicit qualification)
to get the concrete `Decision`, `SavedFrame`, `alg_index_v`, etc.
`theory::eml::Mul` etc. refer to `syntax::eml::Mul` tags re-exported
into `theory::eml::` via namespace-level `using` declarations.

### `Lower<ShapeTag>` specializations

Each supported shape has one `Lower` specialization emitting a
`Decision`. All specializations are generic on the shape's type
parameters: `Lower<TailInto<Op>>` is generic in `Op`, not per-operator.
The theory only enters through `alg_index_v<alg_tag_for<Op>>` and
`kont_index_v<K>`, which look up the per-binary `Algs` and `Konts`
tuples. So Lower specializations live in `backend::gpu::` alongside
the primary template.

```cpp
namespace backend::gpu {

template <class ShapeTag> struct Lower;

template <>
struct Lower<rewrite::shapes::PureReturn> {
    template <class E, class Bindings>
    __device__ static Decision emit(State* s, const Bindings& b) {
        return done(resolve_flat<E>(s, b));
    }
};

template <class F>
struct Lower<rewrite::shapes::ReturnCompute<F>> {
    template <class Args, class Bindings>
    __device__ static Decision emit(State* s, const Bindings& b) {
        auto values = std::apply(
            [&](auto... refs) { return std::tuple{resolve_value(s, b, refs)...}; },
            Args{});
        auto out = std::apply([](auto... xs) { return F::apply(xs...); }, values);
        return done(intern_value(s, out));
    }
};

template <class Op>
struct Lower<rewrite::shapes::TailInto<Op>> {
    template <class Args, class Bindings>
    __device__ static Decision emit(State* s, const Bindings& b) {
        return tail<alg_tag_for<Op>>(resolve_flat<Args>(s, b)...);
    }
};

template <class Plan>
struct Lower<rewrite::shapes::CallTree<Plan>> {
    template <class Args, class Bindings>
    __device__ static Decision emit(State* s, const Bindings& b) {
        using HeadStage = detail::plan_head_t<Plan>;
        using Rest      = detail::plan_tail_t<Plan>;
        using SF        = backend::gpu::eml::SavedFrame;

        Decision d;
        d.kind  = Decision::CALL;
        d.alg   = alg_index_v<alg_tag_for<typename HeadStage::alg>>;
        d.cont  = kont_index_v<TreeKont<HeadStage, Rest>>;
        // First stage's HeadExpr is resolved from Bindings only; no
        // forwarded value yet, so pass a zero Expr as a placeholder
        // (resolve_head will not read it because Result can't appear
        // in a first-stage HeadExpr by construction).
        d.val   = HeadStage::prepare_head(s, Expr{}, b);
        d.frame = HeadStage::template prepare_saved<Bindings::size(), SF>(s, b);
        return d;
    }
};

}
```

### CPS transform: `Plan` and `Stage`

A `CallTree<Plan>` shape encodes a tree-structured action's lowering.
The library performs the CPS transform once per normalized action and
reuses the resulting `Plan` type across rules producing identical
post-canonicalization structure.

#### Placeholder grammar

Plan element types separate binding-time and continuation-time
references via two distinct placeholder kinds:

```cpp
namespace rewrite::plan {

// In HeadExpr and Saved: refers to Bindings[N]. Resolved at CALL time
// when prepare_head / prepare_saved run (Bindings still available).
template <size_t N> struct Slot {};

// In BArgs: refers to SavedFrame.slots[I]. Resolved when the
// continuation fires; Bindings are no longer available at that point.
template <size_t I> struct SavedRef {};

// In BArgs: refers to the Expr the inner call's DONE delivered.
struct Result {};

// Tuple wrapping the positional arguments to Build<BuildOp, ...>.
template <class... Elems> struct BuildArgs {};

}
```

Grammars:

```
HeadExpr ::= Slot<N> | Canonical<Seed> | Build<Op, HeadExpr...>
Saved    ::= std::tuple<Slot<N>...>
BArg     ::= SavedRef<I> | Canonical<Seed> | Result | Build<Op, BArg...>
BArgs    ::= BuildArgs<BArg...>
```

Disjoint placeholder sets keep the resolver library type-safe:
`resolve_head` never sees `SavedRef` or `Result`; `resolve_barg` never
sees `Slot`.

#### Plan structure

```cpp
namespace rewrite::plan {

// A Stage is one non-terminal continuation level.
//   Alg       — operator whose Alg the stage calls
//   HeadExpr  — the expression to normalize (read from Bindings)
//   Saved     — tuple of Slots saved into SavedFrame for combine
//   BuildOp   — operator to Build when the continuation fires
//   BArgs     — BuildArgs<BArg...> describing positional arguments
template <class Alg, class HeadExpr, class Saved, class BuildOp, class BArgs>
struct Stage;

// A Tail is the terminal stage. Its alg's DONE is the plan's output;
// no combine runs.
template <class Alg, class HeadExpr, class Saved>
struct Tail;

// A Plan is an ordered Seq: zero or more Stages followed by exactly one Tail.
template <class... Elems> struct Seq {};

}
```

Example — the `SubCase<Ln, Ln>` rule's action
`Normalize<Build<Ln, Normalize<Build<Mul, Ref<0>, Normalize<Build<Recip, Ref<1>>>>>>>`
canonicalizes to:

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

The `Result` in the second Stage's `HeadExpr` means "the head for this
stage is the previous stage's combine output, forwarded via the
`call<...>` decision." In the Tail, `HeadExpr = Result` means the same.

#### Resolver library (Strategy I)

Stage and Tail expose generic `prepare_head`, `prepare_saved`, `combine`
methods implemented once on the primary template, backed by three
structural resolvers. No per-Stage specialization is required; NVCC
inlines per instantiation.

```cpp
namespace rewrite::plan::detail {

// resolve_head<E>: HeadExpr → Expr, using Bindings only. Includes the
// Result case for stages where HeadExpr = Result (i.e., "forward the
// incoming combined value"); at Lower-emit time the incoming value is
// `intern_for<prev BuildOp>(...)` which we already computed.
template <class E> struct resolve_head;

template <size_t K>
struct resolve_head<Slot<K>> {
    template <size_t N>
    __device__ __forceinline__ static Expr
    call(State*, Expr /*forwarded*/, const Bindings<N>& b) { return b[K]; }
};

template <class Seed>
struct resolve_head<Canonical<Seed>> {
    template <size_t N>
    __device__ __forceinline__ static Expr
    call(State*, Expr, const Bindings<N>&) { return canonical_expr_v<Seed>; }
};

template <>
struct resolve_head<Result> {
    template <size_t N>
    __device__ __forceinline__ static Expr
    call(State*, Expr forwarded, const Bindings<N>&) { return forwarded; }
};

template <class Op, class... Cs>
struct resolve_head<Build<Op, Cs...>> {
    template <size_t N>
    __device__ __forceinline__ static Expr
    call(State* s, Expr forwarded, const Bindings<N>& b) {
        return intern_for<Op>(s, ChildExprs<kind_of_expr_t<Cs>...>{
            resolve_head<Cs>::call(s, forwarded, b)...});
    }
};

// resolve_barg<A>: BArg → Expr, using SavedFrame and incoming result.
template <class A> struct resolve_barg;

template <size_t I>
struct resolve_barg<SavedRef<I>> {
    template <class SF>
    __device__ __forceinline__ static Expr
    call(State*, Expr, const SF& frame) { return frame.slots[I]; }
};

template <>
struct resolve_barg<Result> {
    template <class SF>
    __device__ __forceinline__ static Expr
    call(State*, Expr result, const SF&) { return result; }
};

template <class Seed>
struct resolve_barg<Canonical<Seed>> {
    template <class SF>
    __device__ __forceinline__ static Expr
    call(State*, Expr, const SF&) { return canonical_expr_v<Seed>; }
};

template <class Op, class... Cs>
struct resolve_barg<Build<Op, Cs...>> {
    template <class SF>
    __device__ __forceinline__ static Expr
    call(State* s, Expr result, const SF& frame) {
        return intern_for<Op>(s, ChildExprs<kind_of_expr_t<Cs>...>{
            resolve_barg<Cs>::call(s, result, frame)...});
    }
};

// fill_saved<Saved>: populate a SavedFrame from Bindings.
template <class Saved> struct fill_saved;

template <class... Slots>
struct fill_saved<std::tuple<Slots...>> {
    template <class SF, size_t N>
    __device__ __forceinline__ static void
    call(SF& frame, const Bindings<N>& b) {
        size_t i = 0;
        ((frame.slots[i++] = b[detail::slot_index_v<Slots>]), ...);
    }
};

}

// Stage methods — generic implementations on the primary template.
namespace rewrite::plan {

template <class Alg, class HeadExpr, class Saved, class BuildOp, class BArgs>
struct Stage {
    template <size_t N>
    __device__ __forceinline__ static Expr
    prepare_head(State* s, Expr forwarded, const Bindings<N>& b) {
        return detail::resolve_head<HeadExpr>::call(s, forwarded, b);
    }

    template <size_t N, class SF>
    __device__ __forceinline__ static SF
    prepare_saved(State*, const Bindings<N>& b) {
        SF frame{};
        detail::fill_saved<Saved>::call(frame, b);
        return frame;
    }

    template <class SF>
    __device__ __forceinline__ static Expr
    combine(State* s, Expr result, const SF& frame) {
        using ArgList = typename BArgs::args;
        return intern_for<BuildOp>(s,
            detail::resolve_barg_list<ArgList>::call(s, result, frame));
    }
};

template <class Alg, class HeadExpr, class Saved>
struct Tail {
    template <size_t N>
    __device__ __forceinline__ static Expr
    prepare_head(State* s, Expr forwarded, const Bindings<N>& b) {
        return detail::resolve_head<HeadExpr>::call(s, forwarded, b);
    }

    template <size_t N, class SF>
    __device__ __forceinline__ static SF
    prepare_saved(State*, const Bindings<N>& b) {
        SF frame{};
        detail::fill_saved<Saved>::call(frame, b);
        return frame;
    }

    // No combine: Tail's alg's DONE is the plan's output.
};

}
```

The resolver library is ~80 lines of plain template code. Every Plan
instantiation that `ShapeOf_t` produces gets working `prepare_head`,
`prepare_saved`, `combine` methods without per-instance code
generation. NVCC inlines the resolver dispatches; emitted PTX matches
hand-written lowering.

#### Plan canonicalization for deduplication

Two Plans that differ only in which concrete `Ref<K>` feeds into which
position produce the same Plan type if their `Slot` / `SavedRef` /
`Result` structure matches. The CPS transform assigns `Slot<N>` indices
by the order Refs appear in the rule's action (left-to-right traversal,
first occurrence wins) and `SavedRef<I>` indices by position in the
Saved tuple. This makes Plan equivalence structural — two rules whose
normalized actions have the same tree shape up to variable renaming
canonicalize to the same `Plan` type and share a `CallTree<Plan>` shape
tag (and hence a `TreeKont<...>` runtime index).

The transform operates on a normalized Action:

```
normalize_to_plan(action::Normalize<action::Build<Op, Arg0, ..., ArgN>>):
    if every Arg is flat (Ref or Canonical):
        return Tail<AlgFor<Op>, Build<Op, Slot<...>>, SavedFromRefs>

    let ArgK be the first non-flat arg (a Normalize<Build<InnerOp, ...>>):
        let inner_plan = normalize_to_plan(ArgK)
        prepend Stage<AlgFor<inner_plan.head_alg>,
                      inner_plan.head_expr,
                      saved-args-from-other-positions,
                      Op,
                      BuildArgs-pattern-with-result-slotted-at-K>
        to inner_plan's continuation chain.
```

**Canonicalization for deduplication.** Concrete `Ref<N>` indices
appearing in `HeadExpr` and `Saved` are replaced by positional
`Slot<M>` placeholders via a left-to-right traversal, producing a form
that depends only on structural shape. Two rules whose actions differ
only in which bound variable feeds which position produce the same
canonical Plan, and therefore the same `TreeKont<Stage, Rest>` types —
which means they share a runtime continuation index.

Example: `Normalize<Build<Ln, Normalize<Build<Mul, Ref<0>, Normalize<Build<Recip, Ref<1>>>>>>>`
(the `Sub(Ln, Ln)` rule's action) canonicalizes to:

```
plan::Seq<
    plan::Stage<AlgRecip, Slot<1>,        // normalize Recip(Ref<1>)
                std::tuple<Slot<0>>,      // save Ref<0>
                Mul,                       // post-op: Build<Mul, ...>
                BuildArgs<Slot<0>, Result> // result slots after saved
    >,
    plan::Stage<AlgMul,  Result,           // normalize the Mul result
                std::tuple<>,              // nothing saved
                Ln,                         // post-op: Build<Ln, ...>
                BuildArgs<Result>
    >,
    plan::Tail<AlgLn,    Result,
                std::tuple<>
    >
>
```

`ShapeOf_t<NormalizedAction>` for non-linear actions returns
`shapes::CallTree<CanonicalPlan_t<NormalizedAction>>`. Two distinct
rules whose CanonicalPlan matches produce the same `CallTree<Plan>`
shape tag.

### `max_saved_slots_v` and `SavedFrame` sizing

The library computes the SavedFrame size from the theory's CallTree
plans:

```cpp
namespace rewrite {

// max_saved_slots_v<Theory, Sig> = max |Stage::Saved| across every
// CallTree<Plan> in CollectShapes_t<Theory, Sig>. A fold over all rules
// in every ProgramFor<Op>, extracting ShapeOf_t, summing saved slots
// per Plan stage, taking the max. Falls to 0 if no CallTree shapes are
// used.
template <class Theory, class Sig>
inline constexpr size_t max_saved_slots_v =
    detail::max_saved_slots<Theory, Sig>::value;

}
```

For EML, `max_saved_slots_v` evaluates to 2 (the `Sub(Ln, Ln)` rule
saves one Ref across its Recip stage; no current rule saves more).
The EML-specific `kMaxSavedSlots` alias (declared alongside
`SupportedShapes` below) pins the generic `backend::gpu::SavedFrameN<N>`
template to this concrete size. For degenerate tree plans with no
saved data, the `SavedFrame` bytes are unused — two Expr slots of
overhead per continuation, negligible on sm_89.

### `ChildExprs` and `Bindings`

Two aggregate types connect the trampoline, matcher, and lower:

```cpp
namespace rewrite {

// ChildExprs aggregates operand Exprs with their compile-time kinds.
// Populated by the alg-dispatch bridge before calling InterpretForRuntime.
template <class... ChildKinds>
struct ChildExprs {
    Expr values[sizeof...(ChildKinds)];
    __device__ Expr& operator[](size_t i)       { return values[i]; }
    __device__ Expr  operator[](size_t i) const { return values[i]; }
};

// Bindings is a tuple of Expr indexed by normalized Var<N> positions.
// MatchExtractBindings produces it; MatchValueCheck and Lower consume it.
template <size_t N>
struct Bindings {
    Expr values[N];
    __device__ Expr& operator[](size_t i)       { return values[i]; }
    __device__ Expr  operator[](size_t i) const { return values[i]; }
};

template <class M>
inline constexpr size_t bound_var_count_v = detail::bound_var_count<M>::value;

}
```

The backend provides handlers parameterized over Match types, each
producing or consuming these aggregates:

```cpp
namespace backend::gpu::eml {

// Compile-time applicability: does M's structural skeleton possibly match
// (Op, ChildKinds...)?
template <class M, class Op, class... ChildKinds>
struct MatchAppliesAt;  // ::value is constexpr bool

// Runtime binding extraction: walks the pool following M's Shape structure,
// collects bound Exprs into a Bindings<N>.
template <class M>
struct MatchExtractBindings {
    static constexpr size_t n = rewrite::bound_var_count_v<M>;
    __device__ static rewrite::Bindings<n>
    capture(State* s, const rewrite::ChildExprs<auto...>& cs);
};

// Runtime value check: evaluates Exactly / RatLit / SameId / Where / Satisfies
// leaves against the extracted Bindings.
template <class M>
struct MatchValueCheck {
    template <size_t N>
    __device__ static bool holds(State* s, const rewrite::Bindings<N>& b);
};

}
```

`MatchExtractBindings` is the pool walker. For `Shape<Op, Ps...>`, it
matches `Op` against the outer operator, binds each top-level `Var<N>`
directly from `ChildExprs`, and for nested `Shape<OpK, ...>` it
dereferences the child Expr in the pool to access `OpK`'s operands
recursively. The walker is compile-time-resolved; depth is bounded by
the Match's structural depth (constant per rule).

### Synthesized continuations

`TreeKont` is the sole library-parameterized continuation constructor
defined in the backend (`ChainKont` was removed along with
`CallChain`; see §Shape tags).

```cpp
namespace backend::gpu {

template <class Stage, class Rest>
struct TreeKont {
    __device__ static Decision handle(State* s, Expr result, const SavedFrame& frame) {
        // Stage::combine builds the next head from result + SavedFrame.
        // Bindings are not available here by design (the CALL site already
        // consumed them into prepare_head / prepare_saved).
        Expr combined = Stage::template combine(s, result, frame);

        if constexpr (detail::plan_is_empty_v<Rest>) {
            // Final Tail's alg already ran (its DONE produced `result`);
            // `combined` IS the plan's output.
            return done(combined);
        } else {
            using Next     = detail::plan_head_t<Rest>;
            using NextRest = detail::plan_tail_t<Rest>;
            // Next stage's HeadExpr is Result (forwarded) when the CPS
            // transform chains: we pass `combined` as the forwarded arg.
            // Next stage's Saved is empty for chain links; prepare_saved
            // returns an empty frame.
            return call<alg_tag_for<typename Next::alg>,
                        TreeKont<Next, NextRest>>(combined /*forwarded*/);
        }
    }
};

}
```

### `CollectKonts` (generic machinery)

The templates that enumerate and collect Konts from shapes live in the
generic layer; they're parameterized over shape tags and Kont types,
naming no theory-specific types.

```cpp
namespace backend::gpu {

template <class ShapeTag>
struct KontsFor { using type = std::tuple<>; };

template <class Plan>
struct KontsFor<rewrite::shapes::CallTree<Plan>> {
    using type = typename plan_stage_konts<Plan>::type;
};

template <class SupportedShapes> struct CollectKontsFromShapes;

template <class... Shapes>
struct CollectKontsFromShapes<std::tuple<Shapes...>> {
    using all  = rewrite::detail::type_list_cat_t<typename KontsFor<Shapes>::type...>;
    using type = typename rewrite::detail::type_list_unique<all>::type;
};

// Generic dispatch parameterized over a KontsTuple.
namespace detail {
template <size_t I, class KontsTuple>
struct kont_dispatch_impl {
    __device__ static Decision run(State* s, uint8_t idx,
                                   Expr result, const SavedFrame& frame) {
        if constexpr (I < std::tuple_size_v<KontsTuple>) {
            if (idx == I) {
                using K = std::tuple_element_t<I, KontsTuple>;
                return K::handle(s, result, frame);
            }
            return kont_dispatch_impl<I + 1, KontsTuple>::run(s, idx, result, frame);
        } else {
            __builtin_unreachable();
        }
    }
};
}

}
```

NVCC lowers the recursive `if constexpr` chain to a jump table because
the cases are dense (0..N-1). The `__builtin_unreachable` is guarded by
construction: every emitted `idx` is `kont_index_v<K>` for some
`K ∈ Konts`, which is in range by the `kont_index_v` static_assert.

### `SupportedShapes` and the concrete registry (`backend::gpu::eml::`)

`SupportedShapes` names concrete `theory::eml::*` types; it lives in
the EML-specific layer. `Konts` (the deduplicated Kont list for this
basis) and `kont_index_v` (the index lookup) follow it there. The
backend's entry point `kont_dispatch` specializes the generic machinery
on this basis's `Konts`.

```cpp
namespace backend::gpu::eml {

using SupportedShapes = std::tuple<
    rewrite::shapes::PureReturn,
    rewrite::shapes::ReturnCompute<theory::eml::RatMultiply>,
    rewrite::shapes::ReturnCompute<theory::eml::RatAdd>,
    // ... every Compute F the theory uses

    rewrite::shapes::TailInto<theory::eml::Mul>,
    rewrite::shapes::TailInto<theory::eml::Sub>,
    rewrite::shapes::TailInto<theory::eml::Add>,
    rewrite::shapes::TailInto<theory::eml::Ln>,
    rewrite::shapes::TailInto<theory::eml::Exp>,
    rewrite::shapes::TailInto<theory::eml::Recip>,

    rewrite::shapes::CallTree<plan_for_sub_of_lns_rule>,
    rewrite::shapes::CallTree<plan_for_add_of_lns_rule>
>;

using Konts = typename backend::gpu::CollectKontsFromShapes<SupportedShapes>::type;

static_assert(std::tuple_size_v<Konts> <= 256,
              "Kont registry exceeds uint8_t index range; widen Decision::cont");

template <class K>
inline constexpr uint8_t kont_index_v =
    rewrite::detail::index_of<Konts, K>::value;

// Saved-frame size derived from the Plans in this basis's shapes.
constexpr size_t kMaxSavedSlots =
    rewrite::max_saved_slots_v<theory::eml::EmlTheory,
                                theory::eml::EmlTheory::Sig>;

__device__ inline Decision kont_dispatch(State* s, uint8_t idx,
                                         Expr result,
                                         const backend::gpu::SavedFrame& frame) {
    return backend::gpu::detail::kont_dispatch_impl<0, Konts>::run(s, idx,
                                                                    result, frame);
}

}
```

Any Lower specialization that writes `kont_index_v<K>` calls the
EML-layer's `kont_index_v`, found via ADL or explicit qualification.

### `InterpretForRuntime` internals

The Decision-emitting catamorphism is a set of `InterpretForRuntime`
specializations, one per Program constructor. `Seq` tries each
alternative in order; `Scoped` and `Guarded` gate applicability; `Rule`
extracts bindings and dispatches to `Lower`; `Terminal` unconditionally
interns.

```cpp
namespace rewrite {

template <class Backend, class Theory, class Program, class Op, class... Ks>
struct InterpretForRuntime;

// Seq: try each alternative in order; fall through to the next on
// non-firing. Terminal<Op> at the end guarantees the recursion
// terminates with a firing rule.
template <class B, class T, class Op, class... Ks, class First, class... Rest>
struct InterpretForRuntime<B, T, Seq<First, Rest...>, Op, Ks...> {
    static constexpr bool applies =
        InterpretForRuntime<B, T, First,           Op, Ks...>::applies
     || InterpretForRuntime<B, T, Seq<Rest...>,    Op, Ks...>::applies;

    __device__ __forceinline__ static Decision
    run(State* s, const ChildExprs<Ks...>& cs) {
        if constexpr (InterpretForRuntime<B, T, First, Op, Ks...>::applies) {
            Decision out;
            if (InterpretForRuntime<B, T, First, Op, Ks...>::try_fire(s, cs, out))
                return out;
        }
        if constexpr (sizeof...(Rest) > 0) {
            return InterpretForRuntime<B, T, Seq<Rest...>, Op, Ks...>::run(s, cs);
        } else {
            // ProgramC guarantees Terminal<Op> is last in the outermost Seq,
            // so the Rest... tail always contains a firing rule. If not, the
            // ProgramC audit fails at compile time with TerminalNotLast.
            __builtin_unreachable();
        }
    }
};

// Scoped: compile-time domain filter.
template <class B, class T, class D, class Inner, class Op, class... Ks>
struct InterpretForRuntime<B, T, Scoped<D, Inner>, Op, Ks...> {
    static constexpr bool applies =
        D::template covers<arity_of_t<Op>, std::tuple<Ks...>>
        && InterpretForRuntime<B, T, Inner, Op, Ks...>::applies;

    __device__ __forceinline__ static bool
    try_fire(State* s, const ChildExprs<Ks...>& cs, Decision& out) {
        if constexpr (!applies) return false;
        else return InterpretForRuntime<B, T, Inner, Op, Ks...>::try_fire(s, cs, out);
    }
};

// Guarded: runtime predicate gate; Inner is still compile-time filtered.
template <class B, class T, class G, class Inner, class Op, class... Ks>
struct InterpretForRuntime<B, T, Guarded<G, Inner>, Op, Ks...> {
    static constexpr bool applies =
        InterpretForRuntime<B, T, Inner, Op, Ks...>::applies;

    __device__ __forceinline__ static bool
    try_fire(State* s, const ChildExprs<Ks...>& cs, Decision& out) {
        if (!G::check(s, cs)) return false;
        return InterpretForRuntime<B, T, Inner, Op, Ks...>::try_fire(s, cs, out);
    }
};

// Rule: compile-time applicability + runtime value check + lower.
template <class B, class T, class M, class A, class Meta, class Op, class... Ks>
struct InterpretForRuntime<B, T, Rule<M, A, Meta>, Op, Ks...> {
    static constexpr bool applies =
        B::template MatchAppliesAt<M, Op, Ks...>::value;

    __device__ __forceinline__ static bool
    try_fire(State* s, const ChildExprs<Ks...>& cs, Decision& out) {
        auto bindings = B::template MatchExtractBindings<M>::capture(s, cs);
        if (!B::template MatchValueCheck<M>::holds(s, bindings)) return false;
        using Shape = ShapeOf_t<A>;
        out = B::template Lower<Shape>::template emit<A>(s, bindings);
        return true;
    }
};

// Terminal: always fires for its Op.
template <class B, class T, class TermOp, class Op, class... Ks>
struct InterpretForRuntime<B, T, Terminal<TermOp>, Op, Ks...> {
    static_assert(std::is_same_v<TermOp, Op>,
                  "Terminal<Op> in ProgramFor<Op'> with Op != Op'");
    static constexpr bool applies = true;

    __device__ __forceinline__ static bool
    try_fire(State* s, const ChildExprs<Ks...>& cs, Decision& out) {
        out = done(intern_for<Op>(s, cs));
        return true;
    }
};

// Convenience: the run entry point at the operator level.
template <class B, class T, class Op, class... Ks>
using InterpretOp_t = InterpretForRuntime<B, T,
                                          CanonicalProgramFor_t<T, Op>,
                                          Op, Ks...>;

}
```

Every `try_fire` is `__forceinline__`. Seq recursion with `if constexpr`
prunes inapplicable alternatives before code generation. The final
`__builtin_unreachable` is reachable only if `ProgramC` is violated —
which fails at compile time, not runtime.

### The `EmlBackend` aggregate

`InterpretForRuntime` takes a `Backend` template parameter and accesses
handlers via `B::template MatchAppliesAt<...>`, `B::template Lower<...>`,
etc. `EmlBackend` is the aggregate struct that bundles every handler
the scaffold asks for:

```cpp
namespace backend::gpu::eml {

struct EmlBackend {
    // Handler bundle.
    template <class M, class Op, class... Ks>
    using MatchAppliesAt = backend::gpu::eml::MatchAppliesAt<M, Op, Ks...>;

    template <class M>
    using MatchExtractBindings = backend::gpu::eml::MatchExtractBindings<M>;

    template <class M>
    using MatchValueCheck = backend::gpu::eml::MatchValueCheck<M>;

    template <class ShapeTag>
    using Lower = backend::gpu::Lower<ShapeTag>;  // generic-layer specialization

    // Identity for audits that iterate over the handler bundle.
    using SupportedShapes = backend::gpu::eml::SupportedShapes;
    using Konts           = backend::gpu::eml::Konts;
};

}
```

`InterpretForRuntime<EmlBackend, Theory, Program, Op, Ks...>` resolves
each handler by substituting through the nested aliases. The aggregate
is purely a type-level router — it carries no runtime state.

### Alg dispatch: runtime-to-compile-time kind bridge

The `hylo` trampoline's `alg_dispatch(s, alg_idx, val, arg2)`
dereferences the operand Exprs to extract their runtime kinds, then
routes to the right `InterpretOp_t<Backend, Theory, Op, Kinds...>`.
This is the only runtime→compile-time switch in the design.

```cpp
namespace backend::gpu::eml {

// One handler per Op in the signature. Generated by iterating over
// theory::eml::EmlTheory::Sig::ops at compile time.
template <class Op>
__device__ Decision alg_handler_for(State* s, Expr a, Expr b) {
    if constexpr (std::is_same_v<arity_of_t<Op>, rewrite::binary_t>) {
        Kind ka = kind_of(s, a);
        Kind kb = kind_of(s, b);
        // Nested switch: 12 outer × 12 inner cases for the kind universe.
        return dispatch_kinds_binary<Op>(s, a, b, ka, kb);
    } else if constexpr (std::is_same_v<arity_of_t<Op>, rewrite::unary_t>) {
        Kind ka = kind_of(s, a);
        return dispatch_kinds_unary<Op>(s, a, ka);
    }
}

// Binary dispatch: compile-time switch over the signature's kind universe
// on A, then a nested switch on B, terminating in the right Interpret
// instantiation.
template <class Op>
__device__ Decision dispatch_kinds_binary(State* s, Expr a, Expr b,
                                          Kind ka, Kind kb) {
    using KindUniverse = typename Sig::kinds;
    // Expand to: switch (ka) { case kind_index_v<K>: return outer<K>(...); ... }
    return switch_over_kinds<KindUniverse>(ka, [&]<class A>() {
        return switch_over_kinds<KindUniverse>(kb, [&]<class B>() {
            using Interp = rewrite::InterpretOp_t<EmlBackend, theory::eml::EmlTheory,
                                                  Op, A, B>;
            return Interp::run(s, rewrite::ChildExprs<A, B>{a, b});
        });
    });
}

// Unary dispatch: single switch over A's kind.
template <class Op>
__device__ Decision dispatch_kinds_unary(State* s, Expr a, Kind ka) {
    using KindUniverse = typename Sig::kinds;
    return switch_over_kinds<KindUniverse>(ka, [&]<class A>() {
        using Interp = rewrite::InterpretOp_t<EmlBackend, theory::eml::EmlTheory,
                                              Op, A>;
        return Interp::run(s, rewrite::ChildExprs<A>{a});
    });
}

}
```

`switch_over_kinds<Universe>` is a helper that takes a runtime `Kind`
value and a generic lambda, expanding to a dense switch statement with
one case per kind type in `Universe`. NVCC compiles it to a jump table.

**Instantiation count.** For EML (6 ops, ~12 kinds, mostly binary): 4
binary ops × 12² pairs + 2 unary ops × 12 kinds ≈ 600 `InterpretOp_t`
instantiations. Each is fully compile-time-pruned; only Rules whose
`MatchAppliesAt` is true survive to codegen. In practice, each `(Op, A, B)`
triple selects at most 3–5 Rules from the program, giving a compile-time
surface of ~2500 `try_fire` instantiations. Within the compile-time budget.

`Sig::kinds` is a type list the signature aggregates from its
operators' children; it's theory-provided and small (currently 12 kinds
for EML). The signature's concept (`SignatureC`) requires
`typename Sig::kinds` alongside `typename Sig::ops`.

### `hylo` unchanged

The hylo trampoline structure is preserved from Part I; only the
`kont_dispatch` table is now mechanically synthesized from
`SupportedShapes` rather than hand-maintained. `Frame` grows to carry a
`SavedFrame` instead of a single `Expr saved`; `HYLO_STACK_SIZE` is
unchanged, but the per-frame bytes grow by
`(kMaxSavedSlots - 1) * sizeof(Expr)` ≈ `(2 - 1) * 2 = 2` bytes per
frame for EML. Register impact: negligible at sm_89 with the current
occupancy.

---

## Part VI: The EML theory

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

}  // namespace theory::eml::domain

// Theory-specific Intersect specializations naming known-disjoint pairs.
namespace rewrite::domain {

template <> struct Intersect<theory::eml::domain::FiniteDomain,
                             theory::eml::domain::HasOneInfinite>
    { using type = NeverDomain; };
template <> struct Intersect<theory::eml::domain::HasOneInfinite,
                             theory::eml::domain::FiniteDomain>
    { using type = NeverDomain; };
template <> struct Intersect<theory::eml::domain::FiniteDomain,
                             theory::eml::domain::HasUndef>
    { using type = NeverDomain; };
template <> struct Intersect<theory::eml::domain::HasUndef,
                             theory::eml::domain::FiniteDomain>
    { using type = NeverDomain; };

// Other pairs (e.g., HasUndef × HasOneInfinite) fall to the library
// default Conjunction<D1, D2>.

}
```

Authors writing new domains follow the pattern: declare a `tag` and a
`template <Arity, Kinds> static constexpr bool covers` member, then
specialize `rewrite::domain::Intersect` against existing domains when
known-disjoint. The library's `NormalizeProgram` pass collapses
`Scoped<D, P>` with `is_empty_v<D>` = true (i.e., `D == NeverDomain`)
to empty before audits run.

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

Example for `Mul`:

```cpp
namespace theory::eml {

using UniversalBinaryRules = rewrite::Seq<
    rewrite::Scoped<domain::HasUndef, UndefPropagationRule>
>;

template <>
struct EmlTheory::ProgramFor<Mul> {
    using type = rewrite::Seq<
        UniversalBinaryRules,
        // Constant evaluation — library-provided RatMul primitive.
        Rule<match::Shape<Mul, match::Var<0>, match::Var<1>>,
             action::Return<action::Compute<rewrite::computes::RatMul,
                                             action::Ref<0>, action::Ref<1>>>,
             meta::Tag<"mul_rat_rat">>,
        // Identity — one rule under post-intern canonicalization; covers
        // both Mul(1, x) and Mul(x, 1) because the semantic ordering
        // puts Rat before Var.
        Rule<match::Shape<Mul, match::Exactly<CanonRatOne>, match::Var<0>>,
             action::Return<action::Ref<0>>,
             meta::Tag<"mul_identity">>,
        // Absorber (domain-scoped).
        rewrite::Scoped<domain::FiniteDomain,
            Rule<match::Shape<Mul, match::Exactly<CanonRatZero>, match::Var<0>>,
                 action::Return<action::Canonical<CanonRatZero>>,
                 meta::Tag<"mul_absorber">>>,
        rewrite::Scoped<domain::HasOneInfinite,
            Rule<match::Shape<Mul, match::Var<0>, match::Var<1>>,
                 /* action for 0*inf special case */,
                 meta::Tag<"mul_zero_times_infinity">>>,
        // Inverse cancellation — one rule under canonical ordering.
        rewrite::Scoped<domain::FiniteDomain,
            Rule<match::Shape<Mul, match::Var<0>, match::Shape<Recip, match::Var<0>>>,
                 action::Return<action::Canonical<CanonRatOne>>,
                 meta::Tag<"mul_inverse_cancel">>>,
        // Negation bridge via NegationEncoding.
        rewrite::Scoped<domain::FiniteDomain,
            Rule<match::Shape<Mul, match::RatLit<Rat, -1>, match::Var<0>>,
                 action::Normalize<action::Build<Sub, action::Canonical<CanonRatZero>,
                                                      action::Ref<0>>>,
                 meta::Tag<"mul_neg_one_bridge">>>,
        rewrite::Terminal<Mul>
    >;
};

// ... ProgramFor<Sub>, ProgramFor<Add>, ProgramFor<Ln>, ProgramFor<Exp>,
//     ProgramFor<Recip> following the same structure.

}
```

Every rule is a structural DSL expression. Classification is computed
mechanically. Shape extraction is mechanical. Nothing the author writes
is opaque.

### The audit block

At the end of the theory file, after all `ProgramFor<Op>` declarations
and the `NegationEncoding`:

```cpp
namespace theory::eml {

// Structural audits
static_assert(rewrite::TheoryExhaustiveFor<EmlTheory::Sig, EmlTheory>::value);
static_assert(rewrite::NoConflictingRules<EmlTheory>::value);
static_assert(rewrite::NegationEncodingConsistent<EmlTheory>::value);

// Algebraic audits
static_assert(rewrite::CommutativeMonoid<EmlTheory, Mul>);
static_assert(rewrite::CommutativeMonoid<EmlTheory, Add>);
static_assert(rewrite::AbelianGroup<EmlTheory, Mul>);   // via Recip
static_assert(rewrite::AbelianGroup<EmlTheory, Add>);   // via NegationEncoding
static_assert(rewrite::DistinctIdentityAbsorber<EmlTheory, Mul>);
static_assert(rewrite::NoCircularHomomorphisms<EmlTheory>);

// Backend coverage audit
static_assert(rewrite::BackendCoversTheory_v<
                  backend::gpu::eml::EmlBackend, EmlTheory, EmlTheory::Sig>);

}
```

Every failure is a named error type with the failing context in its
template arguments (Part VII).

---

## Part VII: Audits and error messages

### Named error types

Instantiation-trace diagnostics name the library's error types with their
failing arguments spelled out. Each error is a deliberately-unsatisfied
`static_assert` inside a helper template whose class name is searchable:

```cpp
namespace rewrite::errors {

template <class Op, class Rule, class MissingShape>
struct BackendDoesNotSupportShape {
    static_assert(sizeof(MissingShape) == 0,
        "BACKEND COVERAGE ERROR: this backend is missing a Lower "
        "specialization. See Op, Rule, and MissingShape in the "
        "instantiation trace.");
};

template <class Op, class RuleA, class RuleB>
struct ConflictingRules {
    static_assert(sizeof(RuleA) == 0,
        "RULE CONFLICT ERROR: two rules in the same program have "
        "equivalent normalized matches with overlapping scopes but "
        "different classifications.");
};

template <class Op>
struct MissingProgramFor {
    static_assert(sizeof(Op) == 0,
        "THEORY EXHAUSTIVENESS ERROR: the signature declares this "
        "operator but the theory lacks a ProgramFor<Op> specialization.");
};

template <class Op, class Program>
struct TerminalNotLast { /* ... */ };

template <class Theory>
struct NegationEncodingInverseLawMissing { /* ... */ };

template <class F, class TestCase>
struct ComputeTestVectorFailed { /* ... */ };

// ... one per audit failure mode

}
```

### `BackendCoversTheory`

Walks every rule-origin, checks its shape is in the backend's
`SupportedShapes`, and on miss instantiates
`BackendDoesNotSupportShape` with the originating `Op`, `Rule`, and
`Shape`:

```cpp
namespace rewrite {

template <class Origin, class SupportedSet>
struct detail::audit_origin {
    using shape = typename Origin::shape;

    static_assert(
        detail::type_list_contains_v<SupportedSet, shape>,
        "Backend does not support a required shape. See the named error "
        "type 'BackendDoesNotSupportShape' in the trace.");

    using diagnostic = std::conditional_t<
        detail::type_list_contains_v<SupportedSet, shape>,
        std::true_type,
        errors::BackendDoesNotSupportShape<
            typename Origin::op,
            typename Origin::rule,
            shape>>;

    using type = diagnostic;
};

template <class Backend, class Theory, class Sig>
struct BackendCoversTheory {
    using origins   = CollectShapeOrigins_t<Theory, Sig>;
    using supported = typename Backend::SupportedShapes;
    using audited   = typename detail::audit_all_origins<origins, supported>::type;
    static constexpr bool value = true;  // only reached if every audit passed
};

template <class Backend, class Theory, class Sig>
inline constexpr bool BackendCoversTheory_v =
    BackendCoversTheory<Backend, Theory, Sig>::value;

}
```

A missing shape produces diagnostic output naming the failing Op, Rule,
and Shape in the instantiation trace:

```
error: static assertion failed: ...
  in instantiation of 'rewrite::errors::BackendDoesNotSupportShape<
     theory::eml::Mul,
     rewrite::Rule<match::Shape<Mul, ...>, action::Normalize<...>,
                   meta::Tag<"mul_some_rule">>,
     rewrite::shapes::CallTree<plan_depth_5<...>>>'
```

The user sees the operator, the rule's name, and the missing shape in
one place. Fix: either (a) rewrite the rule structurally to produce a
supported shape, (b) add the shape to `SupportedShapes` and implement
`Lower<NewShape>`, or (c) discover the rule shouldn't exist.

### `NoConflictingRules` precision

Match equivalence is **structural equality on normalized Match types**.
After `NormalizeRule` renumbers variables, two matches are equivalent
iff their type expressions are identical. Under the semantic child
ordering commitment (Part II), commutative operators canonicalize their
child order at intern time, so a single `Shape<Mul, Exactly<One>, Var<0>>`
is the canonical form matching both `Mul(1, x)` and `Mul(x, 1)` — there
are no mirror-pair distinct matches to reconcile.

Scope overlap uses `rewrite::domain::Overlaps_v<S1, S2>`, which is
`!std::is_same_v<Intersect_t<S1, S2>, NeverDomain>`. Because `Intersect`
falls back to `Conjunction<D1, D2>` when theories don't specialize,
two scopes whose disjointness the theory hasn't declared count as
overlapping — conservative, and catches conflicts the theory didn't
anticipate.

Two rules conflict when:

1. Their normalized matches are structurally equal, AND
2. Their scopes overlap (`Overlaps_v<S1, S2>` is true), AND
3. Their classifications differ.

With post-intern canonical forms, "accidental" conflicts from authors
writing overlapping patterns are caught reliably — two authors writing
what they think are distinct `Mul(1, x)` vs `Mul(x, 1)` rules produce
equivalent normalized matches and either agree on classification
(harmless) or trigger the audit.

### `MeasureConsistency` audit (deferred)

Every classification implies an expected node-count change; the audit
verifies the implication holds on the actual `(Match, Action)` pairs:

```cpp
namespace rewrite {

// Each classification tag declares its expected reduction class:
//   Identity, Absorber, InverseCancel, InversePair, SelfResult → StrictDecrease
//   Homomorphism, HomomorphismWithInv, Distribution → PreserveWithSecondary
//   NegationInteraction, NegationCompose → PreserveEncoding
//   ConstantEval, Propagation → StrictDecrease
//   TerminalConstructor → Preserve
//   Rearrangement → Unknown (audit skips)

template <class Classification>
struct ExpectedMeasureClass;

template <class Theory>
concept MeasureConsistency = /* for each rule R in each ProgramFor<Op>:
    let C = ClassifyRule_t<Theory, R>
    let expected = ExpectedMeasureClass<C>::type
    let actual = node_count_delta(R::match, R::action)
    require: actual is consistent with expected
       (StrictDecrease: actual < 0
        PreserveWithSecondary: actual <= 0 AND secondary_measure decreases
        PreserveEncoding: actual <= 0 AND rewrite is non-cyclic in encoding)
    on violation: MeasureMismatch<Rule, Expected, Actual> */;

}
```

First consumer of `InterpretForStatic`. The library can ship
`ExpectedMeasureClass` specializations for every classification tag;
the fold over `CanonicalProgramFor_t` produces a per-rule measure
report. Deferred but API-reserved.

### The audit set

| Audit | What it checks | Error type |
| --- | --- | --- |
| `TheoryExhaustiveFor<Sig, Theory>` | Every op in Sig has a `ProgramFor` | `MissingProgramFor<Op>` |
| `NoConflictingRules<Theory>` | No two rules with equivalent normalized matches + overlapping scopes + different classifications | `ConflictingRules<Op, RuleA, RuleB>` |
| `ProgramC<Program>` (implicit per op) | Exactly one `Terminal`; it is last | `TerminalNotLast<Op, Program>` |
| `NegationEncodingConsistent<Theory>` | If `NegationEncoding` declared: `InverseOp(Form(x), x) → 0` exists; double-negation rule exists | `NegationEncodingInverseLawMissing<Theory>` et al. |
| `CommutativeMonoid<Theory, Op>` | Left + Right `Identity` classifications present | `MissingIdentity<Theory, Op, Side>` |
| `AbelianGroup<Theory, Op>` | `CommutativeMonoid` + `InverseCancel` | `MissingInverseCancel<Theory, Op>` |
| `DistinctIdentityAbsorber<Theory, Op>` | Identity seed ≠ Absorber seed | `IdentityAbsorberCollision<Theory, Op, Seed>` |
| `NoCircularHomomorphisms<Theory>` | No Inward + Outward pair for same (Outer, Inner, Wrap) | `CircularHomomorphism<Outer, Inner, Wrap>` |
| `BackendCoversTheory_v<Backend, Theory, Sig>` | Every origin shape is in `SupportedShapes` | `BackendDoesNotSupportShape<Op, Rule, Shape>` |
| `NoDuplicateShapes_v<SupportedShapes>` | No structural duplicates in the backend's shape tuple (catches hand-spec + metaprogram collisions that would bloat the `TreeKont` registry) | static_assert message (no dedicated error type — structural property) |
| `ComputeC<F>` (implicit) | `F::apply` passes all `F::test_vectors`; properties hold | `ComputeTestVectorFailed<F, TestCase>` |
| `ComputePrimitiveConsistent<F>` | Well-formedness audit over a primitive's declared `properties_of<F>` (commutativity, identity, absorber, inverse) against `F::apply` over a bounded rational domain; theory-level specializations live in `theory/eml/compute_properties.cuh` | `ComputeTestVectorFailed<F, TestCase>` |
| `MeasureConsistency<Theory>` | Every rule's classification-implied measure matches its AST node-count delta. Classes: `StrictDecrease` (Identity / Absorber / SelfResult / InverseCancel / InversePair / ConstantEval / Propagation), `PreserveWithSecondary` (Homomorphism / HomomorphismWithInv — preserves node count, decreases a secondary measure), `PreserveEncoding` (NegationCompose / NegationInteraction), `Unknown` (skipped: Rearrangement, Distribution, Terminal) | `MeasureMismatch<Rule, Expected, Actual>` |

All errors carry specific types in their template arguments so
diagnostics are grep-friendly.

### Audit negative-tests (scaffold)

Each audit's correctness requires that it FAILS when given a theory
that breaks its invariant — silent-pass is the most dangerous failure
mode for compile-time static_asserts. The audits ship with no
negative-test harness in the initial drop. When one is added, it
would live at `crates/gpu-search/tests/audit_negatives.cu` and follow
this shape:

```cpp
// Compile each fragment with `#if AUDIT_NEG_<tag>` and assert that the
// expected error template appears in the compile output. Runs under
// `cargo test --features audit-negatives` (a feature that exposes the
// failing compilations as expected-fail build steps).

#if AUDIT_NEG_MISSING_PROGRAM_FOR
struct BadTheory { using Sig = Signature<Foo>; /* no ProgramFor<Foo> */ };
static_assert(TheoryExhaustiveFor<BadTheory::Sig, BadTheory>::value);
// expected: errors::MissingProgramFor<Foo>
#endif

#if AUDIT_NEG_CONFLICTING_RULES
// Two rules with equivalent normalized matches + overlapping scope +
// different classifications.
#endif

// ... one fragment per audit, one per named error type.
```

Per-audit negative fragments needed: `MissingProgramFor`,
`ConflictingRules`, `TerminalNotLast`, `NegationEncodingInverseLawMissing`,
`MissingIdentity`, `MissingInverseCancel`, `IdentityAbsorberCollision`,
`CircularHomomorphism`, `BackendDoesNotSupportShape`,
`ComputeTestVectorFailed`, `MeasureMismatch`, plus the duplicate-shapes
`static_assert` message.

---

## Part VIII: The categorical structure

The rewrite library is not accidentally tree-shaped. It is a free
algebra over the operations of the rewrite language, with interpreters
as catamorphisms. This framing is earned, not decorative:

- `Program` is a real AST with a published grammar.
- `Seq` forms a monoid under concatenation (identity: `Seq<>`;
  associativity collapses to flat form via `NormalizeProgram`).
- `Scoped` is functorial in its inner Program (nested scopes intersect;
  `AnyDomain` is the identity functor).
- `InterpretForRuntime` and `InterpretForStatic` are both catamorphisms
  over the same AST; additional interpreters (docs, egglog, measure
  checker) are additive files.

The monoid and functor laws on the AST make refactorings — "move this
rule to a shared universal fragment," "collapse nested scopes," "flatten
this Seq" — obviously semantics-preserving. That is what makes the
algebraic framing worth adopting in implementation, not just as
exposition.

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
deliberately absent: rewrites don't bind the result of one rule into the
match of the next. The chosen strategy is innermost-first, single-pass.

### Future interpreters

Additional interpreters consume `CanonicalProgramFor_t<Theory, Op>`
without touching the library core or existing interpreters:

- **Docs emitter** — folds the AST to Markdown/LaTeX; each `Rule` emits
  its `Meta::name` plus a rendering of `Match → Action`.
- **Egglog generator** — folds to `.egg` forms; each `Rule` emits a
  `(rewrite lhs rhs :ruleset basis)` form with `:subsume` derived from
  `Return` vs `Normalize`.
- **Measure checker** — folds checking each `Rule`'s classification-implied
  reduction measure is consistent with its `Match → Action` node count.
- **Cost estimator** — folds to a `PreShape → PostCost` function for the
  CPU-side planner.

Each is a single file consuming the static interpreter scaffold. Adding
one is purely additive.

---

## Part IX: Adversarial analysis

### Risk: PTX divergence from hand-written

The library promises compile-time erasure. The guarantee rests on:

- `if constexpr` in `applies` constexpr bools discards inapplicable
  branches before code generation.
- `__forceinline__` on every `try_fire`, `run`, and `Lower::emit`.
- Fully template-resolved dispatch; no runtime dispatch on Program node
  types.

**Failure mode**: NVCC gives up inlining deep template chains.
Symptoms: extra local memory spills, lower IPC, register increase.

**Mitigation**: within-commit bisection. If PTX regresses at the
landing gate, swap one operator's `ProgramFor` specialization at a time
back to its pre-framework body, rerun the gate, identify the offender,
fix (usually `__always_inline__` on the offending method), restore the
framework version.

### Risk: compile-time blow-up

Type-level classification, shape extraction, normalization, and audits
all happen at compile time. For EML (6 operators, ~15 rules per
operator, ~10 distinct shapes), the `InterpretOp_t` instantiation count
is ~600 triples × several rules each ≈ 2500 `try_fire` instantiations.
Within the 3-minute compile-time budget for each kernel TU.

**Mitigation already applied**: kernel entry points are split
across `kernel_search.cu`, `kernel_pilot.cu`, and
`kernel_frontier_ep.cu`. Each TU compiles independently, so
adding a new kernel or growing one doesn't inflate the others'
compile time. If a single TU ever exceeds the budget, split it
further — one TU per operator's `alg_handler_for<Op>` works on
CUDA 12 + sm_89 via `-rdc=true` with `nvlink` at the final
stage. Note: including multiple `.cuh` headers into one `.cu`
does *not* stratify instantiation; only separate TUs help, because
NVCC memoizes per-TU, not across headers in one TU.

### Risk: NVCC language-feature gaps

The design uses C++20 features NVCC may not uniformly support on
sm_89 with the CUDA 12.x toolchain we target:

- **Compile-time string NTTPs** (`meta::Tag<"mul_rat_rat">`) — require
  C++20 class-type NTTPs. NVCC 12.2+ supports; older 12.x versions have
  patchy behavior.
- **`consteval` iterating `std::array`** — used in
  `verify_compute_tests<F>`. Must run on the host side during the
  `concept ComputeC<F>` check; NVCC dispatches correctly when the
  function is `consteval` (not just `constexpr`).
- **Concept-with-`requires`-body lambdas** — used in several audits.
  NVCC 12.x has been finicky historically; verify the specific clauses
  we use.
- **`__host__ __device__ constexpr`** for `Compute::apply` — the same
  function body must compile identically for host (test-vector
  verification) and device (runtime execution). Pre-req for
  `rewrite::computes::*` to be both usable on-device and spec-verified
  at compile time.
- **Recursive template instantiation depth** — `Konts` dispatch and
  `InterpretForRuntime` Seq recursion hit NVCC's template-recursion
  limit if theories grow very large. Current budget: well below 900.

**Mitigation**: a pre-landing `rewrite/_nvcc_smoke.cu` exercises all
features at the scale the library uses. It lands as step 0 of the
implementation plan. If the smoke test doesn't compile, the design
adapts to what NVCC accepts before further work proceeds.

### Risk: ordering dependence

Ordered first-match dispatch means rule order affects performance and
(in principle) correctness. Mitigations:

1. `NoConflictingRules` audit rejects any two rules with equivalent
   normalized matches and different classifications.
2. `Terminal<Op>` is required last in every program (`ProgramC`).
3. `Meta::priority` is reserved for declaring intent; the library can
   reorder to respect declared priorities and warn if declared order
   conflicts with dispatch order.

### Risk: debuggability

When a simplification fires wrong, the stack trace points into
`InterpretForRuntime<backend::gpu::eml::EmlBackend, EmlTheory, Mul, Rat, Var0>::run`.
Mitigations:

- Every `Rule` carries `Meta::name` (required).
- `KERNEL_TRACE_RULES` build flag: each fired rule `printf`s its name
  and `(Op, A, B)`. Release builds strip it.
- CPU-side unit tests per rule: each test names the rule it expects to
  fire and fails if it stops firing.

### Risk: rule contradiction

Two rules declaring contradictory behavior. Mitigations (layered):

1. `NoConflictingRules` compile-time audit.
2. `DistinctIdentityAbsorber` and similar algebraic audits.
3. Property-based fuzzing (CPU) with invariant checks.
4. Differential testing against egglog once the egglog interpreter lands.

### Risk: compile-time DSL cannot express a needed rule

The library ships a full Match DSL (arbitrary `Shape` nesting, linearity
via `SameId`, typed predicates via `Where`/`Satisfies`) and a complete
expression/action algebra (`Ref`, `Canonical`, `Build`, `Compute`,
`Return`, `Normalize`). Every rule in Appendix C classifies to a named
category; zero `Rearrangement`s on the current rule set.

If a future rule needs a shape the vocabulary doesn't cover, the response
is to extend the vocabulary — add a classification tag, add a shape tag,
add the corresponding `Lower` specialization. Per-rule escape hatches are
not the mechanism; the library is ours to evolve.

### Risk: confluence / termination not enforced

The library doesn't prove confluence or termination at the initial drop.
Every `Rule`'s classification implies a reduction-measure class, but no
interpreter verifies the implication yet.

**Mitigations**:

1. Prose invariants documented in Part II.
2. Overflow counter in the kernel — termination failure surfaces as a
   spike in `overflow_count` in CI.
3. Future `MeasureInterp` static termination check (an additive file
   over `InterpretForStatic`).

### Risk: the abstraction becomes the product

Real risk amplified by atomic landing. Mitigation: the library is sized
to the rule set it serves. Features not needed by the current rule set
(e.g., `Guarded<G, R>` with concrete Guards beyond `HasUndef`-style
scoping; the static interpreter scaffold with no consumer) are reserved
as API surface but unimplemented. The initial drop measures value by:
reduced duplication, explicit canonical-form commitment,
named-and-audited rule set, mechanically synthesized Kont registry.
Further abstraction waits for real consumers.

### Risk: unused `Guarded` Program constructor

No current EML rule requires `Guarded<G, R>`; every runtime predicate
is expressible as `Where<Pred>` / `Satisfies<N, Pred>` attached to the
Match. The initial drop keeps `Guarded` in the Program grammar (the
Interpret scaffold handles it uniformly for a trivial amount of code)
but ships no concrete Guard types.

**Mitigation**: the first rule that needs a gate not expressible as a
Match predicate — e.g., a cross-operand state invariant the matcher
can't observe — lands its Guard type then. If none materialize after a
full cycle of rule additions, `Guarded` is deleted in a follow-up
cleanup commit.

### Risk: `Target` / `build_target` integration

The landed refactor introduced `Targets = std::tuple<TargetExp, TargetLn, ...>`
in `eml_search_basis.cuh` — these describe search endpoints (the
expressions the search compares against), not rewrite rules. The
rewrite framework must not accidentally absorb them into its machinery.

**Mitigation**: `Target` types stay in the theory layer, and their
existing type-list dispatch in `build_target` is unchanged. The rewrite
framework operates on normalization during the search step; `Target`
operates on the goal comparison. The two systems communicate only
through interned `Expr` handles. Explicit boundary: no `Target` type
appears inside any `rewrite::` or `backend::gpu::` namespace.

---

## Part X: Implementation plan

The framework lands in a single commit. The order below is how files are
written during the commit, not a delivery schedule — nothing ships until
everything ships.

0. **NVCC smoke test.** Write `rewrite/_nvcc_smoke.cu` exercising every
   C++20 feature the library depends on at meaningful scale (string
   NTTPs, consteval verification, concepts with lambdas, template-list
   metaprogramming up to a few hundred types, `__host__ __device__
   constexpr`). If the smoke test doesn't compile cleanly under the
   target CUDA 12.x toolchain on sm_89, halt and adapt the design
   before proceeding. This is the only step that runs first; it is
   kept and committed alongside the rest as a regression test.

1. **Write `rewrite/` library files:**
   - `signature.cuh` — `ArityOf`, `KindsAllowed`, `Signature`.
   - `program.cuh` — Program AST.
   - `match.cuh` — Match AST.
   - `expr.cuh` — Expression algebra.
   - `action.cuh` — Action wrappers.
   - `meta.cuh` — Meta types (name, priority).
   - `normalize.cuh` — `NormalizeRule`, `NormalizeProgram`,
     `CanonicalProgramFor_t`.
   - `classify.cuh` — `ClassifyRule` and the classification vocabulary.
   - `shape.cuh` — Shape tags, `ShapeOf`, `CollectShapeOrigins`,
     `CollectShapes`.
   - `concepts.cuh` — `RuleC`, `ProgramC`, `MatchC`, `ActionC`,
     `ComputeC`, `PredicateC`, `DomainC`, `SignatureC`.
   - `audits.cuh` — `TheoryExhaustiveFor`, `NoConflictingRules`,
     `CommutativeMonoid`, `AbelianGroup`, `DistinctIdentityAbsorber`,
     `NoCircularHomomorphisms`.
   - `errors.cuh` — Named error types.
   - `encoding.cuh` — `NegationEncoding` + `NegationEncodingConsistent`.
   - `computes.cuh` — Compute primitive vocabulary + `Compose`; each
     primitive's declared properties and CI-verified semantics.
   - `predicates.cuh` — Predicate primitive vocabulary + boolean
     combinators.
   - `plan.cuh` — Plan / Stage / Tail / Slot / SavedRef / Result types;
     resolver library (`resolve_head`, `resolve_barg`, `fill_saved`);
     generic Stage and Tail methods.
   - `interpret_runtime.cuh` — `InterpretForRuntime` scaffold.
   - `interpret_static.cuh` — `InterpretForStatic` scaffold (API reserved).

2. **Write `backend/gpu/` files (generic runtime):**
   - `decision.cuh` — generic `SavedFrameN<N>` template, `DecisionT<SF>`
     template, helper constructors.
   - `konts.cuh` — `TreeKont`, `KontsFor`,
     `CollectKontsFromShapes`, generic `kont_dispatch_impl`.
   - `lower.cuh` — generic `Lower<ShapeTag>` specializations (shape
     families only; no theory-specific types).
   - `hylo.cuh` — Trampoline (unchanged structurally).
   - `kind_switch.cuh` — `switch_over_kinds<Universe>` helper.

3. **Write `backend/gpu/eml/` files (EML-specific runtime glue):**
   - `alg.cuh` — EML `Alg` tag definitions (`AlgMul`, …, `AlgRecip`),
     `Algs` tuple, `alg_index_v`, `alg_tag_for<Op>`.
   - `supported_shapes.cuh` — `SupportedShapes` declaration,
     `kMaxSavedSlots`, concrete `SavedFrame` / `Decision` / `Frame`
     aliases, `Konts` typedef, `kont_index_v`, `kont_dispatch`.
   - `match_eval.cuh` — `MatchAppliesAt`, `MatchExtractBindings`,
     `MatchValueCheck` implementations.
   - `alg_handlers.cuh` — `alg_handler_for<Op>` per EML op; the
     `hylo`-invoked dispatch layer.
   - `handlers.cuh` — `EmlBackend` aggregate bundling the handler types
     for `InterpretForRuntime`.

4. **Write `theory/eml/` files:**
   - `seeds.cuh` — Canonical seed declarations.
   - `domains.cuh` — `FiniteDomain`, `HasOneInfinite`, `HasUndef`,
     `AnyDomain`, `Intersect` specializations.
   - `theory.cuh` — `EmlTheory`, `ProgramFor<Op>`, `NegationEncoding`.
     Rules use `rewrite::computes::*` and `rewrite::predicates::*`
     primitives directly — no theory-specific Compute types.
   - `audits.cuh` — The `static_assert` audit block.

5. **Write `syntax/eml/` files:**
   - `syntax/eml/kinds.cuh` — relocated from `eml_rewrite_language.cuh`;
     pure kind tag structs (`Mul`, `Sub`, `Add`, `Ln`, `Exp`, `Recip`,
     `Rat`, `Var0`, `Var1`, `Undef`, `NegInf`, `PosInf`).
   - `syntax/eml/arity.cuh` — `rewrite::ArityOf<Op>` and
     `rewrite::KindsAllowed<Op>` specializations for each EML op.

6. **Rewrite the kernel's `*Case<A, B>` specializations** to a single
   delegator that calls `InterpretForRuntime<backend::gpu::eml::EmlBackend,
   EmlTheory, Op, ChildKinds...>::run(...)`. Retire the per-kont
   hand-coded tags. The `hylo` trampoline is unchanged structurally;
   its `Frame` grows a `SavedFrame` slot.

7. **Run the full verification gate.**

### Verification gate (single, at landing)

- `rewrite/_nvcc_smoke.cu` compiles cleanly under the target CUDA
  12.x toolchain.
- `nvcc -ptx -arch=sm_89` compiles cleanly.
- `cargo build --release -p tree-search --features gpu` compiles cleanly.
- `cargo test` — all existing tests pass.
- `search 17 mul --gpu` — 8 hits, structurally identical to baseline.
- `bench mul --max-k 17 --runs 3` — duration, regs, occupancy, IPC, L1
  hit, L2 hit all within 5% of the 77 ms / 37 regs / 82% / 2.75 / 74% /
  100% baseline.
- Compile time for each kernel TU (`kernel_search.cu`,
  `kernel_pilot.cu`, `kernel_frontier_ep.cu`) under 3 minutes.
- Full search over the paper-verified targets (exp, ln, neg, recip, sub,
  add, mul, div, sqr) reproduces the K values from the repo's tracked
  `reductions.csv` (the 7/8 paper matches we already have).
- With `KERNEL_TRACE_RULES` enabled, per-rule firing counts on the
  `mul K=17` search match the pre-framework baseline (each named rule
  fires the expected number of times; no rule silently disappears or
  appears). Captured via `cargo test --features rule-tracing`.

### Failure mode and bisection

If PTX regresses at the landing gate, bisection happens *within the
commit*: swap one operator's `ProgramFor` specialization at a time back
to its pre-framework body, rerun the gate, identify the offender, fix
(usually an `__always_inline__` addition), restore the framework version.
This adds debugging cost at failure time versus a phased alternative, but
is the price of not maintaining two theory implementations in parallel.

### Decision points

Re-open this doc and update Part X if any of these happen post-landing:

- Post-landing PTX regression > 5% appears in a later ncu run.
- Compile time exceeds 3 minutes after an unrelated edit.
- A second basis materializes — revisit the "single basis per binary"
  constraint; consider extracting `rewrite::` to a shared crate.
- The classification vocabulary gains a `Rearrangement` for a rule that
  should be classifiable — extend the vocabulary.
- A real consumer materializes for `InterpretForStatic` (egglog, docs,
  measure checker).

---

## Appendix A: Glossary

| Term | Meaning |
| --- | --- |
| Action | Control wrapper over an expression: `Return<E>` or `Normalize<E>`. |
| AST (for rewrites) | The tree type defined by `Program ::= Seq \| Scoped \| Guarded \| Rule \| Terminal`. |
| Basis | The set of operators + rules for a target language (EML here; future trig, boolean, etc.). |
| Bindings | `Bindings<N>` — tuple of Exprs indexed by normalized `Var<N>` positions; produced by `MatchExtractBindings`, consumed by `MatchValueCheck` and `Lower`. |
| Bounded trust point | A typed callback site with a known contract (e.g., `Compute<F>::apply`). Not an escape hatch; library sees structure. |
| Canonical form | The normal form an expression rewrites to, given the theory's rules. |
| Canonical seed | A declared fixed pool slot for a canonical value (`EXPR_RAT_ZERO`, `EXPR_VAR0`, etc.). |
| Catamorphism | A structural recursion over an algebraic data type. `InterpretForRuntime` and `InterpretForStatic` are catamorphisms over the Program AST. |
| `ChildExprs<Ks...>` | Aggregate of operand Exprs with their compile-time kinds; populated by the alg-dispatch bridge, consumed by `InterpretForRuntime`. |
| Classification | Library-computed tag naming a rule's algebraic role, derived from normalized (Match, Action). |
| `ClassifyRule` | Priority template that returns the classification tag for a rule. |
| Combinator | A constructor of the rewrite AST that takes inner programs (`Seq`, `Scoped`, `Guarded`). |
| Compute | An expression-algebra leaf representing a computation of a literal value from bound values. The primitive must be one of `rewrite::computes::*` or a `Compose` over them; authors don't supply custom `apply` bodies. |
| Decision | The return type of alg/kont handlers: `{DONE, TAIL, CALL}` with payloads. A backend type (templated over `SavedFrame`). |
| Domain | A compile-time predicate over arity + child-kind tuples, used by `Scoped`; satisfies `DomainC`. |
| `EmlBackend` | The aggregate in `backend::gpu::eml::` bundling every handler (`MatchAppliesAt`, `MatchExtractBindings`, `MatchValueCheck`, `Lower`) that `InterpretForRuntime` consumes. |
| Equation | A symmetric mathematical statement (`Ln(Mul a b) = Add(Ln a, Ln b)`). Has no preferred direction. |
| Expression | RHS semantic algebra: `Ref`, `Canonical`, `Build`, `Compute`. Backend-agnostic. |
| Expr (GPU) | The 2-byte type-erased expression handle in the runtime. |
| Free algebra | The algebraic structure generated by a signature with no additional axioms. Programs form a free algebra. |
| Guard | A runtime predicate with a static `check(...)` method. Used by `Guarded<G, R>`. |
| Homomorphism | A structure-preserving map between algebraic structures. |
| Interpreter | A catamorphism over the Program AST producing a specific artifact. |
| `InterpretForRuntime` | Decision-emitting catamorphism; drives the kernel's runtime rewriting. |
| `InterpretForStatic` | String/data-producing catamorphism; reserved for docs / egglog / measure-checker interpreters. |
| Intern | Pool deduplication. `intern_for<Op>(s, cs)` is the arity-polymorphic wrapper. |
| Intersect | `rewrite::domain::Intersect<D1, D2>` — library trait theories specialize to declare disjoint or simplifying domain pairs. |
| Involution | An operation that is its own inverse: `F(F(x)) = x`. |
| Kind | A constructor type (`Mul`, `Sub`, `Ln`, `Rat`, `Undef`, ...). |
| Kont | Synthesized continuation type for a CALL decision. Registered in `Konts` with a compile-time index. |
| Lowering | Translation of a semantic Action to execution-layer `Decision`. Library-parameterized via `Lower<ShapeTag>` specializations. |
| Match | A pattern that recognizes an expression shape. Expressed in the Match DSL. |
| `MatchAppliesAt` | Backend handler returning compile-time applicability of a Match at `(Op, ChildKinds...)`. |
| `MatchExtractBindings` | Backend handler that walks the pool following Match's Shape structure and returns `Bindings<N>`. |
| `MatchValueCheck` | Backend handler that evaluates a Match's runtime leaves (`Exactly`, `RatLit`, `SameId`, `Where`, `Satisfies`) against `Bindings`. |
| Meta | A `Rule`'s metadata: name, priority. No load-bearing semantic content. |
| Monoid | An algebraic structure with associative binary op and identity. `Seq` is a monoid under concatenation. |
| NegationEncoding | Theory-level declaration that a specific Match pattern encodes negation in the basis. |
| `NeverDomain` | The empty domain; `Intersect<...>` produces it when the theory declares a pair disjoint; `NormalizeProgram` drops `Scoped<NeverDomain, P>`. |
| Normalization | Library passes (`NormalizeRule`, `NormalizeProgram`) producing canonical AST forms consumed by downstream machinery. |
| Orientation | The direction a rewrite fires. Part of the classification (`Homomorphism<..., Inward>` vs `..., Outward`). |
| `Plan` | `plan::Seq<Stage..., Tail>` — CPS-transformed encoding of a `CallTree<...>` action, one stage per Normalize level. |
| Predicate (`predicates::*`) | A library-provided structural predicate (`IsFinite`, `RatEqualsLit<V>`, etc.) plus combinators (`And`, `Or`, `Not`, `All`, `Any`). Used in `Where` and `Satisfies`; authors don't supply custom `check` bodies. |
| `resolve_head` / `resolve_barg` / `fill_saved` | Library-internal resolvers that realize `Plan` stages: `resolve_head` evaluates a `HeadExpr` from `Bindings`; `resolve_barg` evaluates a `BArg` from `SavedFrame` + incoming result; `fill_saved` populates a `SavedFrame` from `Bindings`. Generic implementations; used by Stage's and Tail's methods. |
| Pool | The per-thread fixed-size `Node[POOL_SIZE]` storing all live expressions. |
| Program | The AST representing an operator's complete rewrite behavior. |
| Reduction measure | The quantity a rewrite decreases (or preserves, for encoding interactions) for termination. Implied by classification. |
| Rule | The leaf of the rewrite AST: `Rule<Match, Action, Meta>`. |
| `SavedFrame` | Fixed-size `Expr` array carrying a continuation's saved operands; sized by `max_saved_slots_v`. |
| Scope | A rule's effective domain: the `Intersect` of every enclosing `Scoped<D, ...>`. Computed by `ScopeOf<Program, Rule>`. |
| Shape | Lowering-time classification of an Action (`PureReturn`, `TailInto<Op>`, `CallTree<Plan>`, etc.). |
| `ShapeOf` | Library trait returning the shape tag for a normalized Action. |
| Signature | Minimal operator declaration: `Signature<Op...>` + `ArityOf<Op>` + `KindsAllowed<Op>` specializations. |
| `SavedRef<I>` | Placeholder in a `Plan` `BArg` standing for position I in the `SavedFrame`. Valid only in BArgs (read at continuation-fire time). |
| `Slot<N>` | Placeholder in a `Plan` `HeadExpr` / `Saved` standing for `Bindings[N]`. Valid at CALL-site resolution (`prepare_head`, `prepare_saved`). |
| Stage | `plan::Stage<Alg, HeadExpr, Saved, BuildOp, BArgs>` — one continuation level of a CPS Plan. |
| State | Per-thread rewrite state: pool + pool_size + overflow flag. |
| Syntax | Kind declarations + `ArityOf` + `KindsAllowed` specializations. Separate from theory. |
| Terminal | The unconditional fallback rewrite `Terminal<Op>` that interns the node as-is. Always last in a Seq. |
| Theory | A named collection of rewrites + canonical form + encoding declarations (`EmlTheory`). |
| `TreeKont<Stage, Rest>` | Synthesized continuation type for tree-shaped `CallTree<Plan>` shapes; handles one stage of the plan. |

## Appendix B: File references

### Current kernel source (unchanged by the drop)

- `src/kernel_search.cu` — kernel entry: baseline Catalan search.
- `src/kernel_pilot.cu` — kernel entry: pilot fingerprints.
- `src/kernel_frontier_ep.cu` — kernel entry: frontier-DP join.
- `src/rewrite_search_kernel.cuh` — generic search loop.
- `src/rewrite_kernel_config.cuh` — compile-time constants.
- `src/flat_pool_machine.cuh` — State + intern.
- `src/eml_search_basis.cuh` — Leaf alphabet, combine, Target. Target
  dispatch is orthogonal to the rewrite framework and stays as-is.

### Files to relocate or retire

- `src/eml_rewrite_language.cuh` — split across `src/syntax/eml/`:
  `kinds.cuh` (kind tags + `Kind` concept + `KindPriority`), `expr.cuh`
  (runtime `Expr` / `Id` / `Node` handles), and `arity.cuh` (`ArityOf` /
  `KindsAllowed` specializations). No content change; pure relocation.
- `src/eml_rewrite_theory.cuh` — retired. `*Case` specializations are
  replaced by the `InterpretForRuntime` delegator in
  `src/backend/gpu/eml/handlers.cuh`. Hand-coded `Alg` / `Kont` tag
  definitions are retired in favor of the synthesized registry.
- `src/term_rewrite_core.cuh` — moved to `src/syntax/core.cuh`. Holds
  the basis-agnostic kind-options vocabulary (`NullaryKind`, `UnaryKind`,
  `BinaryKind`, `ValueKind`, arity/finiteness/commutativity tags,
  `index_of_v`, `tuple_head_t`).
- `src/term_rewrite_dispatch.cuh` — moved to `src/syntax/eml/dispatch.cuh`.
  The `visit_expr` dispatch is EML-specific (operates on
  `syntax::eml::Expr`) and lives with the rest of the syntax layer.

### Files to create

**`rewrite/` library:**

- `rewrite/signature.cuh` — `ArityOf`, `Signature`.
- `rewrite/program.cuh` — Program AST.
- `rewrite/match.cuh` — Match AST.
- `rewrite/expr.cuh` — Expression algebra.
- `rewrite/action.cuh` — Action wrappers.
- `rewrite/meta.cuh` — Meta types.
- `rewrite/normalize.cuh` — `NormalizeRule`, `NormalizeProgram`,
  `CanonicalProgramFor_t`.
- `rewrite/classify.cuh` — `ClassifyRule` + classification types.
- `rewrite/shape.cuh` — Shape tags, `ShapeOf`, `CollectShapes`,
  `CollectShapeOrigins`.
- `rewrite/concepts.cuh` — `RuleC`, `ProgramC`, `MatchC`, `ActionC`,
  `ComputeC`, `PredicateC`, `DomainC`, `SignatureC`, `TheoryC`.
- `rewrite/scope.cuh` — `ScopeOf_t<Program, Rule>` walker and
  `CollectShapeOrigins_t<Theory, Sig>` (`ShapeOrigin<Op, Rule, Shape>`).
- `rewrite/audits.cuh` — `TheoryExhaustiveFor`, `NoConflictingRules`,
  `CommutativeMonoid`, `UnconditionalCommutativeMonoid`, `AbelianGroup`,
  `DistinctIdentityAbsorber`, `NoCircularHomomorphisms`,
  `BackendCoversTheory` (with ShapeOrigin-based diagnostics),
  `NegationEncodingConsistent`, `MeasureConsistency`,
  `NoDuplicateShapes`.
- `rewrite/algebra_laws.cuh` — compile-time static_asserts proving the
  Seq-monoid / Scoped-functor identities (Part VIII).
- `rewrite/errors.cuh` — Named error types
  (`BackendDoesNotSupportShape`, `ConflictingRules`, etc.).
- `rewrite/encoding.cuh` — `NegationEncoding` +
  `NegationEncodingConsistent`.
- `rewrite/computes.cuh` — `computes::RatAdd`, `RatSub`, `RatMul`,
  `RatNeg`, `Compose`. Each primitive ships with declared properties;
  CI-side exhaustive verification over bounded domains + symbolic
  property checks. Additional primitives (`RatRecip`, `RatAbs`,
  `RatFromInt`, `RatCompare`) are reserved in the vocabulary but not
  shipped until a theory needs them.
- `rewrite/predicates.cuh` — `predicates::KindEquals`, `IsFinite`,
  `IsInfinite`, `IsUndef`, `IsRat`, `RatEqualsLit`, `RatInRange`,
  `RatPositive`, `RatNegative`, `RatZero`, `RatNonZero`, `RatEq`,
  `RatLess`, plus combinators `And`, `Or`, `Not`, `All`, `Any`.
- `rewrite/plan.cuh` — `plan::Stage`, `plan::Tail`, `plan::Seq`,
  `plan::Slot`, `plan::SavedRef`, `plan::Result`, `plan::BuildArgs`,
  and the `resolve_head` / `resolve_barg` / `fill_saved` resolver library.
- `rewrite/interpret_runtime.cuh` — `InterpretForRuntime` scaffold.
- `rewrite/interpret_static.cuh` — `InterpretForStatic` scaffold
  (API reserved).

**`backend/gpu/` generic GPU runtime (theory-agnostic):**

- `backend/gpu/decision.cuh` — `Decision`, `Frame`, `SavedFrame`.
- `backend/gpu/alg.cuh` — generic `Alg` tag-list machinery.
- `backend/gpu/konts.cuh` — `TreeKont` (template), `KontsFor`,
  `CollectKontsFromShapes`, `kont_dispatch_impl`, `kont_index_v`.
- `backend/gpu/hylo.cuh` — Trampoline (unchanged structurally).
- `backend/gpu/kind_switch.cuh` — `switch_over_kinds<Universe>` helper
  used by the alg-dispatch bridge.

**`backend/gpu/eml/` EML-specific backend layer:**

- `backend/gpu/eml/alg.cuh` — EML `Alg*` tags (`AlgMul`, `AlgSub`,
  `AlgAdd`, `AlgRecip`, `AlgLn`, `AlgExp`) + the `Algs` tuple.
- `backend/gpu/eml/rewrite_logic.cuh` — `Decision` / `SavedFrame` /
  `Frame` typedefs + the three Decision factories (`done` / `tail` /
  `call`). The hand-coded `*Case<A, B>` specializations and Konts that
  originally lived here were retired in #34 / #35.
- `backend/gpu/eml/resolve.cuh` — `resolve_head` / `resolve_barg` /
  `fill_saved` Strategy-I resolvers consumed by `Lower<CallTree>`.
- `backend/gpu/eml/supported_shapes.cuh` — `SupportedShapes` declaration
  and the `derive::build_to_plan` metaprogram that synthesizes
  `canonical_plan` specializations (including the multi-non-flat
  `Identity + CarrySaved` form for `RawRecipMul`).
- `backend/gpu/eml/lower.cuh` — `Lower<ShapeTag>` specializations naming
  `theory::eml` types.
- `backend/gpu/eml/match_eval.cuh` — `MatchAppliesAt`,
  `MatchExtractBindings`, `MatchValueCheck` implementations.
- `backend/gpu/eml/handlers.cuh` — `EmlBackend` aggregate, the generic
  `AlgEntry<Op>` template (unifies binary and unary dispatch), the
  `sym_*` helpers, and `EmlRuntime`.

**`theory/eml/` EML theory:**

- `theory/eml/seeds.cuh` — Canonical seed declarations.
- `theory/eml/domains.cuh` — Domain predicates + `Intersect` specializations.
- `theory/eml/theory.cuh` — `EmlTheory`, `ProgramFor<Op>`,
  `NegationEncoding`. Compute primitives are used from
  `rewrite::computes::*`; predicates from `rewrite::predicates::*`. No
  theory-level `computes.cuh` — the closed DSL requires authors to use
  library-provided primitives only.
- `theory/eml/compute_properties.cuh` — theory-specific
  `theory_properties_of<Prim>` specializations (IdentityOn,
  RightIdentityOn, AbsorberOn with theory-chosen seeds) +
  `OverflowPolicy<backend::gpu::State>` + `BackendRatIntern<State>` +
  `BackendInternFor<State>` specializations.
- `theory/eml/plan_properties.cuh` — `rewrite::plan::has_unwrap_rule`
  specializations (currently `<Recip>` only).
- `theory/eml/audits.cuh` — `static_assert` audit block tying
  `kMaxSavedSlots` to `rewrite::max_saved_slots_v<SupportedShapes>`
  and `HYLO_STACK_SIZE` to the deepest plan's stage count.

**`syntax/` layer:**

- `syntax/core.cuh` — basis-agnostic kind-options vocabulary (see
  "Files to relocate or retire" above).

**`syntax/eml/` EML syntax layer:**

- `syntax/eml/kinds.cuh` — kind tags (`Mul`, `Sub`, `Add`, `Ln`, `Exp`,
  `Recip`, `Rat`, `Undef`, etc.) + `KindPriority` for semantic child
  ordering (Part II canonicalization).
- `syntax/eml/expr.cuh` — runtime `Expr` / `Id<K>` / `Node` handles.
- `syntax/eml/arity.cuh` — `rewrite::ArityOf<Op>` / `KindsAllowed<Op>`
  specializations.
- `syntax/eml/dispatch.cuh` — `visit_expr(e, v)` kind-visitor with
  compile-time exhaustiveness check across the `Kinds` tuple.

**Pre-landing:**

- `rewrite/_nvcc_smoke.cu` — feature smoke test. Stays in the repo as a
  regression guard.

## Appendix C: Rule inventory

This appendix is a **pattern catalog**, not the full rule set. It names
the canonical classifications every EML rule falls into — each row is
an instance of a `Rule<Match, Action, Meta>` wrapped in `Scoped` /
`Seq` as needed. The actual `theory::eml::EmlTheory::ProgramFor<Op>`
specializations expand this catalog with per-op special-value rules
(infinity arithmetic, undef propagation, singular-input lowering) that
were migrated from the hand-coded `*Case<A, B>` branches across PR #20.
Every rule classifies to a named category; none fall to
`Rearrangement`.

Current rule-count breakdown (see `src/theory/eml/theory.cuh`):

| Op | Body rules | Notable content |
| --- | --- | --- |
| `Mul` | 16 | Inf × {Inf, 0, Rat-signed, Var}, Rat × Rat, Identity, Absorber (Scoped<FiniteDomain>), -1 bridge, Recip inverse cancel |
| `Sub` | 17 | Rat × Rat, Inf cases, `sub_self`, `sub_zero_sub_zero_x`, `sub_x_zero`, Ln split, nested Sub simplifications |
| `Add` | 9 | Rat × Rat, Inf cases, Identity, inverse law (`add_inverse`), Sub(0,X) compose (two orderings), Ln join |
| `Ln` | 7 | `ln_exp`, Undef/NegInf/PosInf/One/Zero/RatNegative special values |
| `Exp` | 5 | `exp_ln`, Undef/NegInf/PosInf/Zero special values |
| `Recip` | 8 | `recip_recip`, Undef/±Inf/Zero/One/-1 special values, Recip(Mul) distribution |

Plus three `UndefPropagation` rules (one each for Mul/Sub/Add,
`Scoped<HasUndef>`) and six `Terminal<Op>` constructors. The
`add_self` pattern (`Add(x, x)`) was removed in #59 — the framework
encoding normalized to `Mul(1, x)` which simplified to `x` rather than
the arithmetically correct `2x`; `Add(x, x)` now falls through to
`Terminal<Add>` and stays as `Add(x, x)`, which is semantically safe.

Pattern catalog:

| Pattern | Classification | Framework representation |
| --- | --- | --- |
| Undef propagation (Mul, Add, Sub) | `Propagation<Op, Undef, CanonUndef>` | `Scoped<HasUndef, Rule<Shape<Op, Var<0>, Var<1>>, Return<Canonical<CanonUndef>>, ...>>` |
| `MulCase<Rat, Rat>` constant | `ConstantEval<Mul, computes::RatMul>` | `Rule<Shape<Mul, Var<0>, Var<1>>, Return<Compute<computes::RatMul, Ref<0>, Ref<1>>>, ...>` |
| `Mul(1, x) → x` (covers both orderings) | `Identity<Mul, LeftSide, CanonRatOne>` | `Rule<Shape<Mul, Exactly<CanonRatOne>, Var<0>>, Return<Ref<0>>, ...>` |
| `Mul(0, x) → 0` (finite, covers both orderings) | `Absorber<Mul, LeftSide, CanonRatZero, CanonRatZero>` | `Scoped<FiniteDomain, Rule<..., Return<Canonical<CanonRatZero>>, ...>>` |
| `Mul(-1, x) → Sub(0, x)` (covers both orderings) | `NegationInteraction<NegEncoding, Mul, Build<Sub, Zero, Ref<0>>>` | `Rule<Shape<Mul, RatLit<Rat, -1>, Var<0>>, Normalize<Build<Sub, Canonical<CanonRatZero>, Ref<0>>>, ...>` |
| `x * Recip(x) → 1` (canonical form; post-intern Var precedes Recip) | `InverseCancel<Mul, Recip, CanonRatOne, RightNested>` | `Rule<Shape<Mul, Var<0>, Shape<Recip, Var<0>>>, Return<Canonical<CanonRatOne>>, ...>` |
| `Recip(Mul(a, b))` | `Distribution<Recip, Mul>` | `Rule<Shape<Recip, Shape<Mul, Var<0>, Var<1>>>, Normalize<Build<Mul, Normalize<Build<Recip, Ref<0>>>, Normalize<Build<Recip, Ref<1>>>>>, ...>` |
| `Ln(Exp(x)) → x` | `InversePair<Ln, Exp>` | `Rule<Shape<Ln, Shape<Exp, Var<0>>>, Return<Ref<0>>, ...>` |
| `Exp(Ln(x)) → x` | `InversePair<Exp, Ln>` | analogous |
| `Add(Ln a, Ln b)` | `Homomorphism<Add, Mul, Ln, Inward>` | `Rule<Shape<Add, Shape<Ln, Var<0>>, Shape<Ln, Var<1>>>, Normalize<Build<Ln, Normalize<Build<Mul, Ref<0>, Ref<1>>>>>, ...>` |
| `Sub(Ln a, Ln b)` | `HomomorphismWithInv<Sub, Mul, Ln, Recip>` | `Rule<..., Normalize<Build<Ln, Normalize<Build<Mul, Ref<0>, Normalize<Build<Recip, Ref<1>>>>>>>, ...>` |
| `Sub(a, Sub(0, b)) → Add(a, b)` | `NegationCompose<NegEncoding, Sub>` | `Rule<Shape<Sub, Var<0>, Shape<Sub, Exactly<CanonRatZero>, Var<1>>>, Normalize<Build<Add, Ref<0>, Ref<1>>>, ...>` |
| `Add(Sub(0, x), y) → Sub(y, x)` (covers both orderings) | `NegationInteraction<NegEncoding, Add, Build<Sub, Ref<1>, Ref<0>>>` | analogous |
| Terminal intern | `TerminalConstructor<Op>` | `Terminal<Op>` |

**Note on mirror collapse.** Under the semantic child ordering (Part II),
commutative operators canonicalize their children at intern time. Rules
marked "(covers both orderings)" fire on both input orders because post-intern
both produce the same canonical shape. The pre-r7 inventory had separate
Left/Right entries for `Mul(1, x)` and `Mul(x, 1)`; those collapse to one.
`Recip(x) * x` canonicalizes to `x * Recip(x)` (Var priority < Recip
priority), so the rule is written in that form.

### Rule classification vocabulary

For doc cross-references:

- **Universal rule.** Applies across all operators of a given arity
  (e.g., undef propagation). Lives in a shared `Seq` concatenated into
  each operator's program.
- **Reusable algebraic rule.** Instance of a named classification
  (`Identity`, `Absorber`, `InverseCancel`, `SelfResult`, `InversePair`,
  `Homomorphism`, `HomomorphismWithInv`, `Distribution`).
- **Constant evaluation rule.** `ConstantEval<Op, F>` with a
  `consteval`-verified `Compute` type.
- **Domain-refined rule.** An algebraic rule that holds only in a subset
  of kind pairs. Wrapped in `Scoped`.
- **Encoding-interaction rule.** `NegationInteraction` or
  `NegationCompose`; fires only when the theory declares an encoding.
- **Terminal rule.** Unconditional fallback: intern the node as-is.
  Always last.

## Appendix D: Revision history

- **2026-04-17 (r1).** Initial document. Captured completed
  `Alg` / `Kont` / `Target` refactor. Proposed algebraic-law framework
  with traits on syntax tags.
- **2026-04-17 (r2).** Adversarial revision. Key corrections:
  (1) distinguished equations from oriented rewrites; (2) introduced
  `Rule<Match, Action, Meta>` with semantic Action DSL to separate
  rule declarations from execution lowering; (3) moved rule
  declarations off syntax tags into theory-level `ProgramFor<Op>` in a
  new `eml_theory_rules.cuh`; (4) recast dispatch framing from
  "partition" to "ordered first-match"; (5) enumerated law-level audits;
  (6) added canonicalization interaction section; (7) added reduction
  measures to every rule example; (8) reworked Level 2 trigger to
  complexity-based; (9) strengthened the categorical framing as the
  architectural destination with a concrete roadmap through
  Level 1.5 / 2 / 3; (10) added classification vocabulary and migration
  table.
- **2026-04-17 (r3).** Atomic-drop revision. The framework lands in a
  single commit rather than phased rollout. Key changes: (1) Levels 1
  and 1.5 collapsed into a single "initial drop" — the hand-coded
  `KontX` structs and their tuple/dispatch go away immediately, replaced
  by `Lower<Action>` synthesizing continuation types from nested
  `Normalize` compositions; (2) implementation plan rewritten from 10
  incremental steps to 5 authoring steps plus one verification gate at
  landing; (3) failure-mode prose replaces "per-step bisection" with
  "within-commit bisection" (temporarily restore one operator's old body
  to localize a regression); (4) migration table retitled "rule
  inventory" since there's no longer a migration timeline; (5)
  adversarial analysis updated to reflect the larger atomic landing
  surface versus the per-step safety of phased delivery.
- **2026-04-17 (r4).** Closed-DSL / three-layer revision. Major changes:
  (1) three-layer architecture split into `rewrite::` library,
  `backend::gpu::` runtime, and `theory::eml::` theory, with separate
  directories and namespaces mirroring the layer boundaries;
  (2) full Match DSL from day one — the Level 1 / Level 2 distinction
  eliminated; arbitrary `Shape` nesting, `SameId` linearity, typed
  `Where`/`Satisfies` predicates all ship in the initial drop;
  (3) no escape hatches — DSL is closed; classifications are
  library-computed from normalized (Match, Action) via pattern dispatch
  rather than author-declared; bounded trust points exist only at typed
  callback sites (`Compute<F>::apply`, `intern_*`, `ArityOf`,
  `NegationEncoding`);
  (4) `Compute<F>` semantic correctness moved from blind trust to
  compile-time verification via `consteval` + author-declared test
  vectors, with library-provided property checkers
  (`CommutativeIn`, `IdentityOn`, `AbsorberOn`) and a vetted
  `rewrite::computes::*` library;
  (5) `NegationEncoding` declared as a principled theory-level
  mechanism replacing ad-hoc basis-bridge handling, with a
  `NegationEncodingConsistent` audit that verifies the declared
  inverse law and double-negation-elimination rule exist;
  (6) complete classification vocabulary (`Identity`, `Absorber`,
  `SelfResult`, `InverseCancel`, `InversePair`, `ConstantEval`,
  `Propagation`, `Homomorphism`, `HomomorphismWithInv`, `Distribution`,
  `NegationInteraction`, `NegationCompose`, `TerminalConstructor`,
  `Rearrangement`) with priority-ordered `ClassifyRule` dispatch; every
  current rule classifies to a named tag with zero `Rearrangement`s;
  (7) shape-tag vocabulary (`PureReturn`, `ReturnCompute`, `TailInto`,
  `CallTree`) driving `Lower<ShapeTag>` specializations; mechanical
  `Kont` synthesis via `TreeKont` + `CollectKontsFromShapes`,
  eliminating the hand-coded `KontX` tags entirely;
  (8) named error types (`BackendDoesNotSupportShape`,
  `ConflictingRules`, `MissingProgramFor`, `TerminalNotLast`,
  `NegationEncodingInverseLawMissing`, `ComputeTestVectorFailed`, etc.)
  carrying failing context in their template arguments for
  grep-friendly diagnostics; `BackendCoversTheory` audit tying theory
  and backend together at compile time;
  (9) arity as first-class via `rewrite::ArityOf<Op>` + parameter
  packs; unary and binary operators share one `InterpretForRuntime`
  scaffold;
  (10) two interpreter scaffolds — `InterpretForRuntime`
  (Decision-emitting, backend-handler-parameterized) and
  `InterpretForStatic` (reserved for docs / egglog / measure-checker
  interpreters, no consumer at landing but API fixed so Level 3
  interpreters are purely additive);
  (11) normalization passes (`NormalizeRule`, `NormalizeProgram`)
  produce canonical forms; `CanonicalProgramFor_t<Theory, Op>` is the
  sole entry point for all audits and interpreters; raw `ProgramFor` is
  never consumed directly.
- **2026-04-17 (r5).** Gap-closure revision. Addresses underspecified
  machinery and cross-layer ambiguities identified in review:
  (1) backend layering split — generic `backend::gpu::` hosts
  `Decision` / `hylo` / `TreeKont` / generic dispatch;
  theory-specific `backend::gpu::eml::` declares `SupportedShapes`,
  `EmlBackend`, `Lower<ShapeTag>` specializations over `theory::eml`
  types, alg handlers, and match evaluators;
  (2) syntax layer promoted to its own `syntax::eml::` namespace and
  directory — kinds and `ArityOf` specializations live there, isolated
  from both theory and backend;
  (3) `InterpretForRuntime::run` sketched end-to-end with specializations
  for `Seq` / `Scoped` / `Guarded` / `Rule` / `Terminal`; `ChildExprs`,
  `Bindings`, `MatchAppliesAt`, `MatchExtractBindings`, `MatchValueCheck`
  contracts defined;
  (4) CPS transform detailed — `Plan`, `Stage`, `Tail`, `Slot`
  placeholder types; the transform algorithm from normalized Action to
  `Plan`; canonicalization equivalence for `TreeKont` deduplication;
  `SavedFrame` layout with `kMaxSavedSlots` sized from
  `rewrite::max_saved_slots_v<Theory, Sig>`;
  (5) alg-dispatch bridge specified — runtime kind extraction via
  `kind_of`, nested compile-time `switch_over_kinds<Universe>` expansion
  selecting the right `InterpretOp_t` instantiation, instantiation-count
  estimate (~600 triples) documented;
  (6) Match DSL's compile-time / runtime evaluation split tabulated;
  handler responsibilities mapped to each construct;
  (7) classification tag types explicit (`LeftSide`, `RightSide`,
  `Inward`, `Outward`, `LeftNested`, `RightNested`);
  (8) classification under scope clarified — scope is not folded into
  the classification tag; audits consult classification and scope
  separately; `ScopeOf<Program, Rule>` walks upward to collect enclosing
  scopes; scoped identities satisfy `CommutativeMonoid` on the scoped
  subdomain with `UnconditionalCommutativeMonoid` available for stricter
  callers;
  (9) scope algebra specified — `DomainC` concept, `AnyDomain` /
  `NeverDomain` / `Conjunction` primitives, `Intersect<D1, D2>` as a
  library trait with library defaults and theory specializations,
  `is_empty_v` for emptiness detection, `Overlaps_v` for overlap
  detection;
  (10) concept definitions fleshed — `MatchC`, `ActionC`, `PredicateC`,
  `SignatureC`, `RuleC`, `ProgramC`, `DomainC` — all with concrete
  `requires` clauses or `detail::` trait indirection;
  (11) `NoConflictingRules` precision — match equivalence is structural
  on normalized matches; scope overlap via `Overlaps_v`; mirror pairs
  are not conflicts because their normalized matches differ;
  (12) EML domain predicates given concrete `covers` definitions
  (`HasUndef`, `FiniteDomain`, `HasOneInfinite`); disjointness
  specializations for `Intersect` declared between mutually-exclusive
  pairs;
  (13) `MeasureConsistency` audit added (deferred; first
  `InterpretForStatic` consumer; each classification declares its
  expected measure class via `ExpectedMeasureClass<Classification>`);
  (14) commutative match canonicalization explicitly deferred with a
  trigger (rule count > 20 per operator, or a second commutative-heavy
  basis); `Mirror<R>` combinator reserved but not shipped;
  (15) NVCC language-feature risk section added covering string NTTPs,
  `consteval` with `std::array`, concept-with-lambda `requires`-bodies,
  `__host__ __device__ constexpr`, template recursion depth; pre-landing
  `rewrite/_nvcc_smoke.cu` added as step 0 of the implementation plan;
  (16) compile-time stratification mitigation corrected — multi-`.cu`
  TU split with `-rdc=true` device linking, not same-TU multiple
  headers (which don't stratify NVCC's per-TU memoization);
  (17) `Target` / `build_target` integration clarified — orthogonal to
  the rewrite framework, stays in the syntax/theory layer unchanged;
  (18) `Guarded`'s status declared — kept in the Program grammar for
  uniformity, ships with no concrete Guard types, deleted in a follow-up
  if no consumer materializes;
  (19) `eml_rewrite_language.cuh` split into `syntax/eml/kinds.cuh` +
  `syntax/eml/arity.cuh`; `eml_rewrite_theory.cuh` retired in favor of
  the `backend::gpu::eml::` layer;
  (20) per-rule firing-count check added to the verification gate (via
  `KERNEL_TRACE_RULES` + `cargo test --features rule-tracing`).
- **2026-04-17 (r6).** Self-consistency pass: resolved inconsistencies
  and fleshed out definitions exposed by the r5 additions.
  (1) "three-layer" language corrected to "four-layer" throughout
  (header, Part III title and opening, cross-layer handshakes); the
  syntax layer is now first-class rather than a sub-sentence;
  (2) backend namespace discipline enforced — `SupportedShapes`,
  `Konts`, `kMaxSavedSlots`, `SavedFrame`, `Decision`, `Frame`, and the
  alg-tag registry (`Algs`, `alg_index_v`, `alg_tag_for`) live in
  `backend::gpu::eml::`; only template machinery (`TreeKont`,
  `KontsFor`, `CollectKontsFromShapes`, `kont_dispatch_impl`, generic
  `Decision` / `SavedFrame` templates) lives in `backend::gpu::`;
  (3) `Signature::kinds` materialized via a `KindsAllowed<Op>`
  specialization per operator with `Signature` computing the
  deduplicated union; `SignatureC` updated to require it;
  (4) `ArityOf` / `KindsAllowed` references point at
  `syntax/eml/arity.cuh` throughout; implementation plan step 4 rewritten
  to write the syntax files;
  (5) `ScopeOf<Program, Rule>` specified with recursive template over
  the Program AST, accumulating `Intersect` through enclosing scopes;
  (6) `max_saved_slots_v<Theory, Sig>` defined as a library-level fold
  over `CollectShapes_t`, returning the max saved-slot count across
  `CallTree` plans;
  (7) `Stage` runtime methods (`prepare_head`, `prepare_saved`,
  `combine`) specified with concrete signatures; library's
  plan-realization pass generates them by specialization during
  `ShapeOf_t` collection; `Result` / `BuildArgs` / `Slot` placeholder
  types formalized;
  (8) `EmlBackend` aggregate sketched explicitly — type-level router
  that bundles every handler `InterpretForRuntime` accesses via `B::`;
  carries `SupportedShapes` and `Konts` aliases for audits;
  (9) `is_empty_v` vs `Intersect` duplication removed — single
  mechanism (theories specialize `Intersect` to yield `NeverDomain`);
  `is_empty_v` derived from `Intersect`, not independently specializable;
  (10) runtime-primitives preamble added to Part V documenting
  `Decision`, `SavedFrameN`, `Algs`, `alg_index_v`, `alg_tag_for`,
  `intern_for` before the Lower sketches reference them;
  (11) glossary expanded for r5/r6 additions (`Bindings`,
  `ChildExprs`, `ClassifyRule`, `EmlBackend`, `InterpretForRuntime`,
  `InterpretForStatic`, `Intersect`, `MatchAppliesAt`,
  `MatchExtractBindings`, `MatchValueCheck`, `NeverDomain`, `Plan`,
  `SavedFrame`, `Scope`, `ShapeOf`, `Slot`, `Stage`, `TreeKont`);
  `Id<K>` removed — the design uses raw `Expr` throughout;
  (12) `syntax::eml` / `theory::eml` namespace convention spelled out:
  kinds live in `syntax::eml::`; `theory::eml::` re-exports them via
  namespace-level `using` declarations; unqualified names in
  `theory::eml::` and `backend::gpu::eml::` scopes refer to the syntax
  declarations;
  (13) Part IX renames "Status of peripheral Program constructors" to
  `### Risk:` entries for `Guarded` and `Target` integration, matching
  the surrounding style.
- **2026-04-17 (r7).** Adversarial-review pass: closed the remaining
  trust holes, switched to post-intern canonicalization, and replaced
  the hand-waved Stage realization with concrete resolver machinery.
  (1) **DSL closed at the primitive level** — `Compute<Prim, Args...>`
  requires `Prim` to be a member of `rewrite::computes::*` (the
  library's exhaustively-verified arithmetic primitive vocabulary) or
  a `Compose<Outer, Inner...>` over them; no author-supplied `apply`
  bodies. `Where<Pred>` / `Satisfies<N, Pred>` require `Pred` to be a
  structural expression over `rewrite::predicates::*` primitives plus
  combinators (`And`, `Or`, `Not`, `All`, `Any`); no author-supplied
  `check` bodies. `ComputeC` and `PredicateC` updated accordingly.
  (2) **Test-vector verification removed** — compute correctness is
  library-owned via exhaustive CI testing over bounded domains plus
  symbolic property verification. Theories never declare test vectors.
  The per-compute `TestCase` / `verify_compute_tests` machinery moves
  to the library's internal CI pipeline.
  (3) **Trust base reframed** — `intern_for<Op>` is no longer listed
  as a "trust point" under the DSL; it's the runtime trust base below
  the DSL, with named invariants I1 (idempotence), I2 (commutative
  canonicalization), I3 (consistency), CI-property-tested against
  `flat_pool_machine.cuh`.
  (4) **Post-intern semantic canonicalization** (Option B) adopted:
  commutative operators sort children at intern time by a kind-level
  semantic priority (canonical seeds < literals < vars < compound),
  not pool index. Rules are written in canonical form only; the
  Left/Right mirror pairs of the pre-intern design collapse. The
  `Mirror<R>` combinator once reserved for this purpose is removed.
  The `intern_for<Op>` contract (Part V runtime primitives) adds an
  explicit note about canonicalization; Part II gains a "canonical
  child ordering" subsection defining the priority table.
  (5) **Rule inventory (Appendix C) collapsed**: the `Mul(1, x) → x`
  and `Mul(x, 1) → x` mirror pair becomes one rule; analogously for
  `Mul(0, x)` and `Mul(-1, x)`. `Recip(x) * x → 1` is rewritten in
  canonical form as `Mul(x, Recip(x)) → 1` (Var priority < Recip
  priority), reclassified from `InverseCancel<..., LeftNested>` to
  `InverseCancel<..., RightNested>`.
  (6) **Strategy I adopted for Stage methods** — `prepare_head`,
  `prepare_saved`, `combine` are generic implementations on the
  primary `Stage<...>` template, backed by a resolver library
  (`resolve_head`, `resolve_barg`, `fill_saved`) that walks the
  `HeadExpr` / `Saved` / `BArgs` grammars via `if constexpr`
  dispatch. No per-Stage specialization pass; NVCC inlines per
  instantiation.
  (7) **Placeholder grammar formalized** — `Slot<N>` valid in
  `HeadExpr` / `Saved` (resolved from `Bindings`); `SavedRef<I>` valid
  in `BArgs` (resolved from `SavedFrame`); `Result` valid in `BArgs`
  and as a full `HeadExpr` for non-first stages (the forwarded value
  from the previous stage's combine). Disjoint placeholder sets make
  the resolvers type-safe.
  (8) **`TreeKont::handle` threads forwarded result** — when the
  continuation fires and calls the next stage's alg, the combined Expr
  is passed as the forwarded argument to the next stage's
  `prepare_head`. The first-stage `Lower::emit` passes a zero Expr
  (unused, because first-stage `HeadExpr` can't reference `Result` by
  construction).
  (9) **Trust-grading table** replaces the "bounded trust points"
  framing: every item is either library-owned (primitives, Lower) or
  has named CI-verified invariants (`intern_for`). No author-supplied
  body affects rewrite correctness.
  (10) **Glossary updates**: `Compute` entry rewritten; `Plan`,
  `SavedRef`, `Slot`, `resolve_head`/`resolve_barg`/`fill_saved`,
  `Predicate (predicates::*)` entries added; `NoConflictingRules` note
  about mirror pairs removed.
  (11) **Appendix B** adds `rewrite/computes.cuh`, `rewrite/predicates.cuh`,
  `rewrite/plan.cuh`; drops `theory/eml/computes.cuh` (no
  theory-specific Compute types under the closed DSL).
