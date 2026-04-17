# GPU Rewrite Kernel: Abstraction Design

This is a living design document for the GPU search kernel's abstraction
layers. It captures (a) the refactor that's already landed, (b) the commitment
to a specific canonical form and reduction measure for the EML basis,
(c) the rewrite framework we're building, (d) its intended categorical
destination, and (e) the adversarial analysis behind which parts we build now
versus defer.

## Constraints

- **Single basis per binary.** We compile one kernel per basis; coexistence
  of multiple bases in one translation unit is not a goal.
- **Compile-time erasure.** All abstraction machinery must resolve at template
  instantiation time. The generated PTX must match — within inliner noise —
  what a hand-written specialized kernel would produce.
- **Exact symbolic reasoning.** No floating-point arithmetic, no
  approximations. The kernel does structural term rewriting; every hit is
  exact.
- **Correct-by-construction.** Missing cases / missing implementations /
  silent fall-throughs are compile errors, not runtime bugs.
  `__builtin_unreachable` paths that depend on author vigilance are avoided.
- **Layered.** Syntax, theory, basis, and execution stay in separate files
  and separate type languages. A theory's rewrites are not properties of
  syntax tags.

## Status snapshot

| Piece | State |
| --- | --- |
| Type-list `Alg` + generated dispatch | Landed. |
| Type-list `Kont` + Decision-returning handlers | Landed. |
| Type-list `Target` + generated `build_target` | Landed. |
| `AlgC` / `KontC` / `EmlTargetC` concept audits | Landed. |
| Canonical-form commitment (Part II) | Adopted; enforced by the rewrite framework. |
| Rewrite framework with Rule/Match/Action DSL (Level 1) | Under construction — atomic drop, not phased. |
| Generalized `Kont` synthesized from Action AST (Level 1.5) | Part of the same atomic drop. |
| Free-algebra AST + multiple interpreters (Level 3) | Deferred; architectural destination (Part IV). |
| Pattern DSL for multi-level rewrites (Level 2) | Deferred behind trigger. |

Baseline performance (mul K=17, sm_89) is 77 ms / 37 regs / 82% occupancy.
Every abstraction step must preserve this envelope, verified with `ncu` and
`cargo bench -p tree-search` before/after.

---

## Part I: The refactor that landed

### Motivation

Pre-refactor, three places in the kernel relied on `__builtin_unreachable`
default arms after plain `enum`-valued switches:

1. `Alg` (`RECIP / MUL / SUB / ADD`) dispatched in `hylo` via
   `switch (alg)`.
2. `Kont` (`K_LN / K_MUL / K_RECIP_MUL / K_MUL_LN / K_NEG`) in the hylo
   unwind loop.
3. `Target` (`EXP / LN / NEG / ...`) in `build_target`.

All three would silently `__builtin_unreachable` on a missing arm.

### What changed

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

### Kont handlers unified with Decision

Every Kont handler returns a `Decision` with unified semantics:

- `DONE` in unwind context — "continue unwinding with this result."
- `TAIL` — "exit unwinding, restart alg with new args."
- `CALL` — "push a continuation, exit unwinding, restart alg."

The hylo body collapsed to one switch inside a single `for(;;)`:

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

### Verification

- PTX compile: clean.
- `cargo build --release -p tree-search --features gpu`: clean.
- `cargo test`: 3/3 (bytecode tests).
- `search 17 mul --gpu`: 8 hits at K=17, identical to baseline.
- `bench mul --max-k 17 --runs 3`: 77.95 ms, 37 regs, 82% occupancy, 74%
  L1, 100% L2 — within noise of the 77 ms / 38 reg / 82% baseline.

### What this does *not* address

The control-flow layer is clean. The *simplification rules themselves* —
the case specializations inside `MulCase`, `SubCase`, etc. — are still
hand-written per kind-pair. Common algebraic properties (identity,
absorber, inverse cancellation) are repeated across operators. Context-
dependent rules live in different specializations picked by `requires`
clauses but the underlying semantic equation is never named. That's the
next layer.

---

## Part II: Canonical form and rewrite orientation

Before specifying the rewrite framework, we fix the canonical form of the
EML basis and the reduction measure rewrites are expected to decrease.
These commitments are what the framework encodes; it cannot derive them.

### The EML canonical form

Logarithms canonicalize *inward*. The existing rules establish this:

| Existing rewrite | Location | Direction |
| --- | --- | --- |
| `Add(Ln a, Ln b) → Ln(Mul(a, b))` | `eml_rewrite_theory.cuh:446-448` (`AddCase<Ln, Ln>`) | inward |
| `Sub(Ln a, Ln b) → Ln(Mul(a, Recip(b)))` | `eml_rewrite_theory.cuh:394-396` (`SubCase<Ln, Ln>`) | inward |
| `Ln(Exp x) → x` | `eml_rewrite_theory.cuh` (`LnCase<Exp>`) | peel |
| `Exp(Ln x) → x` | `eml_rewrite_theory.cuh` (`ExpCase<Ln>`) | peel |

The opposite orientation (`Ln(Mul a b) → Add(Ln a, Ln b)`) does not fire.
These are mathematically equivalent equations; the rewrite system commits
to one direction.

This matters for the framework design: a law type like
`Homomorphism<Mul, Add, Ln>` is ambiguous. The *equation*
`Ln(Mul a b) = Add(Ln a, Ln b)` is symmetric. The *rewrite* has a
direction. The framework must distinguish the two.

### Basis bridges

Some rewrites exist because the EML basis lacks a primitive. These are
*executable encodings*, not canonical form:

- `Mul(-1, x) → Sub(0, x)`: there's no `Neg` operator; negation is
  encoded as subtraction from zero.
- `Recip(Mul(a, b)) → Mul(Recip(a), Recip(b))`: distributes reciprocal
  over multiplication to expose further simplification. Currently
  executed via a `call<AlgRecip, KontRecipMul>` trampoline dance.

Bridges are rewrites *into* canonical form (or into a form that further
rewrites will canonicalize). They are non-cyclic by construction — the
rewritten shape does not match the original's pattern.

### Reduction measure

The framework commits to **node count** as the primary reduction measure
for termination.

- **Strict contractions.** Identity, Absorber, SelfResult, InverseCancel,
  Involutive. Each strictly decreases node count.
- **Structural rearrangements.** Homomorphism-oriented rewrites
  (`Add(Ln a, Ln b) → Ln(Mul(a, b))`) preserve node count but decrease
  a secondary measure (number of top-level non-`Ln` operators).
- **Basis bridges.** `Mul(-1, x) → Sub(0, x)` is a *weak* rewrite —
  it preserves node count (2 nodes in, 2 nodes out). Non-cyclic by
  construction.

Every `Rule` declaration must carry a `ReducesMeasure` tag identifying
which class it belongs to. A future `MeasureInterp` (Part IV, Level 3)
can check the declaration is consistent with the rule's semantics.

### Confluence

The current rule set is confluent by author construction. The framework
does not check confluence statically. When Level 3's egglog interpreter
lands, we get differential testing against egglog's e-graph for free;
for Level 1, we rely on the CPU-side fuzzer + overflow counter in the
kernel.

---

## Part III: The rewrite framework

### The thesis

A rewrite is a structured program. It consists of: a *match* that
recognizes an expression shape; an *action* that describes the semantic
replacement; and *metadata* (name, orientation, measure). Execution —
translating the action to `Alg`/`Kont`/`Decision` choreography — is the
rewriter's job, not the rule author's.

### Separation of concerns

Four layers, strictly separated:

1. **Syntax.** Kinds and their metadata. Lives in
   `eml_rewrite_language.cuh`. Unchanged. `Mul`, `Ln`, `Rat`, etc. are
   pure syntax tags.
2. **Theory.** A named collection of rewrites + canonical form +
   reduction measure commitments. Lives in a new
   `eml_theory_rules.cuh`. A theory is a type like `struct EmlTheory`
   that maps operators to rewrite programs.
3. **Semantic action.** What a rule *means*. Expressed in the Action
   DSL (`Build`, `Return`, `Normalize`, `Ref`, `Canonical`).
4. **Execution lowering.** How a semantic action is realized on the
   trampoline. Owned by the rewriter. Uses `Alg`, `Kont`, `Decision`.

A rule author touches layers 2 and 3. Layers 1 and 4 stay stable.

### Rule as the primitive

```cpp
template <class Match, class Action, class Meta = DefaultMeta>
struct Rule {};
```

- `Match` — a type describing the structural condition the rule
  recognizes.
- `Action` — a type describing the semantic expression the rule
  produces.
- `Meta` — name, priority, reduction measure, orientation, trace tag.

Example declaration (semantic — no execution details visible):

```cpp
// Mul(-1, x) → Sub(0, x)
using MulNegOneBridge = Rule<
    match::Shape<Mul, match::RatLit<Rat, -1>, match::Var<0>>,
    action::Normalize<action::Build<Sub, action::Canonical<CanonRatZero>,
                                         action::Ref<0>>>,
    meta::Tag<"mul_neg_one_bridge", measure::BridgeNonCyclic>
>;
```

No `AlgSub`, no `KontMulLn`, no `Decision`. The rule states: "when you
see `Mul(-1, x)`, produce `Normalize(Sub(0, x))`." The rewriter decides
how.

### The Match DSL

Level 1 matches are flat — outer kind plus immediate-operand kinds plus
optional runtime guards on specific operand values:

```cpp
namespace match {
    template <int N>                    struct Var       {};  // binds the Nth pattern variable
    template <class K>                  struct AnyKind   {};  // matches any Id<K'> where K' == K
    template <class Seed>               struct Exactly   {};  // matches a specific canonical seed
    template <class K, auto V>          struct RatLit    {};  // matches Rat with specific value
    template <class Op, class... Ps>    struct Shape     {};  // matches Op(ps...)
}
```

Level 1 restricts `Shape`'s children to `Var`, `AnyKind`, `Exactly`,
`RatLit` — no nested `Shape`. Level 2 lifts the restriction, introducing
real pattern variables with linearity checks across nested positions.

### The Action DSL

The semantic language for expression construction. The key semantic
choice is between `Return` and `Normalize`:

```cpp
namespace action {
    template <int N>                     struct Ref       {};  // the Nth bound Match variable
    template <class Seed>                struct Canonical {};  // a declared canonical constant
    template <class Op, class... Args>   struct Build     {};  // construct Op(args...) without renormalizing
    template <class ActionExpr>          struct Return    {};  // return the given expression, done
    template <class ActionExpr>          struct Normalize {};  // return the given expression, re-enter the simplifier on it
}
```

- `Return<E>` → "the result is `E` and nothing further simplifies it."
  Lowers to `done(resolve<E>(...))`.
- `Normalize<E>` → "the result is `E` and the rewriter should apply the
  relevant operator's rules to it." Lowers to `tail<alg_for<E>>(...)`
  when `E` is a single `Build`, or to a `call<..., Kont...>`
  choreography when `E` has nested `Normalize`s.

The trampoline-level choice (`done` vs `tail` vs `call`) falls out of
the Action's shape. Rule declarations do not mention `Alg` tags.

#### Worked examples

**Identity** (for commutative `Mul`):

```cpp
// Mul(1, x) → x
using MulLeftIdentity = Rule<
    match::Shape<Mul, match::Exactly<CanonRatOne>, match::Var<0>>,
    action::Return<action::Ref<0>>,
    meta::Tag<"mul_left_identity", measure::NodeDecrease<1>>
>;
```

The `Return<Ref<0>>` lowers to `done(resolved_ref_0)` — one instruction.

**Absorber** (domain-scoped):

```cpp
// 0 * x → 0, when operands are finite
using MulAbsorber = Rule<
    match::Shape<Mul, match::AnyKind<Rat>, match::Var<0>>,  // left operand is Rat, runtime check value is 0
    action::Return<action::Canonical<CanonRatZero>>,
    meta::Tag<"mul_absorber", measure::NodeDecrease<2>>
>;
// Wrapped in Scoped<FiniteDomain, ...> at the Program level.
```

**Inverse cancellation**:

```cpp
// Recip(x) * x → 1
using MulInverseCancel = Rule<
    match::Shape<Mul, match::Shape<Recip, match::Var<0>>,  // NOTE: this nests, Level 2-level
                      match::Var<0>>,                       // same pattern variable — linearity
    action::Return<action::Canonical<CanonRatOne>>,
    meta::Tag<"mul_inverse_cancel", measure::NodeDecrease<2>>
>;
```

**Bridge** (basis-specific, non-cyclic):

```cpp
// (-1) * x → Sub(0, x)
using MulNegOneBridge = Rule<
    match::Shape<Mul, match::RatLit<Rat, -1>, match::Var<0>>,
    action::Normalize<action::Build<Sub, action::Canonical<CanonRatZero>,
                                         action::Ref<0>>>,
    meta::Tag<"mul_neg_one_bridge", measure::BridgeNonCyclic>
>;
```

The `Normalize<Build<Sub, ...>>` lowers to `tail<AlgSub>(ZERO, x)`
because `Sub` has an `Alg` tag in the current basis. The rewriter's
`Lower<Normalize<Build<Op, flat-args>>>` specialization knows how to
synthesize the `tail<Alg*>` call; the rule doesn't.

**Homomorphism, oriented**:

```cpp
// Add(Ln a, Ln b) → Ln(Mul(a, b))   (inward-canonicalization direction)
using AddOfLnsHomomorphism = Rule<
    match::Shape<Add, match::Shape<Ln, match::Var<0>>,
                      match::Shape<Ln, match::Var<1>>>,
    action::Normalize<action::Build<Ln,
        action::Normalize<action::Build<Mul, action::Ref<0>, action::Ref<1>>>>>,
    meta::Tag<"add_of_lns_inward", measure::SecondaryMeasureDecrease>
>;
```

The nested `Normalize<Build<Mul, ...>>` inside `Normalize<Build<Ln, ...>>`
lowers to a `call<AlgMul, KontLn>` at the trampoline level — "run Mul
normalization, then wrap the result in Ln." The existing `K_LN` kont
is exactly this shape. The rewriter's `Lower` specialization recognizes
`Normalize<Build<Ln, Normalize<Build<Mul, ...>>>>` and emits the `call`.

### Lowering (rewriter-internal)

```cpp
template <class Action> struct Lower;

template <class E>
struct Lower<action::Return<E>> {
    __device__ static Decision emit(/* bindings, state */) {
        return done(resolve<E>(/* bindings, state */));
    }
};

template <class Op, class... Args>
struct Lower<action::Normalize<action::Build<Op, Args...>>>
    requires (flat_args_v<Args...>)
{
    __device__ static Decision emit(/* bindings, state */) {
        return tail<alg_tag_for<Op>>(resolve<Args>(/* ... */)...);
    }
};

template <class OuterOp, class InnerOp, class... Args>
struct Lower<action::Normalize<
    action::Build<OuterOp,
        action::Normalize<action::Build<InnerOp, Args...>>>>>
    requires (can_use_kont<OuterOp> && flat_args_v<Args...>)
{
    __device__ static Decision emit(/* bindings, state */) {
        return call<alg_tag_for<InnerOp>, kont_tag_for<OuterOp>>(
            resolve<Args>(/* ... */)...);
    }
};

// ... more specializations for the Kont shapes that exist today.
```

At Level 1, the `Lower` specializations cover exactly the Action shapes
that map to existing Kont tags. A rule whose Action has a shape not in
`Lower`'s specializations is a compile error. At Level 1.5 (below),
`Lower` generalizes to synthesize new Kont tags from arbitrary Action
shapes.

### Combinators

```cpp
namespace rewrite {
    template <class... Rs>             struct Seq      {};  // ordered first-match alternatives
    template <class Domain, class R>   struct Scoped   {};  // applicability filter: R only considered when Domain::covers
    template <class Guard, class R>    struct Guarded  {};  // runtime predicate gate
    template <class Op>                struct Terminal {};  // unconditional fallback: intern the node as-is
}
```

The grammar:

```
Program ::= Seq(Program*)
          | Scoped(Domain, Program)
          | Guarded(Guard, Program)
          | Rule(Match, Action, Meta)
          | Terminal(Op)
```

An operator's rewrite behavior is a `Program`. Universal rules
(undef propagation, etc.) live in a shared sub-program concatenated into
each operator's program via `Seq`.

### Dispatch is ordered first-match, not partition

`Scoped`'s domain filters can overlap: `AnyDomain` overlaps with
everything; `FiniteDomain` and `HasOneInfinite` happen to be disjoint
for the current kind set but that's a property of *these* domains, not
of the framework. The dispatch is:

> Try each sub-program in order. The first one that fires (runtime
> predicate true + compile-time applicable) produces the result.
> If nothing fires, the `Terminal` fires unconditionally.

Concrete implications:
- **Order matters for performance** — put cheaper, more-common
  matches earlier.
- **Order matters for correctness** when two rules could fire on the
  same input and produce different results. For the EML rule set, no
  two non-disjoint rules produce different semantics; the framework
  doesn't enforce this but the audit can detect obvious conflicts
  (two rules with identical `Match` + different `Action`).

### Theory attaches programs to operators

```cpp
struct EmlTheory {
    template <class Op> struct ProgramFor;  // primary template, to be specialized per operator
};

using UniversalBinaryRules = rewrite::Seq<
    rewrite::Scoped<domain::HasUndef, UndefPropagationRule>
    // other cross-cutting rules
>;

template <>
struct EmlTheory::ProgramFor<Mul> {
    using type = rewrite::Seq<
        UniversalBinaryRules,
        MulLeftIdentity,
        MulRightIdentity,
        rewrite::Scoped<domain::FiniteDomain, MulAbsorber>,
        rewrite::Scoped<domain::HasOneInfinite, MulZeroTimesInfinity>,
        rewrite::Scoped<domain::HasOneInfinite, MulSignPropagation>,
        rewrite::Scoped<domain::FiniteDomain, MulInverseCancel>,
        rewrite::Scoped<domain::FiniteDomain, MulNegOneBridge>,
        rewrite::Terminal<Mul>
    >;
};

// ... ProgramFor<Sub>, ProgramFor<Add>, ProgramFor<Ln>, etc.
```

Crucially, `using laws = ...` does *not* appear on `Mul`. `Mul` stays a
pure syntax tag. The mapping from operator to rewrite program is a
property of the theory, not the syntax.

A different basis with different canonical form (logs outward, or `Neg`
as a primitive) would define its own `TrigTheory::ProgramFor<Mul>` or
`OtherTheory::ProgramFor<Neg>` without touching `Mul`'s declaration in
the language file.

### The rewriter: a type-level catamorphism

```cpp
template <class Theory, class Prog, class Op, class A, class B>
struct Interpret;

// Seq: try each in order, fall through to next if none fires
template <class T, class Op, class A, class B, class R, class... Rest>
struct Interpret<T, rewrite::Seq<R, Rest...>, Op, A, B> {
    __device__ static Decision run(State* s, Id<A> a, Id<B> b, Expr ae, Expr be) {
        if constexpr (Interpret<T, R, Op, A, B>::applies) {
            Decision out;
            if (Interpret<T, R, Op, A, B>::try_fire(s, a, b, ae, be, out))
                return out;
        }
        if constexpr (sizeof...(Rest) > 0)
            return Interpret<T, rewrite::Seq<Rest...>, Op, A, B>::run(s, a, b, ae, be);
        else
            return done(intern_binary<Op>(s, ae, be));
    }
};

// Scoped: check domain, then delegate
template <class T, class D, class Inner, class Op, class A, class B>
struct Interpret<T, rewrite::Scoped<D, Inner>, Op, A, B> {
    static constexpr bool applies =
        D::template covers<A, B> && Interpret<T, Inner, Op, A, B>::applies;

    __device__ static bool try_fire(State* s, Id<A> a, Id<B> b, Expr ae, Expr be, Decision& out) {
        return Interpret<T, Inner, Op, A, B>::try_fire(s, a, b, ae, be, out);
    }
};

// Rule: compile-time match filter + runtime match value checks + lower the action
template <class T, class M, class A_, class Meta, class Op, class A, class B>
struct Interpret<T, Rule<M, A_, Meta>, Op, A, B> {
    static constexpr bool applies = MatchAppliesAt<M, Op, A, B>::value;

    __device__ static bool try_fire(State* s, Id<A> a, Id<B> b, Expr ae, Expr be, Decision& out) {
        auto bindings = MatchExtractBindings<M>::capture(s, a, b, ae, be);
        if (!MatchValueCheck<M>::holds(s, bindings)) return false;
        out = Lower<A_>::emit(s, bindings);
        return true;
    }
};

// Terminal: always fires
template <class T, class Op, class A, class B>
struct Interpret<T, rewrite::Terminal<Op>, Op, A, B> {
    static constexpr bool applies = true;
    __device__ static bool try_fire(State* s, Id<A> a, Id<B> b, Expr ae, Expr be, Decision& out) {
        out = done(intern_binary<Op>(s, ae, be));
        return true;
    }
};
```

Each `Interpret` specialization is one case of a structural recursion
over the Program AST — a catamorphism. The fold is a template-level
operation; the result is inlined code.

### Audits (law-level, explicit)

```cpp
template <class R> concept RuleC     = /* has Match, Action, Meta; Action lowers at Op's arity */;
template <class D> concept DomainC   = requires { { D::template covers<Var0, Var1> } -> std::same_as<bool>; };
template <class G> concept GuardC    = /* exposes check(State*, bindings) -> bool */;
template <class A> concept ActionC   = /* lowering for A is specialized */;
template <class P> concept ProgramC  = /* exactly one Terminal<Op>, and it is last in the innermost Seq */;

template <class T, class Op>
concept TheoryHasProgramFor = requires { typename T::template ProgramFor<Op>::type; };

// Structural: every operator in Kinds has a ProgramFor, and it is a ProgramC.
static_assert([]<class... Ks>(std::tuple<Ks...>) {
    return ((TheoryHasProgramFor<EmlTheory, Ks>
             && ProgramC<typename EmlTheory::template ProgramFor<Ks>::type>) && ...);
}(BinaryKinds{}));
```

Operator-algebraic audits:

```cpp
// A commutative monoid must declare both sides of identity (or a Mirror around it).
template <class T, class Op>
concept CommutativeMonoid =
    is_commutative_v<Op> && is_binary_v<Op>
    && ProgramContains<typename T::template ProgramFor<Op>::type, LeftIdentityRule>
    && ProgramContains<typename T::template ProgramFor<Op>::type, RightIdentityRule>;

template <class T, class Op>
concept AbelianGroup =
    CommutativeMonoid<T, Op>
    && ProgramContains<typename T::template ProgramFor<Op>::type, InverseCancelRule>;
```

These catch missing rules in an operator's program, not just missing
operator-level properties.

### Canonicalization interaction

`intern_binary<K>` for commutative K sorts children by pool index
(`flat_pool_machine.cuh:72-78`). Laws fire *before* intern, so:

- For commutative operators (`Mul`, `Add`), both `Mul(1, x)` and
  `Mul(x, 1)` can appear pre-intern. Both need matching rules —
  `MulLeftIdentity` and `MulRightIdentity` — even though post-intern
  they're indistinguishable.
- For non-commutative operators (`Sub`), left/right asymmetry is real,
  not an artifact of canonicalization.
- `Mirror<R>` (hypothetical combinator: try R, then R with operands
  swapped) is a convenience for commutative operators. Using it on
  non-commutative operators is a bug. A concept audit enforces the
  constraint.

Commitment: **laws execute in the pre-intern world.** Authors assume
operand order is whatever the expression was constructed with; the
`Terminal<Op>` step does the canonicalization at the end.

An alternative design — match patterns canonicalized at compile time,
so a single `Mul(1, Var<0>)` match covers both orderings — is
*deferred*. It would simplify rule declarations but adds match-time
machinery we don't need yet.

---

## Part IV: The categorical structure (this is the destination)

The rewrite framework is not accidentally tree-shaped. It's a free
algebra over the operations of the rewrite language. This part sketches
the categorical destination and the roadmap to it. We commit to moving
in this direction.

### The free algebra

In Haskell-adjacent notation:

```
data Program
  = Seq      [Program]
  | Scoped   Domain Program
  | Guarded  Guard Program
  | Rule     Match Action Meta
  | Terminal Op
```

The `Program` type is the free algebra over the functor
`F X = [X] | (Domain, X) | (Guard, X) | (Match, Action, Meta) | Op`.
In C++ we build this with template classes and type-level recursion,
but the algebraic content is the same.

### Interpreters as catamorphisms

A catamorphism over `Program` consumes each constructor by applying a
per-constructor handler, recursively folding the tree to a single
result. Our `Interpret<Theory, Prog, Op, A, B>` template *is* a
catamorphism whose result is a `Decision`-valued `run` function.

At Level 1, there's exactly one interpreter: the simplifier.
At Level 3, additional interpreters consume the same AST:

- **Simplifier** (`Interpret`) — generates kernel code. The
  `Decision`-valued fold.
- **Docs emitter** — folds the AST to a Markdown or LaTeX string. Each
  `Rule` emits its `Meta::name` + a rendering of `M → A`.
- **Egglog generator** — folds to a `.egg` file. Each `Rule` emits a
  `(rewrite lhs rhs :ruleset basis)` form.
- **Measure checker** — folds the AST checking every `Rule`'s
  declared `ReducesMeasure` is consistent with its `Match → Action`
  node count. Termination proof via rewrite-ordering.
- **Cost estimator** — folds to a function `PreShape → PostCost` for
  the CPU-side planner.

Each interpreter is one file; each consumes the same `ProgramFor<Op>`
types. Adding an interpreter is additive — it doesn't touch existing
interpreters or the theory.

### Parser-combinator vocabulary, made precise

The analogy is structural, not decorative. Laying it out in full:

| Parser combinators | Rewrite framework | Meaning |
| --- | --- | --- |
| `Parser<T>` ~ `Input → Maybe<(T, Rest)>` | `Rule<M, A, _>` at `(Op, A, B)` ~ `(State, ids) → Maybe<Decision>` | Consumes structural match, produces action |
| `p1 <\|> p2` | `Seq<R1, R2>` | Ordered alternative |
| `empty` / `fail` | `Seq<>` | Never fires |
| `pure x` | `Terminal<Op>` | Always fires, constant result |
| `between l p r` | `Scoped<D, R>` | Context-wrapped applicability |
| `guarded pred p` | `Guarded<G, R>` | Runtime predicate gate |
| `fmap f p` | `Transform<F, R>` (future) | Post-process the result |
| `p1 *> p2` | Nested `Normalize` chains | Sequential semantic actions |
| `p1 <*> p2` | `Action` combining multiple `Normalize`s | Parallel actions combined |
| `try p` / backtrack | (not planned) | Speculative — we don't backtrack |

The applicative-functor structure (`pure`, `<*>`) is present. The monad
structure is not — we don't bind the result of one rule into the match
of the next. This is a design choice: sequential / monadic chaining
would change the semantics to "multi-pass rewriting," which the kernel
doesn't do. Innermost-first single-pass is the chosen strategy.

### Monoid structure of `Seq`

`Seq` forms a monoid under concatenation:

- **Identity:** `Seq<>`. The empty program — never fires, always falls
  through to the enclosing context's continuation.
- **Associativity:** `Seq<Seq<A, B>, C>` ≡ `Seq<A, Seq<B, C>>` ≡
  `Seq<A, B, C>`. The interpreter sees all three as equivalent; a
  normalizer template can flatten nested `Seq`s at compile time.
- **Concatenation:** `Seq<As...> ⊕ Seq<Bs...> = Seq<As..., Bs...>`.

This lets us factor universal rules out cleanly:

```cpp
template <class... Ts> struct concat_seq;
template <class... As, class... Bs>
struct concat_seq<rewrite::Seq<As...>, rewrite::Seq<Bs...>> {
    using type = rewrite::Seq<As..., Bs...>;
};

using UniversalBinaryRules = rewrite::Seq<
    rewrite::Scoped<domain::HasUndef, UndefPropagationRule>
>;

template <class Op> struct EmlTheory::OwnRules;
template <> struct EmlTheory::OwnRules<Mul> { using type = rewrite::Seq<
    MulLeftIdentity, MulRightIdentity, /* ... */
>; };

template <> struct EmlTheory::ProgramFor<Mul> {
    using type = typename concat_seq<
        typename concat_seq<UniversalBinaryRules,
                            typename OwnRules<Mul>::type>::type,
        rewrite::Seq<rewrite::Terminal<Mul>>
    >::type;
};
```

### Functorial `Scoped`

`Scoped<D, _>` is a functor in its `Program` argument: lifting a program
from one context to a narrower one preserves structure.

- `Scoped<AnyDomain, P>` ≡ `P`. Scoping to the total domain is the
  identity functor.
- `Scoped<D1, Scoped<D2, P>>` ≡ `Scoped<Intersect<D1, D2>, P>`. Scope
  intersection. A normalizer template can collapse nested `Scoped`s.
- `Scoped<D, Seq<R1, R2>>` ≡ `Seq<Scoped<D, R1>, Scoped<D, R2>>`.
  Distributivity over `Seq`. (The interpretation is the same either way;
  this is a refactoring equivalence.)

These laws are what let the AST-level refactorings — "factor this
domain out," "collapse nested scopes" — be obviously semantics-
preserving.

### Roadmap

Levels are feature bundles, not a phased delivery plan. The initial
drop lands both Levels 1 and 1.5 together — there is no reason to ship
partial Kont support and then generalize immediately.

- **Levels 1 + 1.5 (initial drop).** Single simplifier interpreter;
  AST types (`Seq`, `Scoped`, `Guarded`, `Rule`, `Terminal`); Match
  DSL (flat `Shape`); Action DSL (`Return`, `Normalize`, `Build`,
  `Ref`, `Canonical`); `EmlTheory::ProgramFor<Op>` mapping; generalized
  `Lower<Action>` that synthesizes continuation types from arbitrary
  Action compositions (the existing `K_LN`, `K_MUL`, `K_RECIP_MUL`,
  `K_MUL_LN`, `K_NEG` tags are retired, replaced by synthesized
  `Kont<Action>` derived from nested `Normalize` shapes); bespoke
  `Rule` types with custom `Lower` specializations for the 4–5
  deep-shape rewrites whose Match is not expressible in the flat
  DSL.
- **Level 2 (deferred).** Nested `Shape` patterns with linearity. The
  pattern matcher walks the Match AST at compile time (kind checks)
  and at runtime (identity checks for repeated `Var<N>` bindings).
  Subsumes the bespoke deep-shape rules.
- **Level 3 (deferred).** Second interpreter — docs emitter or egglog
  generator, whichever is first motivated. The AST does not change;
  the interpreter is an additive file. Third and fourth interpreters
  follow additively.
- **Level 4 (speculative).** `Transform<F, R>` combinator (functorial
  `fmap`). Only built when a concrete use case appears.

Each deferred level preserves backwards compatibility. Level 2 patterns
degrade to Level 1 flat patterns when the Match is flat. Level 3
interpreters consume the same AST the Level 1 simplifier consumes.

### Why this direction is worth committing to

Three reasons, in increasing order of weight:

1. **Refactorability.** The monoid / functor laws on the AST make
   refactorings obviously correct. "Move this rule from this operator
   to a universal rules list" is an invariant-preserving transformation
   because of `Seq`'s associativity. This matters when the theory
   grows.

2. **Verification.** A measure-checker interpreter is a static
   termination proof. An egglog-generator interpreter is continuous
   cross-validation against a second implementation. These are not
   hypothetical — they're single-file additions once the AST is in
   place.

3. **Alignment with how we think.** The theory *is* a term rewriting
   system. It's a mathematical object. Representing it as an algebraic
   structure (rather than as an ad-hoc collection of C++ specializations)
   makes the code correspond to the thing it implements. Contributors
   reason about the rule set by thinking about rewrites; the framework
   reads the same way.

---

## Part V: Adversarial analysis

### Risk: PTX divergence from hand-written

The framework is predicated on "generates the same PTX as hand writing."
The guarantee rests on:

- `if constexpr` in the `applies` constexpr bool of each `Interpret`
  specialization discards inapplicable branches before code generation.
- `__forceinline__` on every `try_fire`, `run`, and `Lower::emit`
  collapses function boundaries.
- The `Interpret` catamorphism is fully template-resolved; there are no
  runtime dispatches on Program node types.

**Adversarial failure mode**: NVCC gives up on inlining deep template
chains past some threshold, leaving function boundaries. Symptoms:
extra local memory spills (passing `State*` / `Expr` across
boundaries), lower IPC, register count increase.

**Mitigation**: because the drop is atomic, we can't localize divergence
to a single operator as it happens. When the final gate runs, if PTX
regresses, bisect within the commit: temporarily restore one operator's
pre-framework body, rerun the gate, identify the offender, fix (usually
an `__always_inline__` on the relevant `Interpret` or `Lower` method),
restore the framework version. This adds debugging cost at failure
time versus the phased alternative, but is the price of not
maintaining two theory implementations in parallel.

### Risk: compile-time blow-up

Level 1 instantiates `Interpret<Theory, Prog, Op, A, B>` for each
`(Op, A, B)` triple, with each step of the `Seq` recursion a separate
instantiation. For the EML basis: 3 binary operators × 12 × 12 kind
pairs × ~8 rules per program = ~3,500 `Interpret<..., Rule<...>, ...>`
instances. Plus combinator-wrapper instantiations.

Current `eml_rewrite_theory.cuh` compiles in ~60 seconds. Estimated
framework compile time: 2–3×. Gating budget: 3 minutes for the kernel
file. If the gate fails on compile time, stratify inside the same
commit: each operator's program lives in its own `.cuh` so nvcc can
cache across compilations within a build.

### Risk: ordering dependence

The framework is explicit about ordered first-match dispatch. But a
contributor adding a rule in the wrong position can still introduce
a correctness bug (two rules where a later one should have fired
first).

**Mitigations**:
1. Document the ordering invariant: "cheaper / more-constant rules
   earlier; rewriting rules later; `Terminal` last."
2. Audit: the last element of every operator's program is
   `Terminal<Op>`.
3. Conflict detection: a future interpreter can check that no two
   `Rule`s have overlapping Match patterns with different Actions.
   Defer; not built at Level 1.

### Risk: debuggability regression

When a simplification fires wrong, the stack trace points into
`Interpret<EmlTheory, Seq<Scoped<FiniteDomain, Rule<...>>, ...>, Mul, Rat, Var0>::run`.
That's worse than a named `MulCase<Rat, Var0>` body.

**Mitigations**:
- Every `Rule` carries `Meta::name` (required).
- A `KERNEL_TRACE_RULES` build flag: when set, each fired rule
  `printf`s its name and `(Op, A, B)`. Release builds strip it.
- CPU-side unit tests exercise specific rules on hand-constructed
  inputs. Each test names the rule it expects to fire. Test breaks if
  the rule stops firing.

### Risk: rule contradiction

Two rules declaring contradictory behavior (e.g., `Mul::identity` =
`CanonRatOne` in one rule, = `CanonRatZero` in another). The framework
compiles and produces a broken kernel.

**Mitigations (layered)**:
1. **Compile-time concept audits** — `DistinctIdentityAbsorber`,
   `ConsistentInverseMatchesIdentity`, etc.
2. **Property-based fuzzing** (CPU) — random Expr inputs through
   `sym_*`, invariant checks (`sym_mul(s, a, sym_recip(s, a))` should
   equal `EXPR_RAT_ONE` for nonzero Rat `a`).
3. **Differential testing against egglog** — once the egglog-generator
   interpreter lands (Level 3), the kernel and egglog must agree on
   normalization for a test corpus.

### Risk: deep patterns don't fit Level 1

The reviewer of an earlier draft correctly noted there are ~5 deep-shape
rules in the current code (`Sub(a, Sub(0, b))`, etc.). Level 1's flat
Match DSL doesn't cover them.

**Plan**: hand-write bespoke `RewriterFor` specializations for these,
each named with `Meta`, each registered as a `Rule` in the appropriate
operator's program. They don't use the Match DSL; their `Match` is an
opaque type recognized by one `RewriterFor` specialization. This is
Level 1 reality: some rules are hand-written, the framework still
catalogs them.

**Escalation to Level 2** when: the bespoke rule count per operator
exceeds reusable-Match rule count; or a second basis would duplicate
shape logic; or the rule count exceeds visual audit capacity (say,
>15 rules per operator).

### Risk: confluence / termination not enforced

The framework doesn't prove confluence or termination at Level 1.
Every `Rule`'s `Meta` includes `ReducesMeasure`, but no interpreter
verifies it yet.

**Mitigations**:
1. **Prose invariants** documented in Part II.
2. **Overflow counter** in the kernel — termination failure surfaces
   as a spike in `overflow_count` in CI.
3. **`MeasureInterp`** at Level 3 — static termination check via
   rewrite-ordering.

### Risk: the abstraction becomes the product

This is a real risk, amplified by atomic landing: the initial drop is
larger, there is no intermediate "Level 1 delivered, pause, evaluate"
checkpoint. Mitigation: the Decisions section below commits explicit
triggers for Levels 2 and 3. The initial drop must deliver measurable
value (reduced duplication, explicit canonical-form commitment,
named-and-audited rule set, retirement of hand-coded Kont tags) before
any further abstraction is contemplated. Level 2 needs a shape-heavy
operator or a second basis; Level 3 needs a real consumer (egglog
sync, docs generator, measure checker).

---

## Part VI: Decisions

### Initial drop (Levels 1 and 1.5, atomic)

Everything below lands in one commit. There is no intermediate state
with half-ported operators or a partial framework. The verification
gate in Part VII is applied once, at landing.

1. **AST types** — `rewrite::{Seq, Scoped, Guarded, Rule, Terminal}`.
   Defined in a new `rewrite.cuh`.
2. **Match DSL** — `match::{Var, AnyKind, Exactly, RatLit, Shape}`.
   `Shape`'s children restricted to non-`Shape` at Level 1.
3. **Action DSL** — `action::{Ref, Canonical, Build, Return, Normalize}`.
4. **Meta** — `meta::Tag<name, ReducesMeasure, Orientation>`. Every
   `Rule` declares name and reduces measure; orientation defaults to
   "normalizing."
5. **Lower** — template specializations for `Return<...>` and
   `Normalize<...>` shapes. The `Normalize<Build<Op, Args...>>` family
   generalizes to arbitrary Action compositions: the rewriter
   synthesizes a `Kont<Action>` continuation type from each nested
   `Normalize`. The existing `K_LN`, `K_MUL`, `K_RECIP_MUL`, `K_MUL_LN`,
   `K_NEG` tags are retired. A rule with an Action shape `Lower` can't
   handle is a compile error.
6. **Interpret** — the simplifier catamorphism. Recursive template over
   the Program AST.
7. **`EmlTheory`** — in a new `eml_theory_rules.cuh`. Declares
   `ProgramFor<Op>` for the six current operators (Mul, Sub, Add, Ln,
   Exp, Recip). Factors universal rules via `concat_seq`.
8. **Audits** — `RuleC`, `DomainC`, `GuardC`, `ActionC`, `ProgramC`;
   `CommutativeMonoid<EmlTheory, Op>`, `AbelianGroup<EmlTheory, Op>`
   where applicable.
9. **Bespoke `Match` types** for the 4–5 deep-shape rewrites not
   expressible in the flat Match DSL. Each carries a `Meta::name`,
   lives alongside its operator's program, and has a custom `Lower`
   specialization.
10. **Rewritten `*Case` delegators** — `MulCase`, `SubCase`, `AddCase`,
    `LnCase`, `ExpCase`, `RecipCase` each collapse to a single
    unconstrained specialization that calls
    `Interpret<EmlTheory, ProgramFor<Op>, Op, A, B>::run(...)`. The
    prior three-way `requires`-clause partitioning disappears.
11. **Retirement** of the `Alg`/`Kont` enums as hand-coded tag lists.
    The `Algs` type-list from the landed refactor remains (alg
    dispatch is still needed); the per-kont hand-coded tags are
    replaced by synthesized continuations.

### Deferred behind triggers (Levels 2 and 3)

**Level 2 — deep `Shape` pattern matching.** Subsumes the bespoke
deep-shape rules. Triggers: a 6th deep-shape rule appears; a second
basis needs similar shape rewrites; rule count exceeds visual audit
capacity for an operator.

**Level 3 — second interpreter.** Consumes the same Program AST as
the simplifier. Triggers: committed need for egglog cross-validation;
committed need for auto-generated documentation; a static termination
check becomes valuable after a near-miss.

### Invariants to document and enforce

- **Layering.** Syntax in `eml_rewrite_language.cuh`; theory rules in
  `eml_theory_rules.cuh`; execution in `eml_rewrite_theory.cuh`.
  A rule author touches `eml_theory_rules.cuh`.
- **Canonical form.** EML canonicalizes inward. `Ln(Mul(...))` is
  canonical; `Add(Ln, Ln)` is not.
- **Reduction measure.** Node count, or secondary measure for
  structural rearrangements. Every `Rule` declares its class.
- **Dispatch.** Ordered first-match, not partition.
- **Strategy.** Innermost-first, single-pass. Operands are assumed
  already in normal form.
- **Program shape.** Last element of every `ProgramFor<Op>::type` is
  `Terminal<Op>`; audited by `ProgramC`.
- **Pre-intern world.** Laws fire before intern. Commutative operators
  need both left/right rules at Level 1 (Level 2 may add
  auto-mirroring via match canonicalization).

---

## Part VII: Implementation plan

The framework lands as a single commit. The order below is how the
files are written during the commit, not a delivery schedule — nothing
ships until everything ships.

1. **Write** `rewrite.cuh`, `match.cuh`, `action.cuh` — the AST, Match
   DSL, Action DSL. No theory content.
2. **Write** `rewriter.cuh` — `Interpret` catamorphism, generalized
   `Lower<Action>` that synthesizes `Kont<Action>` types for nested
   `Normalize` compositions, concept definitions (`RuleC`, `DomainC`,
   `GuardC`, `ActionC`, `ProgramC`, `CommutativeMonoid`, `AbelianGroup`).
3. **Write** `eml_theory_rules.cuh` — `EmlTheory::ProgramFor<Op>` for
   all six operators. Universal rule fragments factored out via
   `concat_seq`. Bespoke `Match` types for the 4–5 deep-shape rewrites,
   each with a `Meta::name` and a custom `Lower` specialization in the
   same file.
4. **Rewrite** `eml_rewrite_theory.cuh` — collapse every `*Case<A, B>`
   specialization to a single delegator that calls
   `Interpret<EmlTheory, ProgramFor<Op>, Op, A, B>::run(...)`. Remove
   the `Alg`/`Kont` enum definitions that are now synthesized by
   `Lower`. The `hylo` trampoline stays (it still dispatches over the
   runtime `Alg` index); only its hand-written `KontX` structs and
   `KontC`-audited tuple go away.
5. **Run** the full verification gate. If anything fails, diagnose and
   fix within the same commit.

### Verification gate (single, at landing)

- `nvcc -ptx -arch=sm_89` compiles cleanly.
- `cargo build --release -p tree-search --features gpu` compiles cleanly.
- `cargo test` — all existing tests pass.
- `search 17 mul --gpu` — 8 hits, structurally identical to baseline.
- `bench mul --max-k 17 --runs 3` — duration, regs, occupancy, IPC,
  L1 hit, L2 hit all within 5% of the 77 ms / 37 regs / 82% / 2.75 /
  74% / 100% baseline.
- Compile time for `kernel_rewrite.cu` under 3 minutes.
- Full search over the paper-verified targets (exp, ln, neg, recip,
  sub, add, mul, div, sqr) reproduces the K values from the repo's
  tracked `reductions.csv` (the 7/8 paper matches we already have).

### Failure mode and bisection

If PTX diverges at the final gate, bisecting happens *within the
commit* — swap one operator at a time back to its pre-framework body,
rerun the gate, find the offender, fix, restore. This is the cost of
atomic landing: more work at the failure point, offset by not
maintaining two versions of the theory during a phased rollout.

### Decision points

If any of these happen post-landing, re-open this doc and update
Part VI:

- Post-landing PTX regression > 5% appears in a later ncu run.
- Compile time exceeds 3 minutes after an unrelated edit.
- A second basis materializes — revisit the "single basis per binary"
  constraint and whether Level 2 should be accelerated.
- The deep-shape rule count for any operator exceeds 6 (nudges
  Level 2 from "deferred" toward "ready when we have time").
- Egglog cross-validation becomes a committed requirement
  (triggers Level 3).

---

## Appendix A: Glossary

| Term | Meaning |
| --- | --- |
| Action | The semantic result of a rule. Expressed in the Action DSL (`Return`, `Normalize`, `Build`, `Ref`, `Canonical`). |
| AST (for rewrites) | The tree type defined by the grammar `Program ::= Seq | Scoped | Guarded | Rule | Terminal`. |
| Basis | The set of constructors + rules for a target language (EML here; future trig, boolean, etc.). |
| Canonical form | The normal form an expression rewrites to, given the theory's rules. |
| Canonical seed | A `CanonicalSeed<K, Index, ...>` declaring a fixed pool slot for a canonical value (`EXPR_RAT_ZERO`, `EXPR_VAR0`, etc.). |
| Catamorphism | A structural recursion over an algebraic data type. `Interpret` is one over the Program AST. |
| Combinator | A constructor of the rewrite AST that takes inner programs (`Seq`, `Scoped`, `Guarded`). |
| Decision | The return type of alg / kont handlers: `{DONE, TAIL, CALL}` with payloads. An execution-layer type. |
| Domain | A compile-time predicate over kind pairs `(A, B)`, used by `Scoped`. |
| Equation | A symmetric mathematical statement (`Ln(Mul a b) = Add(Ln a, Ln b)`). Has no preferred direction. |
| Expr | The 2-byte type-erased expression handle. |
| Free algebra | The algebraic structure generated by a signature, with no additional axioms. Programs form a free algebra over rewrite operations. |
| Guard | A runtime predicate with a static `check(...)` method. |
| Homomorphism | A structure-preserving map between algebraic structures. Ambiguous as a rewrite direction; see "orientation." |
| Id<K> | Typed handle carrying the constructor type K at compile time. |
| Interpreter | A catamorphism over the Program AST that produces a specific artifact (kernel code, egglog rules, docs, measure check). |
| Intern | The pool deduplication mechanism. `intern_binary<Op>(s, a, b)` returns the Expr for `Op(a, b)`, reusing existing nodes. |
| Involution | An operation that is its own inverse: `F(F(x)) = x`. |
| Kind | A constructor type (`Mul`, `Sub`, `Ln`, `Rat`, `Undef`, ...). |
| Lowering | The translation of a semantic Action to execution-layer `Alg` / `Kont` / `Decision`. Framework-internal. |
| Match | A pattern that recognizes an expression shape. Expressed in the Match DSL. |
| Meta | A `Rule`'s metadata: name, reduction measure, orientation. |
| Monoid | An algebraic structure with associative binary operation and identity. `Seq` is a monoid under concatenation. |
| Orientation | The direction a rewrite fires. `Ln(Mul a b) → Add(Ln a, Ln b)` is the outward orientation; the EML basis uses the inward. |
| Pool | The per-thread fixed-size `Node[POOL_SIZE]` storing all live expressions. |
| Program | The AST representing an operator's complete rewrite behavior. |
| Reduction measure | The quantity a rewrite must decrease (or preserve, for bridges) for termination. Node count, by default. |
| Rule | The leaf of the rewrite AST: `Rule<Match, Action, Meta>`. |
| State | Per-thread rewrite state: pool + pool_size + overflow flag. |
| Syntax | Kind declarations and their metadata. Separate from theory. |
| Terminal | The unconditional fallback rewrite `Terminal<Op>` that interns the node as-is. Always last in a `Seq`. |
| Theory | A named collection of rewrites + canonical form + reduction measure commitments (`EmlTheory`). |

## Appendix B: File references

### Current kernel source

- `src/kernel_rewrite.cu` — kernel entry.
- `src/rewrite_search_kernel.cuh` — generic search loop.
- `src/rewrite_kernel_config.cuh` — compile-time constants.
- `src/term_rewrite_core.cuh` — kind-traits infrastructure.
- `src/term_rewrite_dispatch.cuh` — visitor + case-audit.
- `src/flat_pool_machine.cuh` — State + intern.
- `src/eml_rewrite_language.cuh` — EML kinds. **Syntax only; no theory
  content.**
- `src/eml_rewrite_theory.cuh` — currently carries both theory
  declarations and execution lowering. After refactor: execution layer
  only (the `*Case` delegators, `Alg`/`Kont` definitions, `hylo`).
- `src/eml_search_basis.cuh` — Leaf alphabet, combine, Target.

### Files to create

- `src/rewrite.cuh` — Program AST types.
- `src/match.cuh` — Match DSL.
- `src/action.cuh` — Action DSL.
- `src/rewriter.cuh` — `Interpret` catamorphism, `Lower`.
- `src/eml_theory_rules.cuh` — `EmlTheory::ProgramFor<Op>`. **Theory
  layer: rule declarations live here.**

## Appendix C: Rule inventory

Cross-reference from current code to framework representation.
"Bespoke" means the rule is hand-written in the initial drop
(recognized by a custom `Match` type and `Lower` specialization).
Level 2 would fold bespoke rules into the general Match DSL; that's
deferred, not scheduled.

| Current code | Location | Classification | Framework representation |
| --- | --- | --- | --- |
| `MulCase<Undef, _>` / `MulCase<_, Undef>` | `eml_rewrite_theory.cuh:230-233` | Universal | `Scoped<HasUndef, UndefPropagationRule>` |
| `MulCase<Rat, Rat>` constant arithmetic | `:240-246` | Constant evaluation | Bespoke `Rule` with `RatLit` Matches |
| `MulCase` ExactFinite identity checks | `:264-266` | Reusable algebraic | `MulLeftIdentity` + `MulRightIdentity` |
| `MulCase` ExactFinite absorber | `:267` | Reusable (domain-scoped) | `Scoped<FiniteDomain, MulAbsorber>` |
| `MulCase<Rat, _>` with value = -1 | `:272-274` | Basis bridge | `MulNegOneBridge` with `Normalize<Build<Sub, ...>>` Action |
| `MulCase` Recip(x)*x cancellation | `:275-280` | Reusable algebraic | `MulInverseCancel` |
| `RecipCase<Mul>` distribution | `:254-260` | Basis bridge | Bespoke `Rule`; Level 1.5 generalizes |
| `SubCase<Ln, Ln>` (quotient rule) | `:394-396` | Reusable algebraic | `Rule` with `Normalize<Build<Ln, Normalize<Build<Mul, Ref<0>, Normalize<Build<Recip, Ref<1>>>>>>>` |
| `AddCase<Ln, Ln>` (product rule) | `:446-448` | Reusable algebraic | `Rule` with `Normalize<Build<Ln, Normalize<Build<Mul, Ref<0>, Ref<1>>>>>` |
| `SubCase` inspect-B-children (`Sub(a, Sub(0, b))`) | `:364-393` | Deep shape | Bespoke `Rule` in initial drop; Level 2 would fold into nested `Shape` |
| `AddCase` inspect-A/B-children (`Add(Sub(0, x), y)`) | `:436-444` | Deep shape | Bespoke `Rule` in initial drop; Level 2 would fold into nested `Shape` |
| `LnCase<Exp>` / `ExpCase<Ln>` (involutions) | — | Reusable algebraic | `Involutive<Ln, Exp>` → `Rule` pair |
| Terminal intern | `intern_{unary,binary}<Op>` | Always-last terminal | `Terminal<Op>` |

### Rule classification vocabulary

For doc cross-references:

- **Universal rule.** Applies across all operators of a given arity.
  E.g., undef propagation. Lives in a shared `Seq` concatenated into
  each operator's program.
- **Reusable algebraic rule.** Instance of a named algebraic property
  (identity, absorber, inverse cancellation, self-result, involutive,
  homomorphism). Shared across operators with matching structure.
- **Constant evaluation rule.** Computes a result when operands are
  known literals. E.g., `Rat × Rat → Rat`.
- **Domain-refined rule.** An algebraic rule that holds only in a
  subset of kind pairs. Wrapped in `Scoped`.
- **Basis bridge rule.** Non-canonical-form rewrite that encodes a
  missing primitive via existing primitives. E.g., `Mul(-1, x) → Sub(0, x)`.
- **Deep-shape rule.** Rewrite whose Match inspects a child's children.
  Bespoke `Rule` type in the initial drop (custom `Match` + custom
  `Lower`); would fold into the general Match DSL if Level 2 lands.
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
  "partition" to "ordered first-match"; (5) enumerated law-level
  audits; (6) added canonicalization interaction section; (7) added
  reduction measures to every rule example; (8) reworked Level 2
  trigger to complexity-based; (9) strengthened the categorical
  framing as the architectural destination with a concrete roadmap
  through Level 1.5 / 2 / 3; (10) added classification vocabulary and
  migration table.
- **2026-04-17 (r3).** Atomic-drop revision. The framework lands in a
  single commit rather than phased rollout. Key changes: (1) Levels 1
  and 1.5 collapsed into a single "initial drop" — the hand-coded
  `KontX` structs and their tuple/dispatch go away immediately,
  replaced by `Lower<Action>` synthesizing continuation types from
  nested `Normalize` compositions; (2) implementation plan rewritten
  from 10 incremental steps to 5 authoring steps plus one verification
  gate at landing; (3) failure-mode prose replaces "per-step bisection"
  with "within-commit bisection" (temporarily restore one operator's
  old body to localize a regression); (4) migration table retitled
  "rule inventory" since there's no longer a migration timeline;
  (5) adversarial analysis updated to reflect the larger atomic
  landing surface versus the per-step safety of phased delivery.
