# Egglog Containers vs A/C/D — Verified Research Report

## TL;DR

- **Commutativity (C)**: Free. The `MultiSet` container is order-insensitive by construction; `(multiset-of a b) == (multiset-of b a)` holds at the value level (egglog/tests/web-demo/multiset.egg:9-12). The blog post relies on this and demonstrates it directly.
- **Associativity (A)**: NOT free. The blog post does NOT show a multiset-only solution that flattens nested `Sum(Sum(...), x)`. The `eqsat-basic-multiset.egg` example (egglog/tests/web-demo/eqsat-basic-multiset.egg) lifts every binary `Add a b` into `Sum (multiset-of a b)` but does not include a flattening rule; the post mentions but does not demonstrate `multiset-sum` for assoc-flattening of `Sum`/`Product`. Real associativity over multisets requires either (a) a one-rule flattening `Sum(ms_with_Sum_inside) -> Sum(multiset-sum-multisets ...)` not shown in the post, or (b) using `unstable-multiset-flat-map` as the polynomial canonical form does.
- **Distributivity (D)**: Addressed but expensive. The blog explicitly shows distributivity as a cross-product rule using `unstable-multiset-map` + partial application + `multiset-contains` (lines 67-83 of `eqsat-basic-multiset.egg`); the polynomial canonical form (`MultiSet[MultiSet[Value]]`) avoids materializing the distribution by representing sum-of-products structurally (factoring-multisets.egg:70-93).

## What the blog post actually says

### The blowup demo (introduction)

The blog post (https://uwplse.org/2026/02/24/egglog-containers.html) opens with `2 + a + b + b + 3` under combined `assoc | comm_dist_fold`:

> "While e-graphs are powerful, they can 'blow up'... if we start with `2 + a + b + b + 3` and add A/C/D rules we can see it increase in size."

The first ruleset (`comm_dist_fold`) explicitly contains commutativity (`a + b -> b + a`), distributivity (`a * (b + c) -> (a * b) + (a * c)`), and constant folding. Associativity is added separately as `birewrite(a + (b + c)).to((a + b) + c)`. The post does not cite specific node counts for `2 + a + b + b + 3`; the cited node counts (79,974 / 2,125,338 / 112,144 / 2,582,934) come from Appendix 1's cloth-simulation gradient.

### What the multiset section actually addresses

The narrative arc of the post is:
1. **Problem**: A+C+D rewriting blows up.
2. **Container**: `MultiSet[Num]` with a single `sum_(MultiSet[Num])` constructor gets commutativity for free at the value level.
3. **Constant-folding rules**: rewritten over multisets via `multiset-remove`/`multiset-insert` and an index function — the *headline win* is the constant-folding example, not A or D.

The post explicitly addresses commutativity:
> "Now if we construct `sum_(MultiSet(a, b))` this will be equal to `sum_(MultiSet(b, a))` due to the implementation of multiset b being order insensitive"

It does **not** explicitly address associativity in the body — there is no `Sum(Sum(...), x)` flattening discussion. Appendix 2 alludes to it via Yihong's example: "if we represented this as a product of a multiset, we could simply have a rule that looked for a zero element... A `product(Multiset(...))` operation can handle associativity and commutativity and the rebuilding handles merges." This is hand-wavy; no test in the egglog repo demonstrates pure-multiset associativity flattening.

The post does **not** present distributivity inside the main body; it is deferred to Appendix 1 (the polynomial canonical form) and to Appendix 2 (Sophia B's `f(a+b)+1 = f(a)+f(b)` which the post says "we would have to encode that rule over multisets and add constant propagation").

### Stated limitations

> "One issue is that composing functions of primitives is currently very limited. The only tool we have is currying, but it is not possible to reorder arguments or compose them in more complicated manners."

> "Implementing these higher order functional primitives on containers is also challenging, due to the lack of built-in generic type support in Egglog."

## Upstream egglog primitives, by A/C/D

### Commutativity — free

`(sort MathMultiSet (MultiSet Math))` plus `multiset-of` gives value-level set equality (egglog/src/sort/multiset.rs:48). The container is implemented as a `BTreeMap<T, usize>` keyed on value (egglog/src/sort/multiset.rs:776-780), so two multisets built in different orders hash and compare identical (egglog/src/sort/multiset.rs:887-895). Verified: tests/web-demo/multiset.egg:9-12.

### Associativity — primitives exist, but no canonical pattern

Relevant primitives at egglog/src/sort/multiset.rs:46-73:
- `multiset-sum` — `MultiSet ⊎ MultiSet -> MultiSet` (sum of two multisets, line 154). This is the workhorse for "merge two flat representations."
- `multiset-sum-multisets` — `MultiSet[MultiSet[T]] -> MultiSet[T]` (line 614-665). This is the actual associativity primitive: it flattens a multiset of multisets, registered only when the inner sort is itself a multiset (line 170-181).
- `unstable-multiset-flat-map` — `(MultiSet[X], X -> MultiSet[X]) -> MultiSet[X]` (line 486-551). Maps then flattens — used in factoring-multisets.egg:97 and :105 to rewrite a polynomial in normal form.

There is **no built-in primitive that automatically flattens `Sum(multiset-of (Sum inner) x)` into `Sum(multiset-sum inner (multiset-of x))`**; you must write the rule yourself. None of the demonstrated tests in the egglog repo do this in a single rule for an A-only normalizer; they all combine it with the polynomial-form pipeline.

`tests/web-demo/eqsat-basic-multiset.egg` does NOT flatten. Inspecting lines 19-20:
```lisp
(rewrite (Add a b) (Sum (multiset-of a b)))
(rewrite (Mul a b) (Product (multiset-of a b)))
```
This lifts only binary form; nested `Add(Add(a,b), c)` becomes `Sum(multiset-of (Sum(multiset-of a b)) c)` — a 2-element multiset containing a 2-element multiset, not a flat 3-element one. Egglog's congruence + commutativity gives merging on the inner pairs only; the outer Sum is not associated with any reorder of the leaves. This is a real gap relative to the binary `Add a (Add b c) ↔ Add (Add a b) c` rewrite.

### Distributivity — addressed two ways

**Way 1: cross-product rule** (eqsat-basic-multiset.egg:53-83):
```lisp
; (rewrite (Mul a (Add b c))
;          (Add (Mul a b) (Mul a c)))

; -> we would like to write it like this, but cannot (yet) bc we can't match on the inner structure of the multisets
;    and we don't support anonymous functions

;; so instead we can define a function and partially apply it to get the same function as the lambda
(constructor tmp-fn (MathMultiSet Math) Math)
(rewrite (tmp-fn xs x) (Product (multiset-insert xs x)))

(rule
  ((= sum (Sum bc))
   (= product (Product product-inner))
   (multiset-contains product-inner sum)
   (> (multiset-length product-inner) 1)
   (= a (multiset-remove product-inner sum)))
  ((union product (Sum
      (unstable-multiset-map
        (unstable-fn "tmp-fn" a)
        bc)))))
```

This requires `UnstableFn` partial application (egglog/src/sort/fn.rs:1-12). It is one rule but with high fanout: every `Product` containing a `Sum` triggers a re-distribution.

**Way 2: polynomial canonical form** (factoring-multisets.egg:70-93). Represent `a*b + c*d + e*f²` as `MultiSet[MultiSet[Value]]` where outer = sum, inner = monomial. Then:
- A `Value___add__` becomes `(polynomial (multiset-of (multiset-of n1) (multiset-of n2)))` (line 74-79) — wraps each operand in a singleton monomial.
- A `Value___mul__` becomes `(polynomial (multiset-of (multiset-of n1 n2)))` (line 81-86) — single monomial of two factors.
- The "unwrap monomial" rule (line 96-102) uses `unstable-multiset-flat-map` to flatten nested monomials when products are unioned.
- The "unwrap polynomial" rule (line 104-110) flattens nested polynomials.

This is the actual A/C/D normalization: addition is now a single `polynomial(MS)` constructor (commutative + associative by construction), multiplication is the inner `MS` (also commutative + associative), and distribution is *implicit* in the structure (a sum of products is exactly a multiset of multisets).

The post explicitly notes the cost: "this one only has 927 [nodes], which is only slightly more than the original size after distributing (904 nodes)" versus "13,040 [nodes] in the e-graph" with full distribution. The polynomial form costs approximately the size of the *already-distributed* expression, which is itself exponentially larger than the factored input. So **D is not free** — it is delayed/encoded structurally rather than enumerated as e-classes.

### Other container sorts (not used by the post for A/C/D)

- `Vec` (egglog/src/sort/vec.rs:43-60): `vec-of`, `vec-append`, `vec-push`, `vec-get`, `vec-set`, `vec-length`, `unstable-vec-map`. Order-sensitive — gives associativity but **not** commutativity.
- `Set` (egglog/src/sort/set.rs:43-57): `set-of`, `set-union`, `set-insert`, `set-diff`, `set-intersect`. Like multiset but no count tracking. Useful when duplicates would be merged (idempotent operations).
- `Map` (egglog/src/sort/map.rs:69-79): `map-empty`, `map-insert`, `map-get`, `map-contains`, `map-remove`. No bulk operations; not suited for A/C/D.
- `UnstableFn` (egglog/src/sort/fn.rs:1-12): partial application primitive, required for `unstable-multiset-map`/`-filter`/`-reduce` to express the cross-product distribution rule.

## What our codebase's commutativity-only migration is missing

Our migration plan: `(constructor MulSet (MultiSet Expr) Expr)` plus `(rewrite (Mul a b) (MulSet (multiset-of a b)))`. After landing this:
- `(MulSet ms_ab) == (MulSet ms_ba)` for any reordering — C achieved.
- `(MulSet (multiset-of (MulSet (multiset-of a b)) c))` is **not** equal to `(MulSet (multiset-of a b c))` — A is missing.
- `(MulSet (multiset-of (Add ...) x))` does not distribute — D is missing.

To get A, add a flattening rule (single rule, low fanout, NOT a blowup risk because it strictly reduces nesting depth):
```lisp
(rule ((= outer (MulSet ms))
       (= inner (MulSet inner-ms))
       (multiset-contains ms inner))
      ((union outer (MulSet
        (multiset-sum inner-ms (multiset-remove ms inner))))))
```
This costs `O(|ms|)` per outer multiset that contains a nested `MulSet`. It is monotone (reduces nesting), so it saturates.

To get D over a `Sum`/`MulSet` mix, the cross-product rule from eqsat-basic-multiset.egg:67-83 is needed and reintroduces blowup. A `MultiSet[MultiSet[Expr]]` polynomial form would represent products structurally without enumeration but is a much larger refactor — the entire `Add`/`Mul` API has to change at once.

## Recommendation

**Land C alone first; then add A as a single flattening rule; defer D.** Rationale:

1. **C alone** (current plan) gets the commutativity rules out of the e-graph for free. Risk: zero — multiset value-equality is a value-level invariant, never causes runtime growth.
2. **A as a one-rule flattening** (`MulSet` containing `MulSet` flattens). Cost: one rule per associative operator. Risk: zero growth — strictly nesting-reducing and saturates immediately. This is missing from the blog's main body but is the natural next step and is **not** demonstrated by `eqsat-basic-multiset.egg` (which does not flatten Sum-of-Sum or Product-of-Product).
3. **D via cross-product (Way 1)**: REJECT for our use case. The eqsat-basic-multiset.egg distribution rule (lines 67-83) reintroduces fanout; for our K-bounded GPU search, this would defeat the canonical-form fingerprint design.
4. **D via polynomial form (Way 2)**: Worth considering only if we want a full polynomial canonicalizer. This is a larger refactor (entire `Add`/`Mul` API moves to `polynomial(MultiSet[MultiSet])`) and only pays off when distribution would otherwise dominate cost. For our codebase — where rewrites are dominated by exp/log identities, not multinomial expansion — the cost is unlikely to be justified.

The blog post's headline win (factoring cloth-sim gradients from cost 2,125,338 → 79,974) is enabled by the polynomial form (Way 2), not by raw multiset commutativity. Our migration captures only the cheap part of that win; the expensive part is not demonstrated to apply to our domain.

## Cross-references

- Blog post: https://uwplse.org/2026/02/24/egglog-containers.html
- Multiset primitives: /home/connorbaker/egglog/src/sort/multiset.rs:46-73 (reserved list), :130-202 (registration)
- Multiset-of-multisets sum: /home/connorbaker/egglog/src/sort/multiset.rs:614-665 (`SumMultisets`)
- Vec / Set / Map primitives: /home/connorbaker/egglog/src/sort/vec.rs:43-60, set.rs:43-57, map.rs:69-79
- UnstableFn (partial application): /home/connorbaker/egglog/src/sort/fn.rs:1-12
- Multiset C verification: /home/connorbaker/egglog/tests/web-demo/multiset.egg:9-12
- Multiset A/C/D worked example (Sum/Product, manual distribution): /home/connorbaker/egglog/tests/web-demo/eqsat-basic-multiset.egg:1-124
- Polynomial canonical form (the headline factoring example): /home/connorbaker/egglog/tests/factoring-multisets.egg:70-110
- Multiset value-equality implementation (BTreeMap-backed): /home/connorbaker/egglog/src/sort/multiset.rs:776-895
