#pragma once

// rewrite::computes  — library-provided Compute primitive vocabulary.
//
// Each primitive declares its input/output kinds, exposes a static
// `apply(...)` that consumes bound Exprs and returns an Expr, and
// (optionally) declares a tuple of algebraic properties. The body is
// library-owned; theories only reference these primitives by name.
//
// Properties are structural claims about the primitive (commutativity,
// identity, absorber, inverse-of). The library ships a
// ComputePrimitiveConsistent audit that verifies properties are
// well-formed (declared input kinds match property shape, claimed
// identity/absorber seeds are valid Rat literals, etc.). Exhaustive
// runtime verification over bounded domains is a separate CI job;
// when it lands, it reads properties_of<Prim>.

#include <cstdint>
#include <string_view>
#include <tuple>
#include <type_traits>

#include "../syntax/eml/kinds.cuh"
#include "errors.cuh"
// Note: `input_kinds` / `output_kind` member aliases name syntax-layer
// Kind tags (`syntax::eml::Rat`). This is a SYNTAX coupling, inherent
// in the vocabulary — kind identity is syntax's job — and distinct
// from the backend coupling we decouple below. Removing the syntax
// coupling would require per-theory kind universes, out of scope here.

namespace rewrite::computes {

// ---------- Overflow policy ----------
//
// Compute primitives need an Expr to return on domain errors (Rat
// value outside int8_t range). The specific "Undef" expression is
// theory-specific — Undef is a canonical seed owned by the theory
// layer. `OverflowPolicy<State>` is a customization point the theory
// specializes to provide its canonical Undef expr. The library's
// `rat_arith_result` consults it through dependent-name lookup so
// the specialization needs only to be visible at instantiation time
// (not at rat_arith_result's definition site).
template <class State>
struct OverflowPolicy {
    // Primary template is deliberately unspecialized — theories must
    // opt in. A missing specialization surfaces at the first call to
    // rat_arith_result with a "no member named undef_expr" diagnostic.
};

// Backend accessor: read the signed int8 rational value from the pool
// node that `x` points into. Templated over StateT and ExprT so the
// library does not name concrete `backend::gpu::State` or
// `syntax::eml::Expr` — the duck-typed requirement is that `StateT`
// has a `pool` array indexable by `ExprT::idx()`, whose elements have
// an `int8_t rat()` accessor.
template <class StateT, class ExprT>
[[nodiscard]] __forceinline__ __device__
int8_t rat_value_of(StateT* s, ExprT x) {
    return s->pool[x.idx()].rat();
}

// BackendRatIntern<StateT>: customization point the theory specializes
// to provide `intern_rat(StateT*, int8_t) -> ExprT`. Primary template
// is unsatisfiable to force the theory to opt in.
//
// Contract:
//   struct BackendRatIntern<TheoryState> {
//     [[nodiscard]] __device__ static TheoryExpr
//     intern_rat(TheoryState* s, int8_t v);
//   };
//
// - `v` is guaranteed in [-128, 127] by `rat_arith_result`; overflow is
//   handled ABOVE this call via `OverflowPolicy::undef_expr()`.
// - `intern_rat` may still set `s`'s overflow flag if interning exhausts
//   the pool; returning an Undef sentinel is the contract in that case.
// - Commutativity doesn't apply (Rat is a nullary kind); no
//   canonicalization required.
template <class StateT>
struct BackendRatIntern {
    static_assert(sizeof(StateT) == 0,
                  "Theory must specialize rewrite::computes::BackendRatIntern "
                  "to provide intern_rat(StateT*, int8_t) -> ExprT. "
                  "See computes.cuh's docstring for the contract.");
};

// On out-of-range result: sets State::overflow and returns the
// theory's canonical Undef expression per `OverflowPolicy<StateT>`.
// Non-overflow path delegates to BackendRatIntern<StateT>.
template <class StateT>
[[nodiscard]] __forceinline__ __device__
auto rat_arith_result(StateT* s, int v)
    -> decltype(BackendRatIntern<StateT>::intern_rat(s, static_cast<int8_t>(v)))
{
    if (v < -128 || v > 127) [[unlikely]] {
        s->overflow = true;
        return OverflowPolicy<StateT>::undef_expr();
    }
    return BackendRatIntern<StateT>::intern_rat(s, static_cast<int8_t>(v));
}

// Rat arithmetic primitives, parameterized on the theory's Rat kind.
// The Rat kind enters only in the input_kinds / output_kind structural
// declarations; the runtime apply bodies are fully kind-polymorphic
// (they dispatch via rat_value_of / rat_arith_result on StateT / ExprT).
// Each theory's TheoryTraits exposes `using Rat = syntax::xxx::Rat`,
// and rule authors reference `comp::RatAdd_<typename T::Rat>` (or the
// theory-local alias `using RatAdd = comp::RatAdd_<Rat>`).
//
// `inverse_prim` on RatAdd_ names RatNeg_ for the same Rat; the
// InverseOf property well-formedness check uses this member alias
// instead of a tuple-membership test, so cross-Rat mismatches surface
// as a type-equality failure with the offending Prim+Other spelled out
// in the compile trace.

// Each primitive exposes `egglog_form` + `egglog_respects_overflow`
// for the `EgglogGenerator` renderer:
//   * `egglog_form` — the egg function name the rendered rule calls
//     when this Compute primitive is the RHS. Names an egglog
//     BigRat built-in (`+`, `-`, `*`, `neg`). The renderer wraps
//     the call in the theory's `Rat` constructor: for
//     `RatMul_(Ref<0>, Ref<1>)` with Rat-extracted payloads
//     `?r0`/`?r1`, the emitted RHS is `(Rat (* ?r0 ?r1))`.
//   * `egglog_respects_overflow` — does egglog's unbounded-rational
//     arithmetic match the kernel's int8 clamp? The kernel returns
//     Undef on |result| > 127; egglog's `BigRat` keeps going. For
//     inputs in-range this is a non-issue; on overflow, egglog
//     derives a value the kernel has collapsed to Undef — egg
//     finds FEWER equivalences than the kernel, not more (kernel
//     unifies everything with Undef; egg leaves distinct values
//     distinct). Conservative classification: keep `false` so
//     these rules land on `kernel-approximate` and the faithful
//     bucket's missed-merge signal stays clean. Tightening to
//     `true` requires bounding the rule's input rationals.

template <class Rat> struct RatAdd_;
template <class Rat> struct RatSub_;
template <class Rat> struct RatMul_;
template <class Rat> struct RatNeg_;

template <class Rat>
struct RatNeg_ {
    using rat_kind    = Rat;
    using input_kinds = std::tuple<Rat>;
    using output_kind = Rat;
    static constexpr std::string_view egglog_form = "neg";
    static constexpr bool egglog_respects_overflow = false;
    template <class StateT, class ExprT>
    [[nodiscard]] __forceinline__ __device__
    static ExprT apply(StateT* s, ExprT a) {
        return rat_arith_result(s, -static_cast<int>(rat_value_of(s, a)));
    }
};

template <class Rat>
struct RatAdd_ {
    using rat_kind     = Rat;
    using input_kinds  = std::tuple<Rat, Rat>;
    using output_kind  = Rat;
    using inverse_prim = RatNeg_<Rat>;
    static constexpr std::string_view egglog_form = "+";
    static constexpr bool egglog_respects_overflow = false;
    template <class StateT, class ExprT>
    [[nodiscard]] __forceinline__ __device__
    static ExprT apply(StateT* s, ExprT a, ExprT b) {
        return rat_arith_result(s,
            static_cast<int>(rat_value_of(s, a)) + static_cast<int>(rat_value_of(s, b)));
    }
};

template <class Rat>
struct RatSub_ {
    using rat_kind    = Rat;
    using input_kinds = std::tuple<Rat, Rat>;
    using output_kind = Rat;
    static constexpr std::string_view egglog_form = "-";
    static constexpr bool egglog_respects_overflow = false;
    template <class StateT, class ExprT>
    [[nodiscard]] __forceinline__ __device__
    static ExprT apply(StateT* s, ExprT a, ExprT b) {
        return rat_arith_result(s,
            static_cast<int>(rat_value_of(s, a)) - static_cast<int>(rat_value_of(s, b)));
    }
};

template <class Rat>
struct RatMul_ {
    using rat_kind    = Rat;
    using input_kinds = std::tuple<Rat, Rat>;
    using output_kind = Rat;
    static constexpr std::string_view egglog_form = "*";
    static constexpr bool egglog_respects_overflow = false;
    template <class StateT, class ExprT>
    [[nodiscard]] __forceinline__ __device__
    static ExprT apply(StateT* s, ExprT a, ExprT b) {
        return rat_arith_result(s,
            static_cast<int>(rat_value_of(s, a)) * static_cast<int>(rat_value_of(s, b)));
    }
};

template <class Outer, class... Inners> struct Compose {};

// ---------- Property tags ----------
//
// Structural algebraic claims a primitive may declare in
// `properties_of<Prim>::type`. The library audits well-formedness at
// compile time; exhaustive/symbolic verification is a separate CI job
// reading the same properties.

namespace properties {

// CommutativeIn<I, J>: swapping args at positions I and J gives the
// same result. For binary primitives typically I=0, J=1.
template <size_t I, size_t J> struct CommutativeIn {};

// IdentityOn<Seed>: Prim(x, Seed) = x and Prim(Seed, x) = x.
// Seed is a canonical seed type; for EML's Rat primitives, usually
// CanonRatZero (Add) or CanonRatOne (Mul).
template <class Seed> struct IdentityOn {};

// RightIdentityOn<Seed>: Prim(x, Seed) = x (one-sided identity). Used
// for non-commutative primitives where only the right-argument
// identity makes sense (e.g., RatSub with Seed=0: x - 0 = x but
// 0 - x != x).
template <class Seed> struct RightIdentityOn {};

// AbsorberOn<Seed>: Prim(x, Seed) = Seed (absorbs on both sides).
template <class Seed> struct AbsorberOn {};

// InverseOf<OtherPrim>: Prim(x, OtherPrim(x)) = identity.
// For EML: InverseOf<RatNeg> on RatAdd (x + -x = 0).
template <class OtherPrim> struct InverseOf {};

// Involution: Prim(Prim(x)) = x. For unary primitives.
struct Involution {};

}  // namespace properties

// Theory-independent property declarations for each library primitive.
// CommutativeIn / Involution / InverseOf are structural and don't
// depend on theory-chosen seeds. Declared as primary templates on the
// Rat kind so all theory instantiations automatically inherit the
// same theory-independent property set.
template <class Prim>
struct properties_of { using type = std::tuple<>; };

template <class Rat>
struct properties_of<RatAdd_<Rat>> {
    using type = std::tuple<
        properties::CommutativeIn<0, 1>,
        properties::InverseOf<RatNeg_<Rat>>>;
};

template <class Rat>
struct properties_of<RatSub_<Rat>> { using type = std::tuple<>; };

template <class Rat>
struct properties_of<RatMul_<Rat>> {
    using type = std::tuple<properties::CommutativeIn<0, 1>>;
};

template <class Rat>
struct properties_of<RatNeg_<Rat>> {
    using type = std::tuple<properties::Involution>;
};

// Theory-specific property extensions: IdentityOn / AbsorberOn whose
// seeds are theory-chosen. Theories specialize this template on their
// own Theory type so multiple theories coexist in a single translation
// unit without ODR conflicts. The second parameter is the consuming
// theory (e.g., `theory::eml::EmlTheory`); each theory specializes only
// on its own `Theory` argument. The library's `all_properties_of_t`
// below concatenates library-declared and theory-declared tuples.
template <class Prim, class Theory>
struct theory_properties_of { using type = std::tuple<>; };

template <class Prim>
using properties_of_t = typename properties_of<Prim>::type;

template <class Prim, class Theory>
using theory_properties_of_t = typename theory_properties_of<Prim, Theory>::type;

template <class Prim, class Theory>
using all_properties_of_t = decltype(std::tuple_cat(
    std::declval<properties_of_t<Prim>>(),
    std::declval<theory_properties_of_t<Prim, Theory>>()));

namespace detail {

template <class T> struct is_compose : std::false_type {};
template <class O, class... Is> struct is_compose<Compose<O, Is...>> : std::true_type {};

// Central list of library-owned Compute primitives, keyed at
// library-parse time to the EML Rat kind as a canonical representative.
// The theory-independent properties declared in `properties_of`
// (`CommutativeIn`, `InverseOf`, `Involution`) are polymorphic in Rat,
// so any concrete instantiation suffices to audit their structural
// well-formedness. Per-theory audits in `theory/xxx/compute_properties.cuh`
// redundantly validate each theory's own Rat instantiation.
//
// Adding a primitive HERE automatically routes it through:
//   * `is_library_primitive_v`,
//   * the per-primitive static_assert fold below,
//   * the Rust test-coverage manifest
//     (`tests/compute_primitives.rs`, fed via
//     `build.rs::library_primitive_count`).
// Keep all three in sync.
using library_primitives = std::tuple<
    RatAdd_<syntax::eml::Rat>,
    RatSub_<syntax::eml::Rat>,
    RatMul_<syntax::eml::Rat>,
    RatNeg_<syntax::eml::Rat>>;

template <class F, class Tuple> struct tuple_contains_type;
template <class F>
struct tuple_contains_type<F, std::tuple<>> : std::false_type {};
template <class F, class H, class... T>
struct tuple_contains_type<F, std::tuple<H, T...>>
    : std::conditional_t<std::is_same_v<F, H>, std::true_type,
                         tuple_contains_type<F, std::tuple<T...>>> {};

template <class F> struct is_library_primitive
    : tuple_contains_type<F, library_primitives> {};

// Rat primitives are library-owned for every basis-specific Rat kind.
// `library_primitives` still lists one canonical representative of each
// primitive family for the library-property fold and Rust test manifest;
// well-formedness of a theory's concrete Rat instantiations is audited in
// `theory/<basis>/compute_properties.cuh`.
template <class Rat> struct is_library_primitive<RatAdd_<Rat>> : std::true_type {};
template <class Rat> struct is_library_primitive<RatSub_<Rat>> : std::true_type {};
template <class Rat> struct is_library_primitive<RatMul_<Rat>> : std::true_type {};
template <class Rat> struct is_library_primitive<RatNeg_<Rat>> : std::true_type {};

template <class F> inline constexpr bool is_library_primitive_v = is_library_primitive<F>::value;
template <class F> inline constexpr bool is_compose_v           = is_compose<F>::value;

// ---------- Property well-formedness ----------
//
// Compile-time checks that each declared property is structurally
// compatible with the primitive's input_kinds. Runtime semantic
// verification is a CI job.

template <class Prim, class Property> struct property_well_formed;

// CommutativeIn<I, J>: needs |input_kinds| >= max(I, J) + 1, and the
// kinds at I and J must be equal (so swapping is type-valid).
template <class Prim, size_t I, size_t J>
struct property_well_formed<Prim, properties::CommutativeIn<I, J>> {
private:
    using kinds = typename Prim::input_kinds;
    static constexpr size_t n = std::tuple_size_v<kinds>;
public:
    static constexpr bool value = (I < n) && (J < n)
        && std::is_same_v<
            std::tuple_element_t<I, kinds>,
            std::tuple_element_t<J, kinds>>;
};

// IdentityOn<Seed>: output kind must equal the input kind (so Prim's
// identity returns an input-kinded result) and Seed's kind must be in
// input_kinds.
template <class Prim, class Seed>
struct property_well_formed<Prim, properties::IdentityOn<Seed>> {
    static constexpr bool value =
        std::is_same_v<typename Prim::output_kind, typename Seed::kind>;
};

// RightIdentityOn<Seed>: same kind-match requirement as IdentityOn,
// plus the primitive must be binary — one-sided identity has no
// meaning for unary ops. Without the arity check a typo like
// `theory_properties_of<RatNeg> = RightIdentityOn<...>` would pass.
template <class Prim, class Seed>
struct property_well_formed<Prim, properties::RightIdentityOn<Seed>> {
    static constexpr bool value =
        std::is_same_v<typename Prim::output_kind, typename Seed::kind>
        && std::tuple_size_v<typename Prim::input_kinds> == 2;
};

// AbsorberOn<Seed>: similar to identity.
template <class Prim, class Seed>
struct property_well_formed<Prim, properties::AbsorberOn<Seed>> {
    static constexpr bool value =
        std::is_same_v<typename Prim::output_kind, typename Seed::kind>;
};

// InverseOf<Other>: Prim must declare `using inverse_prim = Other` so
// the audit can verify the inverse relationship directly on the primitive
// rather than via tuple-membership in a library_primitives list. This
// makes the audit Rat-polymorphic by construction: any Prim that names
// its own inverse_prim is self-consistent; there is no cross-Rat lookup
// that could silently drift.
namespace detail_inverse_of {
template <class Prim, class Other, class = void>
struct check : std::false_type {};
template <class Prim, class Other>
struct check<Prim, Other, std::void_t<typename Prim::inverse_prim>>
    : std::bool_constant<std::is_same_v<Other, typename Prim::inverse_prim>> {};
}

template <class Prim, class Other>
struct property_well_formed<Prim, properties::InverseOf<Other>>
    : detail_inverse_of::check<Prim, Other> {};

// Involution: input_kinds must be a single kind and equal output_kind.
template <class Prim>
struct property_well_formed<Prim, properties::Involution> {
    static constexpr bool value =
        std::tuple_size_v<typename Prim::input_kinds> == 1
        && std::is_same_v<
            std::tuple_element_t<0, typename Prim::input_kinds>,
            typename Prim::output_kind>;
};

template <class Prim, class PropsTuple> struct all_properties_well_formed;
template <class Prim>
struct all_properties_well_formed<Prim, std::tuple<>> : std::true_type {};
template <class Prim, class P, class... Rest>
struct all_properties_well_formed<Prim, std::tuple<P, Rest...>>
    : std::bool_constant<
        property_well_formed<Prim, P>::value
        && all_properties_well_formed<Prim, std::tuple<Rest...>>::value> {};

}  // namespace detail

// Compile-time audit: every declared property (library + theory
// extensions) must be structurally well-formed against the primitive's
// declared input_kinds / output_kind. Exhaustive runtime verification
// is a separate CI job.
//
// Emits `rewrite::errors::ComputePrimitiveMalformed<Prim, Property>` as
// the `diagnostic` when a property fails — the caller's
// `static_assert(is_same_v<diagnostic, void>)` then names the first
// offending (Prim, Property) pair in the compile trace.
namespace detail {

template <class Prim, class PropsTuple>
struct first_malformed_property { using type = void; };

template <class Prim>
struct first_malformed_property<Prim, std::tuple<>> { using type = void; };

template <class Prim, class P, class... Rest>
struct first_malformed_property<Prim, std::tuple<P, Rest...>> {
    using type = std::conditional_t<
        property_well_formed<Prim, P>::value,
        typename first_malformed_property<Prim, std::tuple<Rest...>>::type,
        rewrite::errors::ComputePrimitiveMalformed<Prim, P>>;
};

}  // namespace detail

template <class Prim, class Theory>
struct ComputePrimitiveConsistent {
    static constexpr bool value =
        detail::all_properties_well_formed<Prim, all_properties_of_t<Prim, Theory>>::value;
    using diagnostic = typename detail::first_malformed_property<
        Prim, all_properties_of_t<Prim, Theory>>::type;
};

template <class Prim, class Theory>
inline constexpr bool ComputePrimitiveConsistent_v =
    ComputePrimitiveConsistent<Prim, Theory>::value;

// Library-owned primitives: audit their *library-declared* properties.
// Theory-specific properties are audited in theory/common/standard_audits.cuh
// after the theory's `theory_properties_of` specializations land.
//
// The fold iterates `library_primitives` so adding a primitive to
// that tuple automatically enrolls it in the audit — no need to
// remember to copy a static_assert line. A primitive that forgets to
// declare any properties passes the fold (empty-tuple is well-formed);
// the Rust test-coverage manifest in `tests/compute_primitives.rs`
// complements this by requiring a semantic test per primitive name.
namespace detail {

template <class Tuple> struct all_library_props_well_formed;
template <>
struct all_library_props_well_formed<std::tuple<>> : std::true_type {};
template <class H, class... T>
struct all_library_props_well_formed<std::tuple<H, T...>>
    : std::bool_constant<
        all_properties_well_formed<H, properties_of_t<H>>::value
        && all_library_props_well_formed<std::tuple<T...>>::value> {};

}  // namespace detail

static_assert(detail::all_library_props_well_formed<detail::library_primitives>::value,
              "Some library-declared property on a primitive in "
              "`detail::library_primitives` is not well-formed. Check "
              "properties_of<Prim> against input_kinds / output_kind.");

}  // namespace rewrite::computes
