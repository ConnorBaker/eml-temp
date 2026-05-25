#pragma once

// rewrite::fp_action  — fingerprint-level action algebra.
//
// Parallel to `rewrite/action.cuh`. Where `action::Return<E>` /
// `action::Normalize<E>` describe what value to write into the
// per-thread pool when a rule fires, `fp_action::FpReturn<E>` /
// `fp_action::FpNormalize<E>` describe what `FpSlot` value to
// produce instead.
//
// **Status: schema locked (2026-05-24); rule reification +
// codegen pending.** The §5 audits in
// `docs/research/register_only_kernels.md` were completed on
// 2026-05-24 against the checked-in rule set:
//
//   * Audit 1 (no peek-3 chains): PASS — every rule in
//     `theory/common/standard_rules.cuh` is peek-1 or peek-2;
//     the slot's `(disc, left_disc, right_disc, rat_value,
//     left_fp_*, right_fp_*)` covers the corpus.
//   * Audit 2 (plan flatten): PASS — `rewrite::plan::derive`
//     produces straight-line plans without runtime branching.
//   * Audit 3 (basis vocabulary): PASS — every registered basis
//     uses only Exp/Ln/Recip/Add/Sub/Mul/Rat/Var/Undef/NegInf/
//     PosInf.
//
// The schema below is therefore the final shape for Move 1's
// pilot kernel and Move 2's search kernel. The next concrete
// steps are Phase A (rule reification into
// `theory/common/standard_fp_rules.cuh`) and Phase B (codegen
// extension in `build.rs` to emit `fp_combine` per basis).
// Phase C is the equivalence harness + ncu measurement that
// gates retiring the `pilot-fingerprint-only` feature flag.
// See `docs/research/register_only_kernels.md` §6 for the full
// 3-phase plan.

#include <cstdint>

#include "expr.cuh"

namespace rewrite::fp_action {

// ---------- FpSlot ----------
//
// Per-stack-entry record carrying the structural fingerprint of a
// subtree plus enough peek-1 / peek-2 structural information to
// drive the canonicalization rules without materializing a pool.
//
// Sized to be register-residency-friendly. With 16-entry stack
// (`MAX_LEAVES` bound from `rewrite_kernel_config.cuh`):
//
//   16 × sizeof(FpSlot) = 16 × 56 B = 896 B  →  ~224 32-bit regs
//
// Register-resident only if every `stack[sp]` access site is
// statically resolvable. NVCC's threshold for promoting small
// fixed-size arrays through dynamic indexing is implementation-
// defined; the fallback is to expand `stack[0..15]` into 16 named
// locals (`s0, s1, …`) with `switch (sp)` dispatch.
//
// Schema rationale (see `docs/research/register_only_kernels.md`
// Move 1 § "Design" and § "Open audit"):
//   - `disc` covers all peek-0 patterns.
//   - `left_disc` / `right_disc` cover all peek-1 patterns —
//     `Shape<Op, Var<i>, Exactly<...>>`, `Shape<Op, ..., RatVar<j>>`,
//     etc.
//   - `left_fp_*` / `right_fp_*` cover all peek-1 rewrites where the
//     RHS references a child subtree (`act::Ref<N>` over a child
//     position).
//   - Two-level rules (`SubXSubZeroY`, `SubZeroSubZeroX`, etc.)
//     match on `(disc, left_disc, right_disc)` of a slot whose
//     right child already had its own peek-1 captured: i.e., when
//     the slot was constructed, *its* right_disc was filled with
//     the grandchild's disc. So peek-2 is achievable via the
//     existing schema as long as the §5 audit confirms no rule
//     chain requires peek-3.
//   - `rat_value` carries the runtime Rat literal so that
//     `IsRatNegative` / `IsRatPositive` / `IsRatZero` / `IsRatOne`
//     /`-1` predicates can fire without re-reading from any pool.
struct FpSlot {
    uint8_t  disc;           // own discriminator
    uint8_t  left_disc;      // child[0] disc; 0xff if not binary/unary
    uint8_t  right_disc;     // child[1] disc; 0xff if not binary
    int8_t   rat_value;      // populated only when disc == Rat; else any

    uint64_t fp_lo;          // own structural fingerprint, low channel
    uint64_t fp_hi;          // own structural fingerprint, high channel

    // Child fingerprints — required for rewrites like
    //   Sub(x, Sub(0, y)) → Add(x, y)
    // where the RHS Add references the grandchild `y`. We don't
    // track grandchild discs (that would be peek-2 of a peek-1
    // slot, i.e. peek-3 overall, which is verboten under §5 audit
    // 1). We do track grandchild fingerprints because the rewrite
    // result's fingerprint can be computed inline from
    // (Op_disc, left_fp, right_fp) via the standard FNV-1a step.
    uint64_t left_fp_lo, left_fp_hi;
    uint64_t right_fp_lo, right_fp_hi;
};

inline constexpr uint8_t FP_SLOT_NONE = 0xff;  // sentinel for absent child disc

// ---------- Action wrappers ----------
//
// Mirror of `action::Return` / `action::Normalize`. Carry the
// rewrite-time RHS in the same `expr::` AST as the pool-based
// path. The codegen consumes the RHS in two parallel modes:
//
//   1. `action::Return<E>` / `action::Normalize<E>` → emit pool-
//      level intern calls (existing path in `interpret_runtime.cuh`).
//   2. `fp_action::FpReturn<E>` / `fp_action::FpNormalize<E>` →
//      emit fingerprint-level `FpSlot` construction.
//
// The two paths share the same `expr::*` algebra; only the
// interpreter differs. A `Rule<Match, action::Return<E>, Tag>`
// will gain a sibling `FpRule<Match, fp_action::FpReturn<E>, Tag>`
// once the codegen lands.
//
// `FpNormalize` means "re-enter the simplifier on this result" —
// in the fp-only path, "the simplifier" is the inline cascade of
// `FpRule` pattern matches over the constructed slot, not the
// hylo trampoline. The semantics are equivalent: if a fresh slot
// matches another rule's LHS, that rule fires. `FpReturn` means
// "this is final" — skip further matching.

template <class E> struct FpReturn    {};
template <class E> struct FpNormalize {};

namespace detail {

template <class T> struct is_fp_return    : std::false_type {};
template <class E> struct is_fp_return<FpReturn<E>> : std::true_type {};

template <class T> struct is_fp_normalize : std::false_type {};
template <class E> struct is_fp_normalize<FpNormalize<E>> : std::true_type {};

template <class T> inline constexpr bool is_fp_return_v    = is_fp_return<T>::value;
template <class T> inline constexpr bool is_fp_normalize_v = is_fp_normalize<T>::value;

template <class A> struct inner_of;
template <class E> struct inner_of<FpReturn<E>>    { using type = E; };
template <class E> struct inner_of<FpNormalize<E>> { using type = E; };
template <class A> using inner_of_t = typename inner_of<A>::type;

}  // namespace detail

// ---------- FpRule (forward-declared) ----------
//
// A fingerprint-level rule: same `Match` as the pool-based rule,
// same `Meta` tag (so per-rule fidelity classifications carry
// through), but the action is an `FpReturn<E>` / `FpNormalize<E>`
// instead of an `action::Return<E>` / `action::Normalize<E>`.
//
// Phase A reification pattern (see `register_only_kernels.md` §6):
// for every `using XYZ = rewrite::Rule<M, act::Return<...>, Tag>;`
// in `theory/common/standard_rules.cuh`, add a parallel
// `using FpXYZ = fp_action::FpRule<M, FpReturn<...>, Tag>;` in
// `theory/common/standard_fp_rules.cuh`. The `Match` type is
// shared verbatim — the Match AST in `rewrite::match` does not
// touch pool indices, only `(disc, child_disc, rat_value)`-style
// runtime queries. Only the action interpreter changes.
template <class Match, class FpAction, class Meta>
struct FpRule;

// ---------- FpInterpretForRuntime (forward-declared) ----------
//
// Mirror of `rewrite::InterpretForRuntime`. Where the pool-based
// interpreter takes `(state_t*, child_exprs_t<Ks...>&)` and
// produces a pool-index `decision_t`, the fingerprint-level
// interpreter takes `(FpSlot* operand_slots, FpSlot* out)` and
// produces a new `FpSlot` written into `*out`. Operand slots are
// the captured stack[sp-arity..sp] entries — already carrying
// their own discs and child fingerprints, which is what makes
// peek-2 LHS patterns satisfiable without a third schema tier.
//
// Phase A implementation note: the interpreter's job is to (a)
// compile-time-evaluate `MatchAppliesAt<M, Op, Ks...>` against the
// outer op + operand kinds (same as the pool path), (b)
// runtime-evaluate `Satisfies<N, IsRat>`-style predicates by
// reading `operand_slots[N].rat_value` / `.disc`, (c) on fire,
// build the result `FpSlot` from the `FpAction` AST by inlining
// the FNV-1a fold over (outer disc, child fps[, sorted-on-
// commutative]). The TerminalEmit case is the unconditional
// FNV-1a fold of `(disc, left_fp, right_fp)` with the commutative
// sort guard.
//
// Lives in `rewrite/fp_interpret_runtime.cuh` (not yet authored).
// Phase B's codegen emits one specialization per (Basis, Op) pair
// alongside the existing pool combine.
template <class Theory, class Program, class Op, class... ChildKinds>
struct FpInterpretForRuntime;

}  // namespace rewrite::fp_action
