#pragma once

// Pilot kernel: same bytecode-driven rewrite as search_kernel_rewrite_*,
// but instead of matching against a single target, emits a 128-bit
// structural hash of the thread's final canonical form (packed as
// two u64 buffers — lo and hi — plus a validity byte). Host-side
// dedup produces |R(K)| — the count of distinct canonical forms
// reachable by a tree of the requested arity/leaf count under the
// current canonicalization theory.
//
// Output has three parallel buffers:
//   * `fingerprints_lo_out[global_id]` — low 64 bits of the 128-bit
//                                        structural hash.
//   * `fingerprints_hi_out[global_id]` — high 64 bits.
//   * `valid_out[global_id]`           — 1 if the hash is meaningful,
//                                        0 if the thread produced Undef
//                                        or overflowed its pool.
// The separate validity byte replaces a magic-sentinel scheme where
// fp == 0 meant "invalid" — that scheme silently dropped any form
// whose hash happened to be 0 (probability 2⁻⁶⁴ per form). With the
// explicit valid byte, every unique hash is kept regardless of value.

#include "backend/gpu/basis_traits.cuh"
#include "rewrite_kernel_config.cuh"
#include "syntax/kind_traits.cuh"

namespace backend::gpu {

// Dual-channel 128-bit FNV-1a. Two independent hashes computed with
// different init/prime pairs produce an effective 128-bit
// fingerprint when concatenated. Collision probability at N forms
// is ~N² / 2¹²⁹ — at K=19 with 10⁹ forms that's ~1.5 × 10⁻²¹
// (at K=21 with 10¹⁰ forms, ~1.5 × 10⁻¹⁹), vs ~2.7% for single
// 64-bit FNV at 10⁹ forms.
//
// Deterministic across threads — the whole point is that two
// threads producing the same canonical form must produce the same
// fingerprint.

__forceinline__ __device__ uint64_t fnv1a_lo_init() {
    return 0xcbf29ce484222325ULL;
}
__forceinline__ __device__ uint64_t fnv1a_lo_step(uint64_t h, uint64_t x) {
    h ^= x;
    h *= 0x100000001b3ULL;
    return h;
}

// Second channel: different init constant (cube root of 5 truncated)
// and a distinct odd prime. Independent enough from channel 1 that
// their product should distribute as ~uniform over 2¹²⁸.
__forceinline__ __device__ uint64_t fnv1a_hi_init() {
    return 0x176646e000000000ULL ^ 0x9e3779b97f4a7c15ULL;
}
__forceinline__ __device__ uint64_t fnv1a_hi_step(uint64_t h, uint64_t x) {
    h ^= x;
    h *= 0xc6bc279692b5c323ULL;  // different odd large prime
    return h;
}

struct Fp128 {
    uint64_t lo;
    uint64_t hi;
};

template <class Traits, class = void>
struct HasContiguousHashKinds : std::false_type {};

template <class Traits>
struct HasContiguousHashKinds<Traits, std::void_t<
    decltype(Traits::hash_kinds_contiguous),
    decltype(Traits::hash_first_value_disc),
    decltype(Traits::hash_last_value_disc),
    decltype(Traits::hash_first_unary_disc),
    decltype(Traits::hash_last_unary_disc),
    decltype(Traits::hash_first_commutative_disc)>>
    : std::bool_constant<Traits::hash_kinds_contiguous> {};

template <class Tag>
struct PoolHashKindTable {
    using Traits = BasisTraits<Tag>;
    using Generic = syntax::RuntimeKindTable<typename Traits::kinds>;

    static constexpr bool use_contiguous =
        HasContiguousHashKinds<Traits>::value;

    [[nodiscard]] static constexpr bool shape_matches_generic() {
        if constexpr (!use_contiguous) {
            return true;
        } else {
            for (uint8_t d = 0; d < Generic::count; d++) {
                const uint8_t fast_arity =
                    d < Traits::hash_first_unary_disc
                        ? 0
                        : (d <= Traits::hash_last_unary_disc ? 1 : 2);
                const bool fast_value =
                    d >= Traits::hash_first_value_disc &&
                    d <= Traits::hash_last_value_disc;
                const bool fast_commutative =
                    d >= Traits::hash_first_commutative_disc;
                if (fast_arity != Generic::arity(d) ||
                    fast_value != Generic::is_value(d) ||
                    fast_commutative != Generic::is_commutative(d)) {
                    return false;
                }
            }
            return true;
        }
    }

    static_assert(shape_matches_generic(),
                  "Basis hash fast path does not match the Kinds tuple");

    [[nodiscard]] __forceinline__ __host__ __device__
    static constexpr uint8_t arity(uint8_t disc) {
        if constexpr (use_contiguous) {
            return disc < Traits::hash_first_unary_disc
                ? 0
                : (disc <= Traits::hash_last_unary_disc ? 1 : 2);
        } else {
            return Generic::arity(disc);
        }
    }

    [[nodiscard]] __forceinline__ __host__ __device__
    static constexpr bool is_value(uint8_t disc) {
        if constexpr (use_contiguous) {
            return disc >= Traits::hash_first_value_disc &&
                   disc <= Traits::hash_last_value_disc;
        } else {
            return Generic::is_value(disc);
        }
    }

    [[nodiscard]] __forceinline__ __host__ __device__
    static constexpr bool is_commutative(uint8_t disc) {
        if constexpr (use_contiguous) {
            return disc >= Traits::hash_first_commutative_disc;
        } else {
            return Generic::is_commutative(disc);
        }
    }
};

// Scheme A (64-bit fingerprint) — see
// `docs/research/smaller_fingerprints.md` §2A. When this kernel TU is
// compiled with `-DSCHEME_A` (via the `scheme-a` cargo feature and
// `build.rs`), the kernel emits only the low FNV-1a channel and the
// recheck path in `src/scheme_a/` picks up rare collisions on the host.
// The hi channel struct and helpers stay in the header so downstream
// tests that want to compare both paths in one test binary can reach
// in via `fnv1a_hi_*`.
#ifdef SCHEME_A
using Fp64 = uint64_t;
#endif

// Structural 128-bit hash of `root`'s subtree. Walks the pool in
// index order: every node's children (by pool index) were interned
// earlier, so h[c1] / h[c2] are already populated by the time we
// hit a compound node. Discriminator layout is derived from the
// basis's `BasisTraits<Tag>::kinds` tuple rather than duplicated here.
//
// Commutative operators sort their child hashes
// before folding so two threads that reach the same canonical form
// via different intern orders produce the same fingerprint. Without
// this sort, intern_binary's pool-idx-based tie-break (see
// kinds.cuh commutative_needs_swap) leaks pool-layout order into
// the fingerprint: identical structural forms interned via distinct
// trajectories — e.g. Add(Exp(Var0), Exp(Var1)) reached by first
// interning Var0 vs first interning Var1 — would hash differently.
// The sort is over the full 128-bit child hash treated as a pair
// (hi, lo); equal hashes are equal forms and order is irrelevant.
//
// Memory: Fp128 is 16 bytes, h[POOL_SIZE] = 2 KiB per thread.
// Spills to local memory.
template <class Tag>
__device__ Fp128 pool_subtree_hash(const node_of_t<Tag>* pool,
                                    uint8_t pool_size,
                                    expr_of_t<Tag> root) {
    using KindTable = PoolHashKindTable<Tag>;

    Fp128 h[POOL_SIZE];
    for (uint8_t i = 0; i < pool_size; i++) {
        node_of_t<Tag> n = pool[i];
        uint8_t d = n.disc();
        uint64_t lo = fnv1a_lo_step(fnv1a_lo_init(), static_cast<uint64_t>(d));
        uint64_t hi = fnv1a_hi_step(fnv1a_hi_init(), static_cast<uint64_t>(d));

        const uint8_t arity = KindTable::arity(d);
        if (KindTable::is_value(d)) {
            int8_t v = n.rat();
            uint64_t vext = static_cast<uint64_t>(static_cast<int64_t>(v));
            lo = fnv1a_lo_step(lo, vext);
            hi = fnv1a_hi_step(hi, vext);
        } else if (arity == 0) {
            // Nullary: disc alone identifies the kind uniquely.
        } else if (arity == 1) {
            lo = fnv1a_lo_step(lo, h[n.c1()].lo);
            hi = fnv1a_hi_step(hi, h[n.c1()].hi);
        } else {
            uint64_t a_lo = h[n.c1()].lo, a_hi = h[n.c1()].hi;
            uint64_t b_lo = h[n.c2()].lo, b_hi = h[n.c2()].hi;
            if (KindTable::is_commutative(d)) {
                // Commutative: sort children lexicographically by
                // (hi, lo). Deterministic across intern orders.
                bool swap = (a_hi > b_hi) || (a_hi == b_hi && a_lo > b_lo);
                if (swap) {
                    uint64_t t;
                    t = a_lo; a_lo = b_lo; b_lo = t;
                    t = a_hi; a_hi = b_hi; b_hi = t;
                }
            }
            lo = fnv1a_lo_step(lo, a_lo);
            lo = fnv1a_lo_step(lo, b_lo);
            hi = fnv1a_hi_step(hi, a_hi);
            hi = fnv1a_hi_step(hi, b_hi);
        }
        h[i].lo = lo;
        h[i].hi = hi;
    }
    return h[root.idx()];
}

// ---------- Scheme A: single-channel 64-bit variant ----------
//
// `pool_subtree_hash_fp64` is bit-for-bit identical to the 128-bit
// version above EXCEPT that only the `lo` channel is computed and
// emitted. Commutative child sorting still runs — but over a u64 key
// rather than a (hi, lo) pair — so two threads reaching the same
// canonical form via different intern orders produce the same
// fingerprint. Per `docs/research/smaller_fingerprints.md` §2A the
// single-channel FNV's top-8-bit avalanche was measured indistinguishable
// from the dual-channel at K=17 (max/min=1.011), so the commutative
// sort stays sound at 64 bits.
//
// Memory: h[POOL_SIZE] = 1 KiB per thread (was 2 KiB) — the primary
// kernel-side win of Scheme A beyond the host-side dedup speedups.
#ifdef SCHEME_A
template <class Tag>
__device__ Fp64 pool_subtree_hash_fp64(const node_of_t<Tag>* pool,
                                        uint8_t pool_size,
                                        expr_of_t<Tag> root) {
    using KindTable = PoolHashKindTable<Tag>;

    Fp64 h[POOL_SIZE];
    for (uint8_t i = 0; i < pool_size; i++) {
        node_of_t<Tag> n = pool[i];
        uint8_t d = n.disc();
        uint64_t hash = fnv1a_lo_step(fnv1a_lo_init(), static_cast<uint64_t>(d));

        const uint8_t arity = KindTable::arity(d);
        if (KindTable::is_value(d)) {
            int8_t v = n.rat();
            uint64_t vext = static_cast<uint64_t>(static_cast<int64_t>(v));
            hash = fnv1a_lo_step(hash, vext);
        } else if (arity == 0) {
            // Nullary: disc alone identifies the kind uniquely.
        } else if (arity == 1) {
            hash = fnv1a_lo_step(hash, h[n.c1()]);
        } else {
            uint64_t a = h[n.c1()];
            uint64_t b = h[n.c2()];
            if (KindTable::is_commutative(d)) {
                // Commutative: sort by the u64 hash. Single compare
                // replaces the 128-bit (hi, lo) tuple compare.
                if (a > b) { uint64_t t = a; a = b; b = t; }
            }
            hash = fnv1a_lo_step(hash, a);
            hash = fnv1a_lo_step(hash, b);
        }
        h[i] = hash;
    }
    return h[root.idx()];
}
#endif  // SCHEME_A

}  // namespace backend::gpu

// Fingerprint kernel: same structure as search_kernel_batched_impl,
// but writes a 128-bit fingerprint (u64 lo + u64 hi) and a validity
// byte per thread instead of tagging "hit" vs. "miss". Signature
// must stay in sync with the Rust launcher in launch_pilot.rs — in
// particular, MAX_LEAVES leaves per bytecode and MAX_LEAVES
// per-thread stack.
template <class Basis, uint32_t TARGET_VARS>
__device__ void pilot_fingerprint_kernel_impl(
    const uint8_t* __restrict__ all_bytecodes,
    uint32_t       num_instrs,
    uint32_t       num_leaves,
    uint32_t       num_shapes,
    uint64_t       assignments_per_shape,
    uint64_t*      fingerprints_lo_out,
    uint64_t*      fingerprints_hi_out,
    uint8_t*       valid_out,
    uint32_t*      overflow_count
) {
    using Runtime = typename Basis::runtime;
    using State = typename Runtime::state_type;
    using Expr  = typename Runtime::expr_type;
    constexpr uint32_t NUM_TYPES = Basis::template num_leaf_types<TARGET_VARS>();

    uint64_t global_id = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    uint64_t shape_idx, assign_id;
    if constexpr (NUM_TYPES == 4) {
        uint32_t shift = 2 * num_leaves;
        shape_idx = global_id >> shift;
        assign_id = global_id & ((uint64_t{1} << shift) - 1);
    } else {
        shape_idx = global_id / assignments_per_shape;
        assign_id = global_id % assignments_per_shape;
    }

    uint64_t total_trees = static_cast<uint64_t>(num_shapes) * assignments_per_shape;
    if (global_id >= total_trees) return;

    const uint8_t* bytecode = &all_bytecodes[shape_idx * num_instrs];

    State state;
    Runtime::init(&state);

    uint8_t leaf_types[MAX_LEAVES];
    uint64_t tmp = assign_id;
    for (uint32_t i = num_leaves; i-- > 0; ) {
        leaf_types[i] = tmp % NUM_TYPES;
        tmp /= NUM_TYPES;
    }

    Expr type_nodes[NUM_TYPES];
    for (uint32_t t = 0; t < NUM_TYPES; t++)
        type_nodes[t] = Basis::leaf_expr(&state, Basis::template leaf_at<TARGET_VARS>(t));

    Expr stack[MAX_LEAVES];
    int sp = 0;

    constexpr int K_ARITY = Basis::ARITY;
    for (uint32_t i = 0; i < num_instrs; i++) {
        uint8_t op = __ldg(&bytecode[i]);
        if (op < 128) {
            stack[sp++] = type_nodes[leaf_types[op]];
        } else {
            Expr children[K_ARITY];
            #pragma unroll
            for (int k = K_ARITY - 1; k >= 0; k--) children[k] = stack[--sp];
            Expr result = Basis::combine(&state, children);
            stack[sp++] = result;
            if (Runtime::is_undef(result)) [[unlikely]] { stack[0] = Runtime::undef_expr(); break; }
        }
    }

    if (Runtime::overflowed(state)) [[unlikely]] {
        atomicAdd(overflow_count, 1);
        fingerprints_lo_out[global_id] = 0;
        fingerprints_hi_out[global_id] = 0;
        valid_out[global_id] = 0;
        return;
    }

    Expr root = stack[0];
    if (Runtime::is_undef(root)) {
        fingerprints_lo_out[global_id] = 0;
        fingerprints_hi_out[global_id] = 0;
        valid_out[global_id] = 0;
        return;
    }

    backend::gpu::Fp128 fp =
        backend::gpu::pool_subtree_hash<typename Basis::tag>(
            state.pool, state.pool_size, root);
    fingerprints_lo_out[global_id] = fp.lo;
    fingerprints_hi_out[global_id] = fp.hi;
    valid_out[global_id] = 1;
}
