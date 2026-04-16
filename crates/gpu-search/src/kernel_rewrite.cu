/**
 * Term-rewriting search kernel for EML trees.
 *
 * Each thread evaluates one tree by structural rewriting with eager
 * normalization (a per-thread interned expression pool). The result is
 * compared against a target expression by node ID equality.
 *
 * DESIGN PRINCIPLES:
 *
 * 1. Values are partitioned into three KINDS:
 *      Finite:   VAR, RAT, EXP, LN, SUB, ADD, MUL, RECIP
 *      Infinite: NEGINF, POSINF
 *      Error:    UNDEF
 *    Every operation dispatches on kind first, then on tag within the
 *    finite case. This makes it impossible to forget Undef or infinity
 *    handling — they're always the first thing checked.
 *
 * 2. Interning guarantees structural equality = ID equality. Every node
 *    is created through an intern function that deduplicates. Two
 *    expressions with the same structure always get the same pool ID.
 *
 * 3. Overflow is observable. If any thread exhausts its pool or intern
 *    tables, it sets an overflow flag, stops producing hits, and
 *    increments a global atomic counter. The host reads this and errors.
 *    Once overflow is set, no intern table is written to (prevents
 *    poisoning cached lookups).
 *
 * 4. Convention: State* s is always the first parameter.
 *
 * FAT IDs:
 *
 *   Every sym_* function returns a "fat ID" (uint16_t): the tag in the
 *   high byte and the pool index in the low byte. This lets callers
 *   extract the tag without a pool read — the most frequent operation
 *   in tag dispatch. Children still require pool reads (nc1/nc2), but
 *   direct argument tag checks are free register operations.
 *
 *   Savings: ~4 eliminated pool reads per EML application (the ntag
 *   calls at the top of sym_exp, sym_ln, and sym_sub for their direct
 *   arguments). With 8 EML ops at K=17, that's ~32 fewer scattered
 *   local memory accesses per thread.
 *
 * TERMINATION AND RECURSION BOUNDS:
 *
 * The normalization functions (sym_mul, sym_sub, sym_add, sym_recip) are
 * mutually recursive. Termination is guaranteed by the following argument:
 *
 *   Pool IDs are assigned by alloc() in strictly increasing order. Every
 *   node's children (stored in c1/c2) have lower IDs than the node itself.
 *   Every recursive call in the sym_* functions operates on children of
 *   existing pool nodes — never on newly allocated nodes. Specifically:
 *
 *   - sym_recip(MUL(a,b)): recurses on nc1(x), nc2(x) — children of x.
 *   - sym_mul(RAT(-1), b): calls sym_sub(0, b) — original argument.
 *   - sym_sub(0, LN(c)): calls sym_recip(nc1(b)) — child of b.
 *   - sym_sub(SUB, SUB): calls sym_sub(nc2(b), nc2(a)) — children.
 *   - sym_sub(LN, LN): calls sym_recip(nc1(b)) — child of b.
 *   - sym_add(LN, LN): calls sym_mul(nc1(a), nc1(b)) — children.
 *
 *   The indirect chain sym_recip → sym_mul → sym_sub → sym_recip can
 *   only reach sym_recip again via sym_sub(0, LN(c)) where c is a child
 *   of a node returned by a previous sym_recip. The only way sym_recip
 *   returns a LN node is when its input is RECIP(LN(c)), unwrapping to
 *   LN(c). The subsequent sym_recip(c) then has pool_id(c) strictly less
 *   than pool_id(RECIP(LN(c))). Therefore every chain of sym_recip calls
 *   operates on strictly decreasing pool IDs.
 *
 *   Since pool IDs are non-negative integers, the recursion terminates.
 *
 * STACK DEPTH BOUND:
 *
 *   Between consecutive sym_recip calls in a recursive chain, at most 2
 *   intermediate frames are added (sym_mul + sym_sub). So the maximum
 *   stack depth is bounded by:
 *
 *     max_stack_frames <= 3 * pool_id_of_initial_arg <= 3 * POOL_SIZE
 *
 *   The host sets cudaLimitStackSize accordingly (see launch_rewrite.rs).
 *   This bound is very conservative — actual recursion depth depends on
 *   the depth of the expression tree in the pool, not its size.
 *
 * CONSTANT SIZING:
 *
 *   POOL_SIZE: No closed-form bound from K exists due to interning
 *     (deduplication makes the number of allocated nodes input-dependent).
 *     Fixed allocation: 3 (Undef, Rat(0), Rat(1)) + MAX_VARS + 2
 *     (infinities) = 7 nodes. Per EML application: up to ~6 nodes in the
 *     worst case (normalization cascade through sym_sub LN/LN case).
 *     Empirically: POOL_SIZE=64 suffices through K=17, overflows at K=19;
 *     POOL_SIZE=128 covers K=21 with headroom.
 *
 *   INTERN_CAP: Bounded above by POOL_SIZE (can't have more nodes of one
 *     tag than total pool entries). Distribution across tags is
 *     input-dependent; no tighter analytical bound exists.
 *
 *   NONE: Must satisfy POOL_SIZE < NONE. Used as sentinel for "not yet
 *     allocated" in var_id, id_neginf, id_posinf.
 *
 *   RAT_CAP: Pre-seeded with {0, 1}. New rationals arise from
 *     rat_arith (int8_t * int8_t, etc.). With only 0/1 as leaf rationals,
 *     arithmetic produces at most {-1, 0, 1, 2} in practice.
 *
 *   MAX_VARS: 2 (x, y). Binary targets use both; unary targets use 1.
 *
 *   MAX_LEAVES: Determines array sizes for leaf_types[] and stack[].
 *     A tree with K nodes has (K+1)/2 leaves. MAX_LEAVES=16 supports
 *     K up to 2*16-1 = 31.
 *
 * BATCHED LAUNCH:
 *
 *   The batched kernel processes ALL shapes for a given K in a single
 *   kernel launch. Each thread is assigned to a (shape, assignment) pair
 *   via:  shape = global_thread_id / assignments_per_shape
 *         assign = global_thread_id % assignments_per_shape
 *
 *   All bytecodes are packed contiguously: shape i's bytecode starts at
 *   offset i * num_instrs. This eliminates:
 *   - Per-shape kernel launch overhead (1430 launches → 1 for K=17)
 *   - Partial-wave tail effect (50% idle time on the last wave)
 *   - Counter reset and hit readback per shape
 */

#include <cstdint>

// --- Constants ---

static constexpr int     MAX_HITS   = 1048576;
static constexpr int     POOL_SIZE  = 128;
static constexpr int     MAX_VARS   = 2;

// --- Node tags ---

enum class Tag : uint8_t {
    VAR,
    RAT,
    EXP,
    LN,
    SUB,
    ADD,
    MUL,
    RECIP,
    NEGINF,
    POSINF,
    UNDEF,
};

[[nodiscard]] __attribute__((const)) __device__ bool is_finite(Tag tag) {
    return tag != Tag::NEGINF && tag != Tag::POSINF && tag != Tag::UNDEF;
}
[[nodiscard]] __attribute__((const)) __device__ bool is_undef(Tag tag) { return tag == Tag::UNDEF; }

// --- Fat ID: tag in high byte, pool index in low byte ---
//
// Eliminates pool reads for tag dispatch on function arguments.
// Children still accessed via nc1/nc2 + pool_to_fat.

using FatID = uint16_t;

[[nodiscard]] __attribute__((const)) __device__ constexpr FatID make_fat(Tag tag, uint8_t idx) {
    return (static_cast<uint16_t>(static_cast<uint8_t>(tag)) << 8) | idx;
}
[[nodiscard]] __attribute__((const)) __device__ constexpr Tag fat_tag(FatID x) {
    return static_cast<Tag>(x >> 8);
}
[[nodiscard]] __attribute__((const)) __device__ constexpr uint8_t fat_idx(FatID x) {
    return static_cast<uint8_t>(x & 0xFF);
}

static constexpr uint8_t ID_UNDEF    = 0;
static constexpr uint8_t ID_RAT_ZERO = 1;
static constexpr uint8_t ID_RAT_ONE  = 2;

static constexpr FatID FAT_UNDEF    = (static_cast<uint16_t>(static_cast<uint8_t>(Tag::UNDEF)) << 8) | 0;
static constexpr FatID FAT_RAT_ZERO = (static_cast<uint16_t>(static_cast<uint8_t>(Tag::RAT)) << 8) | 1;
static constexpr FatID FAT_RAT_ONE  = (static_cast<uint16_t>(static_cast<uint8_t>(Tag::RAT)) << 8) | 2;

// --- Node layout ---
//
// Node is exactly 4 bytes. All pool reads use load_node() which reads the
// entire Node as a single uint32_t (ld.local.u32), then extracts fields via
// shifts and masks. This replaces 3-4 separate byte loads (ld.local.u8) that
// the compiler generates for individual field accesses, improving local memory
// sector utilization from 1/32 to 4/32 bytes per transaction.

struct Node {
    Tag     tag;
    int8_t  c1;
    uint8_t c2;
    uint8_t _pad;
};

static_assert(sizeof(Node) == 4, "Node must be exactly 4 bytes for packed uint32_t loads");

// Packed node: a Node loaded as a single uint32_t register.
// Layout (little-endian): tag[7:0] | c1[15:8] | c2[23:16] | pad[31:24]
using PNode = uint32_t;

// Extract fields from a packed node (all register ops, no memory access).
[[nodiscard]] __attribute__((const)) __device__ Tag     pn_tag(PNode n) { return static_cast<Tag>(n & 0xFF); }
[[nodiscard]] __attribute__((const)) __device__ uint8_t pn_c1(PNode n)  { return static_cast<uint8_t>((n >> 8) & 0xFF); }
[[nodiscard]] __attribute__((const)) __device__ uint8_t pn_c2(PNode n)  { return static_cast<uint8_t>((n >> 16) & 0xFF); }
[[nodiscard]] __attribute__((const)) __device__ int8_t  pn_rat(PNode n) { return static_cast<int8_t>((n >> 8) & 0xFF); }

// Construct a FatID from a packed node (register-only, no memory access).
[[nodiscard]] __attribute__((const)) __device__ FatID pn_to_fat(PNode n, uint8_t idx) {
    return make_fat(pn_tag(n), idx);
}

// --- Per-thread state ---
//
// The pool IS the intern table. Deduplication scans pool[0..pool_size] with
// packed uint32_t comparisons instead of using 6 separate intern table structs.
// This eliminates ~486B of intern tables + ~21B of cached indices, cutting the
// State struct from ~1018B to ~514B (50% reduction in L1 cache pressure).

struct State {
    Node    pool[POOL_SIZE];
    uint8_t pool_size;
    bool    overflow;
};

// --- Packed node load/store (requires State, defined after State struct) ---

// Load a pool entry as a single 32-bit word (1 ld.local.u32 instead of 3-4 ld.local.u8).
[[nodiscard]] __device__ PNode load_node(const State& s, uint8_t idx) {
    return *reinterpret_cast<const uint32_t*>(&s.pool[idx]);
}

// Pack (tag, c1, c2) into a uint32_t for storage or comparison.
[[nodiscard]] __attribute__((const)) __device__ PNode pack_node(Tag tag, int8_t c1, uint8_t c2) {
    return static_cast<uint32_t>(static_cast<uint8_t>(tag)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8) |
           (static_cast<uint32_t>(c2) << 16);
}

// Write a pool entry as a single 32-bit word.
__device__ void store_node(State* s, uint8_t idx, Tag tag, int8_t c1, uint8_t c2) {
    *reinterpret_cast<uint32_t*>(&s->pool[idx]) = pack_node(tag, c1, c2);
}

// Load a child node and construct its FatID in one pool read.
// Replaces the 2-read pattern: nc1(*s,xi) → child_idx, then pool_to_fat(*s, child_idx).
[[nodiscard]] __device__ FatID child1_fat(const State& s, PNode parent) {
    uint8_t ci = pn_c1(parent);
    PNode child = load_node(s, ci);
    return pn_to_fat(child, ci);
}

[[nodiscard]] __device__ FatID child2_fat(const State& s, PNode parent) {
    uint8_t ci = pn_c2(parent);
    PNode child = load_node(s, ci);
    return pn_to_fat(child, ci);
}

// --- Legacy pool accessors ---

[[nodiscard]] __attribute__((pure)) __device__ Tag     ntag(const State& s, uint8_t id) { return s.pool[id].tag; }
[[nodiscard]] __attribute__((pure)) __device__ uint8_t nc1(const State& s, uint8_t id)  { return static_cast<uint8_t>(s.pool[id].c1); }
[[nodiscard]] __attribute__((pure)) __device__ uint8_t nc2(const State& s, uint8_t id)  { return s.pool[id].c2; }
[[nodiscard]] __attribute__((pure)) __device__ int8_t  nrat(const State& s, uint8_t id) { return s.pool[id].c1; }

// --- Initialization ---

__device__ void init_state(State* s) {
    store_node(s, 0, Tag::UNDEF, 0, 0);
    store_node(s, 1, Tag::RAT,   0, 0);
    store_node(s, 2, Tag::RAT,   1, 0);
    s->pool_size = 3;
    s->overflow = false;
}

// --- Allocation + pool-scan interning ---
//
// The pool IS the intern table. Deduplication scans pool[0..pool_size] with
// a single uint32_t comparison per entry (pack_node constructs the target).
// This replaces 6 separate intern table structs (486B), halving State size.

[[nodiscard]] __device__ uint8_t alloc(State* s, Tag tag, int8_t c1, uint8_t c2) {
    if (s->pool_size >= POOL_SIZE) [[unlikely]] { s->overflow = true; return ID_UNDEF; }
    uint8_t id = s->pool_size++;
    store_node(s, id, tag, c1, c2);
    return id;
}

// Core intern: scan pool for exact match, allocate if not found.
[[nodiscard]] __device__ FatID intern(State* s, Tag tag, int8_t c1, uint8_t c2) {
    PNode target = pack_node(tag, c1, c2);
    for (int i = 0; i < s->pool_size; i++) {
        PNode n = load_node(*s, i);
        if (n == target) return pn_to_fat(n, static_cast<uint8_t>(i));
    }
    if (s->pool_size >= POOL_SIZE) [[unlikely]] { s->overflow = true; return FAT_UNDEF; }
    uint8_t id = s->pool_size++;
    *reinterpret_cast<uint32_t*>(&s->pool[id]) = target;
    return make_fat(tag, id);
}

[[nodiscard]] __device__ FatID intern_var(State* s, uint8_t idx) {
    return intern(s, Tag::VAR, static_cast<int8_t>(idx), 0);
}

[[nodiscard]] __device__ FatID intern_rat(State* s, int8_t val) {
    return intern(s, Tag::RAT, val, 0);
}

[[nodiscard]] __device__ FatID get_neginf(State* s) {
    return intern(s, Tag::NEGINF, 0, 0);
}

[[nodiscard]] __device__ FatID get_posinf(State* s) {
    return intern(s, Tag::POSINF, 0, 0);
}

[[nodiscard]] __device__ FatID intern_exp(State* s, uint8_t child_idx) {
    return intern(s, Tag::EXP, static_cast<int8_t>(child_idx), 0);
}
[[nodiscard]] __device__ FatID intern_ln(State* s, uint8_t child_idx) {
    return intern(s, Tag::LN, static_cast<int8_t>(child_idx), 0);
}
[[nodiscard]] __device__ FatID intern_recip(State* s, uint8_t child_idx) {
    return intern(s, Tag::RECIP, static_cast<int8_t>(child_idx), 0);
}
[[nodiscard]] __device__ FatID intern_sub(State* s, FatID c1, FatID c2) {
    uint8_t c1i = fat_idx(c1), c2i = fat_idx(c2);
    return intern(s, Tag::SUB, static_cast<int8_t>(c1i), c2i);
}
[[nodiscard]] __device__ FatID intern_add(State* s, FatID c1, FatID c2) {
    uint8_t c1i = fat_idx(c1), c2i = fat_idx(c2);
    uint8_t lo = (c1i < c2i) ? c1i : c2i;
    uint8_t hi = (c1i < c2i) ? c2i : c1i;
    return intern(s, Tag::ADD, static_cast<int8_t>(lo), hi);
}
[[nodiscard]] __device__ FatID intern_mul(State* s, FatID c1, FatID c2) {
    uint8_t c1i = fat_idx(c1), c2i = fat_idx(c2);
    uint8_t lo = (c1i < c2i) ? c1i : c2i;
    uint8_t hi = (c1i < c2i) ? c2i : c1i;
    return intern(s, Tag::MUL, static_cast<int8_t>(lo), hi);
}

// --- Safe rat arithmetic ---

[[nodiscard]] __device__ FatID rat_arith(State* s, int v) {
    if (v < -128 || v > 127) [[unlikely]] { s->overflow = true; return FAT_UNDEF; }
    return intern_rat(s, static_cast<int8_t>(v));
}

// =====================================================================
// NORMALIZATION FUNCTIONS
//
// Every function follows the same structure:
//   1. Extract tag from FatID argument (free — no pool read)
//   2. Handle UNDEF (return FAT_UNDEF)
//   3. Handle infinities (small, exhaustive enumeration)
//   4. Handle finite case (tag-specific simplification or intern)
//
// When returning a child from the pool, use pool_to_fat() which reads
// the child's tag to construct its FatID (1 pool read, moved from caller).
// =====================================================================

[[nodiscard]] __device__ FatID sym_mul(State* s, FatID a, FatID b);
[[nodiscard]] __device__ FatID sym_add(State* s, FatID a, FatID b);
[[nodiscard]] __device__ FatID sym_sub(State* s, FatID a, FatID b);

// --- sym_exp ---

[[nodiscard]] __device__ FatID sym_exp(State* s, FatID x) {
    Tag t = fat_tag(x);
    uint8_t xi = fat_idx(x);
    if (is_undef(t)) [[unlikely]] return FAT_UNDEF;
    if (t == Tag::NEGINF) return FAT_RAT_ZERO;
    if (t == Tag::POSINF) return get_posinf(s);
    if (t == Tag::LN) {
        PNode nx = load_node(*s, xi);
        return child1_fat(*s, nx);
    }
    if (t == Tag::RAT) {
        PNode nx = load_node(*s, xi);
        if (pn_rat(nx) == 0) return FAT_RAT_ONE;
    }
    return intern_exp(s, xi);
}

// --- sym_ln ---

[[nodiscard]] __device__ FatID sym_ln(State* s, FatID x) {
    Tag t = fat_tag(x);
    uint8_t xi = fat_idx(x);
    if (is_undef(t)) [[unlikely]] return FAT_UNDEF;
    if (t == Tag::NEGINF) [[unlikely]] return FAT_UNDEF;
    if (t == Tag::POSINF) return get_posinf(s);
    if (t == Tag::EXP) {
        PNode nx = load_node(*s, xi);
        return child1_fat(*s, nx);
    }
    if (t == Tag::RAT) {
        PNode nx = load_node(*s, xi);
        int8_t v = pn_rat(nx);
        if (v == 1) return FAT_RAT_ZERO;
        if (v == 0) return get_neginf(s);
        if (v < 0) [[unlikely]] return FAT_UNDEF;
    }
    return intern_ln(s, xi);
}

// --- sym_recip ---

[[nodiscard]] __device__ FatID sym_recip(State* s, FatID x) {
    Tag t = fat_tag(x);
    uint8_t xi = fat_idx(x);
    if (is_undef(t)) [[unlikely]] return FAT_UNDEF;
    if (t == Tag::NEGINF || t == Tag::POSINF) return FAT_RAT_ZERO;
    if (t == Tag::RECIP) {
        PNode nx = load_node(*s, xi);
        return child1_fat(*s, nx);
    }
    if (t == Tag::RAT) {
        PNode nx = load_node(*s, xi);
        int8_t v = pn_rat(nx);
        if (v == 1 || v == -1) return x;
        if (v == 0) [[unlikely]] return FAT_UNDEF;
    }
    if (t == Tag::MUL) {
        PNode nx = load_node(*s, xi);
        FatID ra = sym_recip(s, child1_fat(*s, nx));
        FatID rb = sym_recip(s, child2_fat(*s, nx));
        return sym_mul(s, ra, rb);
    }
    return intern_recip(s, xi);
}

// --- sym_mul ---

[[nodiscard]] __device__ FatID sym_mul(State* s, FatID a, FatID b) {
    Tag ta = fat_tag(a);
    Tag tb = fat_tag(b);

    if (is_undef(ta) || is_undef(tb)) [[unlikely]] return FAT_UNDEF;

    if (!is_finite(ta) || !is_finite(tb)) [[unlikely]] {
        if (a == FAT_RAT_ZERO || b == FAT_RAT_ZERO) return FAT_UNDEF;
        if (ta == Tag::POSINF || tb == Tag::POSINF) return get_posinf(s);
        return get_neginf(s);
    }

    // Pre-load both nodes for the finite cases that need children.
    // Single ld.local.u32 each; fields extracted via register shifts.
    uint8_t ai = fat_idx(a);
    uint8_t bi = fat_idx(b);
    PNode na = load_node(*s, ai);
    PNode nb = load_node(*s, bi);

    if (ta == Tag::RAT && tb == Tag::RAT)
        return rat_arith(s, static_cast<int>(pn_rat(na)) * static_cast<int>(pn_rat(nb)));
    if (a == FAT_RAT_ONE) return b;
    if (b == FAT_RAT_ONE) return a;
    if (a == FAT_RAT_ZERO || b == FAT_RAT_ZERO) return FAT_RAT_ZERO;
    if (ta == Tag::RAT && pn_rat(na) == -1) return sym_sub(s, FAT_RAT_ZERO, b);
    if (tb == Tag::RAT && pn_rat(nb) == -1) return sym_sub(s, FAT_RAT_ZERO, a);
    if (ta == Tag::RECIP && pn_c1(na) == bi) return FAT_RAT_ONE;
    if (tb == Tag::RECIP && pn_c1(nb) == ai) return FAT_RAT_ONE;
    return intern_mul(s, a, b);
}

// --- sym_sub ---

[[nodiscard]] __device__ FatID sym_sub(State* s, FatID a, FatID b) {
    Tag ta = fat_tag(a);
    Tag tb = fat_tag(b);

    if (is_undef(ta) || is_undef(tb)) [[unlikely]] return FAT_UNDEF;

    if (!is_finite(ta) || !is_finite(tb)) [[unlikely]] {
        if (ta == tb) return FAT_UNDEF;
        if (tb == Tag::NEGINF) return get_posinf(s);
        if (tb == Tag::POSINF) return get_neginf(s);
        if (ta == Tag::POSINF) return get_posinf(s);
        return get_neginf(s);
    }

    if (a == b) return FAT_RAT_ZERO;

    // Pre-load both nodes. All nc1/nc2/nrat accesses below use register
    // extractions from na/nb instead of separate byte loads.
    uint8_t ai = fat_idx(a);
    uint8_t bi = fat_idx(b);
    PNode na = load_node(*s, ai);
    PNode nb = load_node(*s, bi);

    if (ta == Tag::RAT && tb == Tag::RAT)
        return rat_arith(s, static_cast<int>(pn_rat(na)) - static_cast<int>(pn_rat(nb)));

    if (b == FAT_RAT_ZERO) return a;

    if (a == FAT_RAT_ZERO) {
        if (tb == Tag::LN) {
            FatID r = sym_recip(s, child1_fat(*s, nb));
            return sym_ln(s, r);
        }
        if (tb == Tag::SUB && pn_c1(nb) == ID_RAT_ZERO)
            return child2_fat(*s, nb);
    }

    if (tb == Tag::SUB && pn_c1(nb) == ID_RAT_ZERO)
        return sym_add(s, a, child2_fat(*s, nb));

    if (tb == Tag::SUB && ai == pn_c1(nb))
        return child2_fat(*s, nb);
    if (ta == Tag::SUB && pn_c1(na) == bi)
        return sym_sub(s, FAT_RAT_ZERO, child2_fat(*s, na));
    if (ta == Tag::SUB && tb == Tag::SUB && pn_c1(na) == pn_c1(nb))
        return sym_sub(s, child2_fat(*s, nb), child2_fat(*s, na));

    if (ta == Tag::LN && tb == Tag::LN) {
        FatID r = sym_recip(s, child1_fat(*s, nb));
        FatID p = sym_mul(s, child1_fat(*s, na), r);
        return sym_ln(s, p);
    }

    return intern_sub(s, a, b);
}

// --- sym_add ---

[[nodiscard]] __device__ FatID sym_add(State* s, FatID a, FatID b) {
    Tag ta = fat_tag(a);
    Tag tb = fat_tag(b);

    if (is_undef(ta) || is_undef(tb)) [[unlikely]] return FAT_UNDEF;

    if (!is_finite(ta) || !is_finite(tb)) [[unlikely]] {
        if ((ta == Tag::POSINF && tb == Tag::NEGINF) ||
            (ta == Tag::NEGINF && tb == Tag::POSINF)) return FAT_UNDEF;
        if (ta == Tag::POSINF || tb == Tag::POSINF) return get_posinf(s);
        return get_neginf(s);
    }

    uint8_t ai = fat_idx(a);
    uint8_t bi = fat_idx(b);
    PNode na = load_node(*s, ai);
    PNode nb = load_node(*s, bi);

    if (ta == Tag::RAT && tb == Tag::RAT)
        return rat_arith(s, static_cast<int>(pn_rat(na)) + static_cast<int>(pn_rat(nb)));
    if (a == FAT_RAT_ZERO) return b;
    if (b == FAT_RAT_ZERO) return a;

    if (ta == Tag::LN && tb == Tag::LN) {
        FatID p = sym_mul(s, child1_fat(*s, na), child1_fat(*s, nb));
        return sym_ln(s, p);
    }

    return intern_add(s, a, b);
}

// =====================================================================
// TARGET, LEAF, AND KERNEL
// =====================================================================

enum class Target : uint32_t {
    EXP,
    LN,
    NEG,
    RECIP,
    SUB,
    ADD,
    MUL,
    DIV,
    SQR,
};

[[nodiscard]] __device__ FatID build_target(State* s, Target target) {
    FatID v0 = intern_var(s, 0);
    FatID v1;
    switch (target) {
        case Target::EXP:   return sym_exp(s, v0);
        case Target::LN:    return sym_ln(s, v0);
        case Target::NEG:   return sym_sub(s, FAT_RAT_ZERO, v0);
        case Target::RECIP: return sym_recip(s, v0);
        case Target::SUB:   v1 = intern_var(s, 1); return sym_sub(s, v0, v1);
        case Target::ADD:   v1 = intern_var(s, 1); return sym_add(s, v0, v1);
        case Target::MUL:   v1 = intern_var(s, 1); return sym_mul(s, v0, v1);
        case Target::DIV:   v1 = intern_var(s, 1); return sym_mul(s, v0, sym_recip(s, v1));
        case Target::SQR:   return sym_mul(s, v0, v0);
    }
    __builtin_unreachable();
}

enum class Leaf : uint8_t {
    ONE,
    VAR0,
    VAR1,
    NEGINF,
    NUM_LEAVES_,
};

[[nodiscard]] __device__ FatID leaf_to_node(State* s, Leaf leaf) {
    switch (leaf) {
        case Leaf::ONE:        return FAT_RAT_ONE;
        case Leaf::VAR0:       return intern_var(s, 0);
        case Leaf::VAR1:       return intern_var(s, 1);
        case Leaf::NEGINF:     return get_neginf(s);
        case Leaf::NUM_LEAVES_: break;
    }
    __builtin_unreachable();
}

__device__ static constexpr Leaf UNARY_LEAVES[]  = { Leaf::ONE, Leaf::VAR0, Leaf::NEGINF };
__device__ static constexpr Leaf BINARY_LEAVES[] = { Leaf::ONE, Leaf::VAR0, Leaf::VAR1, Leaf::NEGINF };

static constexpr uint32_t MAX_LEAVES = 16;

enum class Arity { UNARY, BINARY };

// =====================================================================
// PER-SHAPE KERNEL (original — one kernel launch per shape)
// =====================================================================

template <Arity ARITY>
__device__ void search_kernel_impl(
    const uint8_t* __restrict__ bytecode,
    uint32_t       num_instrs,
    uint32_t       num_leaves,
    uint64_t       num_assignments,
    uint32_t       target_id,
    uint64_t*      hit_assign_ids,
    uint32_t*      hit_count,
    uint32_t*      overflow_count
) {
    constexpr const Leaf* LEAF_MAP = [] {
        if constexpr (ARITY == Arity::UNARY)  return UNARY_LEAVES;
        if constexpr (ARITY == Arity::BINARY) return BINARY_LEAVES;
    }();
    constexpr uint32_t NUM_TYPES = [] {
        if constexpr (ARITY == Arity::UNARY)  return sizeof(UNARY_LEAVES)  / sizeof(Leaf);
        if constexpr (ARITY == Arity::BINARY) return sizeof(BINARY_LEAVES) / sizeof(Leaf);
    }();

    uint64_t assign_id = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (assign_id >= num_assignments) return;

    if (target_id > static_cast<uint32_t>(Target::SQR)) [[unlikely]] return;
    Target target = static_cast<Target>(target_id);

    State state;
    init_state(&state);

    FatID target_root = build_target(&state, target);

    uint8_t leaf_types[MAX_LEAVES];
    uint64_t tmp = assign_id;
    for (uint32_t i = num_leaves; i-- > 0; ) {
        leaf_types[i] = tmp % NUM_TYPES;
        tmp /= NUM_TYPES;
    }

    FatID type_nodes[NUM_TYPES];
    for (uint32_t t = 0; t < NUM_TYPES; t++)
        type_nodes[t] = leaf_to_node(&state, LEAF_MAP[t]);

    FatID stack[MAX_LEAVES];
    int sp = 0;

    for (uint32_t i = 0; i < num_instrs; i++) {
        uint8_t op = __ldg(&bytecode[i]);
        if (op < 128) {
            stack[sp++] = type_nodes[leaf_types[op]];
        } else {
            FatID right = stack[--sp];
            FatID left  = stack[--sp];
            FatID result = sym_sub(&state, sym_exp(&state, left),
                                           sym_ln(&state, right));
            stack[sp++] = result;
            if (result == FAT_UNDEF) [[unlikely]] { stack[0] = FAT_UNDEF; break; }
        }
    }

    if (state.overflow) [[unlikely]] { atomicAdd(overflow_count, 1); return; }
    if (stack[0] == target_root) [[unlikely]] {
        uint32_t idx = atomicAdd(hit_count, 1);
        if (idx < MAX_HITS) hit_assign_ids[idx] = assign_id;
    }
}

extern "C" __global__ void search_kernel_rewrite_unary(
    const uint8_t* __restrict__ bytecode,
    uint32_t       num_instrs,
    uint32_t       num_leaves,
    uint64_t       num_assignments,
    uint32_t       target_id,
    uint64_t*      hit_assign_ids,
    uint32_t*      hit_count,
    uint32_t*      overflow_count
) {
    search_kernel_impl<Arity::UNARY>(
        bytecode, num_instrs, num_leaves, num_assignments,
        target_id, hit_assign_ids, hit_count, overflow_count);
}

extern "C" __global__ void search_kernel_rewrite_binary(
    const uint8_t* __restrict__ bytecode,
    uint32_t       num_instrs,
    uint32_t       num_leaves,
    uint64_t       num_assignments,
    uint32_t       target_id,
    uint64_t*      hit_assign_ids,
    uint32_t*      hit_count,
    uint32_t*      overflow_count
) {
    search_kernel_impl<Arity::BINARY>(
        bytecode, num_instrs, num_leaves, num_assignments,
        target_id, hit_assign_ids, hit_count, overflow_count);
}

// =====================================================================
// BATCHED KERNEL — all shapes in a single launch
// =====================================================================

template <Arity ARITY>
__device__ void search_kernel_batched_impl(
    const uint8_t* __restrict__ all_bytecodes,
    uint32_t       num_instrs,
    uint32_t       num_leaves,
    uint32_t       num_shapes,
    uint64_t       assignments_per_shape,
    uint32_t       target_id,
    uint64_t*      hit_global_ids,
    uint32_t*      hit_count,
    uint32_t*      overflow_count
) {
    constexpr const Leaf* LEAF_MAP = [] {
        if constexpr (ARITY == Arity::UNARY)  return UNARY_LEAVES;
        if constexpr (ARITY == Arity::BINARY) return BINARY_LEAVES;
    }();
    constexpr uint32_t NUM_TYPES = [] {
        if constexpr (ARITY == Arity::UNARY)  return sizeof(UNARY_LEAVES)  / sizeof(Leaf);
        if constexpr (ARITY == Arity::BINARY) return sizeof(BINARY_LEAVES) / sizeof(Leaf);
    }();

    uint64_t global_id = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t shape_idx = global_id / assignments_per_shape;
    uint64_t assign_id = global_id % assignments_per_shape;

    if (shape_idx >= num_shapes) return;

    if (target_id > static_cast<uint32_t>(Target::SQR)) [[unlikely]] return;
    Target target = static_cast<Target>(target_id);

    const uint8_t* bytecode = &all_bytecodes[shape_idx * num_instrs];

    State state;
    init_state(&state);

    FatID target_root = build_target(&state, target);

    uint8_t leaf_types[MAX_LEAVES];
    uint64_t tmp = assign_id;
    for (uint32_t i = num_leaves; i-- > 0; ) {
        leaf_types[i] = tmp % NUM_TYPES;
        tmp /= NUM_TYPES;
    }

    FatID type_nodes[NUM_TYPES];
    for (uint32_t t = 0; t < NUM_TYPES; t++)
        type_nodes[t] = leaf_to_node(&state, LEAF_MAP[t]);

    FatID stack[MAX_LEAVES];
    int sp = 0;

    for (uint32_t i = 0; i < num_instrs; i++) {
        uint8_t op = __ldg(&bytecode[i]);
        if (op < 128) {
            stack[sp++] = type_nodes[leaf_types[op]];
        } else {
            FatID right = stack[--sp];
            FatID left  = stack[--sp];
            FatID result = sym_sub(&state, sym_exp(&state, left),
                                           sym_ln(&state, right));
            stack[sp++] = result;
            if (result == FAT_UNDEF) [[unlikely]] { stack[0] = FAT_UNDEF; break; }
        }
    }

    if (state.overflow) [[unlikely]] { atomicAdd(overflow_count, 1); return; }
    if (stack[0] == target_root) [[unlikely]] {
        uint32_t idx = atomicAdd(hit_count, 1);
        if (idx < MAX_HITS) hit_global_ids[idx] = global_id;
    }
}

extern "C" __global__ void search_kernel_rewrite_unary_batched(
    const uint8_t* __restrict__ all_bytecodes,
    uint32_t       num_instrs,
    uint32_t       num_leaves,
    uint32_t       num_shapes,
    uint64_t       assignments_per_shape,
    uint32_t       target_id,
    uint64_t*      hit_global_ids,
    uint32_t*      hit_count,
    uint32_t*      overflow_count
) {
    search_kernel_batched_impl<Arity::UNARY>(
        all_bytecodes, num_instrs, num_leaves, num_shapes,
        assignments_per_shape, target_id,
        hit_global_ids, hit_count, overflow_count);
}

extern "C" __global__ void search_kernel_rewrite_binary_batched(
    const uint8_t* __restrict__ all_bytecodes,
    uint32_t       num_instrs,
    uint32_t       num_leaves,
    uint32_t       num_shapes,
    uint64_t       assignments_per_shape,
    uint32_t       target_id,
    uint64_t*      hit_global_ids,
    uint32_t*      hit_count,
    uint32_t*      overflow_count
) {
    search_kernel_batched_impl<Arity::BINARY>(
        all_bytecodes, num_instrs, num_leaves, num_shapes,
        assignments_per_shape, target_id,
        hit_global_ids, hit_count, overflow_count);
}
