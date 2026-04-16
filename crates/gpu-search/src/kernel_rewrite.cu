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
 */

#include <cstdint>

// --- Constants ---

// Max hit IDs returned to host per kernel launch.
static constexpr int     MAX_HITS   = 1048576;
// Per-thread node pool capacity (all interned nodes live here).
static constexpr int     POOL_SIZE  = 128;
// Per-tag intern table capacity (deduplication cache for each node kind).
static constexpr int     INTERN_CAP = 32;
// Max distinct variables (x, y). Binary targets use 2, unary use 1.
static constexpr int     MAX_VARS   = 2;
// Max distinct rational constants per thread (0 and 1 are pre-seeded).
static constexpr int     RAT_CAP    = 8;
// Sentinel for "not yet allocated" in intern tables.
static constexpr uint8_t NONE       = 0xFF;

static_assert(POOL_SIZE < NONE, "POOL_SIZE must be < NONE (0xFF sentinel)");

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

// --- Node layout ---

struct Node {
    Tag     tag;
    int8_t  c1;
    uint8_t c2;
    uint8_t _pad;
};

// --- Intern tables ---

struct UnaryIntern {
    uint8_t child[INTERN_CAP];
    uint8_t id[INTERN_CAP];
    uint8_t count;
};

struct BinaryIntern {
    uint8_t c1[INTERN_CAP];
    uint8_t c2[INTERN_CAP];
    uint8_t id[INTERN_CAP];
    uint8_t count;
};

// --- Per-thread state ---

struct State {
    Node    pool[POOL_SIZE];
    uint8_t pool_size;
    bool    overflow;

    UnaryIntern  exp_tab;
    UnaryIntern  ln_tab;
    UnaryIntern  rec_tab;
    BinaryIntern sub_tab;
    BinaryIntern add_tab;
    BinaryIntern mul_tab;

    uint8_t id_neginf;
    uint8_t id_posinf;

    uint8_t var_id[MAX_VARS];
    int8_t  rat_vals[RAT_CAP];
    uint8_t rat_ids[RAT_CAP];
    uint8_t n_rat;
};

// Fixed IDs. Slot 0 = Undef, slot 1 = Rat(0), slot 2 = Rat(1).
static constexpr uint8_t ID_UNDEF    = 0;
static constexpr uint8_t ID_RAT_ZERO = 1;
static constexpr uint8_t ID_RAT_ONE  = 2;

// --- Accessors ---

[[nodiscard]] __attribute__((pure)) __device__ Tag     ntag(const State& s, uint8_t id) { return s.pool[id].tag; }
[[nodiscard]] __attribute__((pure)) __device__ uint8_t nc1(const State& s, uint8_t id)  { return static_cast<uint8_t>(s.pool[id].c1); }
[[nodiscard]] __attribute__((pure)) __device__ uint8_t nc2(const State& s, uint8_t id)  { return s.pool[id].c2; }
[[nodiscard]] __attribute__((pure)) __device__ int8_t  nrat(const State& s, uint8_t id) { return s.pool[id].c1; }

// --- Initialization ---

__device__ void init_state(State* s) {
    s->pool[0] = {Tag::UNDEF, 0, 0, 0};
    s->pool[1] = {Tag::RAT,   0, 0, 0};
    s->pool[2] = {Tag::RAT,   1, 0, 0};
    s->pool_size = 3;
    s->overflow = false;

    s->exp_tab.count = 0;
    s->ln_tab.count  = 0;
    s->rec_tab.count = 0;
    s->sub_tab.count = 0;
    s->add_tab.count = 0;
    s->mul_tab.count = 0;

    s->rat_vals[0] = 0; s->rat_ids[0] = 1;
    s->rat_vals[1] = 1; s->rat_ids[1] = 2;
    s->n_rat = 2;

    s->id_neginf = NONE;
    s->id_posinf = NONE;
    s->var_id[0] = NONE;
    s->var_id[1] = NONE;
}

// --- Allocation + interning ---

[[nodiscard]] __device__ uint8_t alloc(State* s, Tag tag, int8_t c1, uint8_t c2) {
    if (s->pool_size >= POOL_SIZE) [[unlikely]] { s->overflow = true; return ID_UNDEF; }
    uint8_t id = s->pool_size++;
    s->pool[id] = {tag, c1, c2, 0};
    return id;
}

[[nodiscard]] __device__ uint8_t intern_var(State* s, uint8_t idx) {
    if (idx >= MAX_VARS) [[unlikely]] { s->overflow = true; return ID_UNDEF; }
    if (s->var_id[idx] != NONE) return s->var_id[idx];
    uint8_t id = alloc(s, Tag::VAR, static_cast<int8_t>(idx), 0);
    if (s->overflow) [[unlikely]] return ID_UNDEF;
    s->var_id[idx] = id;
    return id;
}

[[nodiscard]] __device__ uint8_t intern_rat(State* s, int8_t val) {
    for (int i = 0; i < s->n_rat; i++)
        if (s->rat_vals[i] == val) return s->rat_ids[i];
    if (s->n_rat >= RAT_CAP) [[unlikely]] { s->overflow = true; return ID_UNDEF; }
    uint8_t id = alloc(s, Tag::RAT, val, 0);
    if (s->overflow) [[unlikely]] return ID_UNDEF;
    s->rat_vals[s->n_rat] = val;
    s->rat_ids[s->n_rat] = id;
    s->n_rat++;
    return id;
}

[[nodiscard]] __device__ uint8_t get_neginf(State* s) {
    if (s->id_neginf != NONE) return s->id_neginf;
    uint8_t id = alloc(s, Tag::NEGINF, 0, 0);
    if (s->overflow) [[unlikely]] return ID_UNDEF;
    s->id_neginf = id;
    return id;
}

[[nodiscard]] __device__ uint8_t get_posinf(State* s) {
    if (s->id_posinf != NONE) return s->id_posinf;
    uint8_t id = alloc(s, Tag::POSINF, 0, 0);
    if (s->overflow) [[unlikely]] return ID_UNDEF;
    s->id_posinf = id;
    return id;
}

template <Tag tag_val>
[[nodiscard]] __device__ uint8_t intern_unary(State* s, UnaryIntern& tbl, uint8_t child) {
    for (int i = 0; i < tbl.count; i++)
        if (tbl.child[i] == child) return tbl.id[i];
    if (tbl.count >= INTERN_CAP) [[unlikely]] { s->overflow = true; return ID_UNDEF; }
    uint8_t id = alloc(s, tag_val, static_cast<int8_t>(child), 0);
    if (s->overflow) [[unlikely]] return ID_UNDEF;
    tbl.child[tbl.count] = child;
    tbl.id[tbl.count] = id;
    tbl.count++;
    return id;
}

template <Tag tag_val, bool canon>
[[nodiscard]] __device__ uint8_t intern_binary(State* s, BinaryIntern& tbl, uint8_t c1, uint8_t c2) {
    uint8_t lo = canon ? ((c1 < c2) ? c1 : c2) : c1;
    uint8_t hi = canon ? ((c1 < c2) ? c2 : c1) : c2;
    for (int i = 0; i < tbl.count; i++)
        if (tbl.c1[i] == lo && tbl.c2[i] == hi) return tbl.id[i];
    if (tbl.count >= INTERN_CAP) [[unlikely]] { s->overflow = true; return ID_UNDEF; }
    uint8_t id = alloc(s, tag_val, static_cast<int8_t>(lo), hi);
    if (s->overflow) [[unlikely]] return ID_UNDEF;
    tbl.c1[tbl.count] = lo;
    tbl.c2[tbl.count] = hi;
    tbl.id[tbl.count] = id;
    tbl.count++;
    return id;
}

[[nodiscard]] __device__ uint8_t intern_exp(State* s, uint8_t child) {
    return intern_unary<Tag::EXP>(s, s->exp_tab, child);
}
[[nodiscard]] __device__ uint8_t intern_ln(State* s, uint8_t child) {
    return intern_unary<Tag::LN>(s, s->ln_tab, child);
}
[[nodiscard]] __device__ uint8_t intern_recip(State* s, uint8_t child) {
    return intern_unary<Tag::RECIP>(s, s->rec_tab, child);
}
[[nodiscard]] __device__ uint8_t intern_sub(State* s, uint8_t c1, uint8_t c2) {
    return intern_binary<Tag::SUB, false>(s, s->sub_tab, c1, c2);
}
[[nodiscard]] __device__ uint8_t intern_add(State* s, uint8_t c1, uint8_t c2) {
    return intern_binary<Tag::ADD, true>(s, s->add_tab, c1, c2);
}
[[nodiscard]] __device__ uint8_t intern_mul(State* s, uint8_t c1, uint8_t c2) {
    return intern_binary<Tag::MUL, true>(s, s->mul_tab, c1, c2);
}

// --- Safe rat arithmetic ---

[[nodiscard]] __device__ uint8_t rat_arith(State* s, int v) {
    if (v < -128 || v > 127) [[unlikely]] { s->overflow = true; return ID_UNDEF; }
    return intern_rat(s, static_cast<int8_t>(v));
}

// =====================================================================
// NORMALIZATION FUNCTIONS
//
// Every function follows the same structure:
//   1. Handle UNDEF (return UNDEF)
//   2. Handle infinities (small, exhaustive enumeration)
//   3. Handle finite case (tag-specific simplification or intern)
// =====================================================================

[[nodiscard]] __device__ uint8_t sym_mul(State* s, uint8_t a, uint8_t b);
[[nodiscard]] __device__ uint8_t sym_add(State* s, uint8_t a, uint8_t b);
[[nodiscard]] __device__ uint8_t sym_sub(State* s, uint8_t a, uint8_t b);

// --- sym_exp ---

[[nodiscard]] __device__ uint8_t sym_exp(State* s, uint8_t x) {
    Tag t = ntag(*s, x);
    if (is_undef(t)) [[unlikely]] return ID_UNDEF;
    if (t == Tag::NEGINF) return ID_RAT_ZERO;
    if (t == Tag::POSINF) return get_posinf(s);
    if (t == Tag::LN) return nc1(*s, x);
    if (t == Tag::RAT && nrat(*s, x) == 0) return ID_RAT_ONE;
    return intern_exp(s, x);
}

// --- sym_ln ---

[[nodiscard]] __device__ uint8_t sym_ln(State* s, uint8_t x) {
    Tag t = ntag(*s, x);
    if (is_undef(t)) [[unlikely]] return ID_UNDEF;
    if (t == Tag::NEGINF) [[unlikely]] return ID_UNDEF;
    if (t == Tag::POSINF) return get_posinf(s);
    if (t == Tag::EXP) return nc1(*s, x);
    if (t == Tag::RAT) {
        int8_t v = nrat(*s, x);
        if (v == 1) return ID_RAT_ZERO;
        if (v == 0) return get_neginf(s);
        if (v < 0) [[unlikely]] return ID_UNDEF;
    }
    return intern_ln(s, x);
}

// --- sym_recip ---

[[nodiscard]] __device__ uint8_t sym_recip(State* s, uint8_t x) {
    Tag t = ntag(*s, x);
    if (is_undef(t)) [[unlikely]] return ID_UNDEF;
    if (t == Tag::NEGINF || t == Tag::POSINF) return ID_RAT_ZERO;
    if (t == Tag::RECIP) return nc1(*s, x);
    if (t == Tag::RAT) {
        int8_t v = nrat(*s, x);
        if (v == 1 || v == -1) return x;
        if (v == 0) [[unlikely]] return ID_UNDEF;
    }
    if (t == Tag::MUL) {
        uint8_t ra = sym_recip(s, nc1(*s, x));
        uint8_t rb = sym_recip(s, nc2(*s, x));
        return sym_mul(s, ra, rb);
    }
    return intern_recip(s, x);
}

// --- sym_mul ---

[[nodiscard]] __device__ uint8_t sym_mul(State* s, uint8_t a, uint8_t b) {
    Tag ta = ntag(*s, a);
    Tag tb = ntag(*s, b);

    if (is_undef(ta) || is_undef(tb)) [[unlikely]] return ID_UNDEF;

    if (!is_finite(ta) || !is_finite(tb)) [[unlikely]] {
        if (a == ID_RAT_ZERO || b == ID_RAT_ZERO) return ID_UNDEF;
        if (ta == Tag::POSINF || tb == Tag::POSINF) return get_posinf(s);
        return get_neginf(s);
    }

    if (ta == Tag::RAT && tb == Tag::RAT)
        return rat_arith(s, static_cast<int>(nrat(*s, a)) * static_cast<int>(nrat(*s, b)));
    if (a == ID_RAT_ONE) return b;
    if (b == ID_RAT_ONE) return a;
    if (a == ID_RAT_ZERO || b == ID_RAT_ZERO) return ID_RAT_ZERO;
    if (ta == Tag::RAT && nrat(*s, a) == -1) return sym_sub(s, ID_RAT_ZERO, b);
    if (tb == Tag::RAT && nrat(*s, b) == -1) return sym_sub(s, ID_RAT_ZERO, a);
    if (ta == Tag::RECIP && nc1(*s, a) == b) return ID_RAT_ONE;
    if (tb == Tag::RECIP && nc1(*s, b) == a) return ID_RAT_ONE;
    return intern_mul(s, a, b);
}

// --- sym_sub ---

[[nodiscard]] __device__ uint8_t sym_sub(State* s, uint8_t a, uint8_t b) {
    Tag ta = ntag(*s, a);
    Tag tb = ntag(*s, b);

    if (is_undef(ta) || is_undef(tb)) [[unlikely]] return ID_UNDEF;

    if (!is_finite(ta) || !is_finite(tb)) [[unlikely]] {
        if (ta == tb) return ID_UNDEF;
        if (tb == Tag::NEGINF) return get_posinf(s);
        if (tb == Tag::POSINF) return get_neginf(s);
        if (ta == Tag::POSINF) return get_posinf(s);
        return get_neginf(s);
    }

    if (a == b) return ID_RAT_ZERO;

    if (ta == Tag::RAT && tb == Tag::RAT)
        return rat_arith(s, static_cast<int>(nrat(*s, a)) - static_cast<int>(nrat(*s, b)));

    if (b == ID_RAT_ZERO) return a;

    if (a == ID_RAT_ZERO) {
        if (tb == Tag::LN) {
            uint8_t r = sym_recip(s, nc1(*s, b));
            return sym_ln(s, r);
        }
        if (tb == Tag::SUB && nc1(*s, b) == ID_RAT_ZERO)
            return nc2(*s, b);
    }

    if (tb == Tag::SUB && nc1(*s, b) == ID_RAT_ZERO)
        return sym_add(s, a, nc2(*s, b));

    if (tb == Tag::SUB && a == nc1(*s, b))
        return nc2(*s, b);
    if (ta == Tag::SUB && nc1(*s, a) == b)
        return sym_sub(s, ID_RAT_ZERO, nc2(*s, a));
    if (ta == Tag::SUB && tb == Tag::SUB && nc1(*s, a) == nc1(*s, b))
        return sym_sub(s, nc2(*s, b), nc2(*s, a));

    if (ta == Tag::LN && tb == Tag::LN) {
        uint8_t r = sym_recip(s, nc1(*s, b));
        uint8_t p = sym_mul(s, nc1(*s, a), r);
        return sym_ln(s, p);
    }

    return intern_sub(s, a, b);
}

// --- sym_add ---

[[nodiscard]] __device__ uint8_t sym_add(State* s, uint8_t a, uint8_t b) {
    Tag ta = ntag(*s, a);
    Tag tb = ntag(*s, b);

    if (is_undef(ta) || is_undef(tb)) [[unlikely]] return ID_UNDEF;

    if (!is_finite(ta) || !is_finite(tb)) [[unlikely]] {
        if ((ta == Tag::POSINF && tb == Tag::NEGINF) ||
            (ta == Tag::NEGINF && tb == Tag::POSINF)) return ID_UNDEF;
        if (ta == Tag::POSINF || tb == Tag::POSINF) return get_posinf(s);
        return get_neginf(s);
    }

    if (ta == Tag::RAT && tb == Tag::RAT)
        return rat_arith(s, static_cast<int>(nrat(*s, a)) + static_cast<int>(nrat(*s, b)));
    if (a == ID_RAT_ZERO) return b;
    if (b == ID_RAT_ZERO) return a;

    if (ta == Tag::LN && tb == Tag::LN) {
        uint8_t p = sym_mul(s, nc1(*s, a), nc1(*s, b));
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

[[nodiscard]] __device__ uint8_t build_target(State* s, Target target) {
    uint8_t v0 = intern_var(s, 0);
    uint8_t v1;
    switch (target) {
        case Target::EXP:   return sym_exp(s, v0);
        case Target::LN:    return sym_ln(s, v0);
        case Target::NEG:   return sym_sub(s, ID_RAT_ZERO, v0);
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
    NUM_LEAVES_,  // count sentinel — not a valid leaf
};

[[nodiscard]] __device__ uint8_t leaf_to_node(State* s, Leaf leaf) {
    switch (leaf) {
        case Leaf::ONE:        return ID_RAT_ONE;
        case Leaf::VAR0:       return intern_var(s, 0);
        case Leaf::VAR1:       return intern_var(s, 1);
        case Leaf::NEGINF:     return get_neginf(s);
        case Leaf::NUM_LEAVES_: break;
    }
    __builtin_unreachable();
}

__device__ static constexpr Leaf UNARY_LEAVES[]  = { Leaf::ONE, Leaf::VAR0, Leaf::NEGINF };
__device__ static constexpr Leaf BINARY_LEAVES[] = { Leaf::ONE, Leaf::VAR0, Leaf::VAR1, Leaf::NEGINF };

// A full binary tree with MAX_LEAVES leaves has (2*MAX_LEAVES - 1) nodes,
// so max K = 2*MAX_LEAVES - 1. The stack depth equals the leaf count.
static constexpr uint32_t MAX_LEAVES = 16;

enum class Arity { UNARY, BINARY };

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

    uint8_t target_root = build_target(&state, target);

    uint8_t leaf_types[MAX_LEAVES];
    uint64_t tmp = assign_id;
    for (uint32_t i = num_leaves; i-- > 0; ) {
        leaf_types[i] = tmp % NUM_TYPES;
        tmp /= NUM_TYPES;
    }

    uint8_t type_nodes[NUM_TYPES];
    for (uint32_t t = 0; t < NUM_TYPES; t++)
        type_nodes[t] = leaf_to_node(&state, LEAF_MAP[t]);

    uint8_t stack[MAX_LEAVES];
    int sp = 0;

    for (uint32_t i = 0; i < num_instrs; i++) {
        uint8_t op = __ldg(&bytecode[i]);
        if (op < 128) {
            stack[sp++] = type_nodes[leaf_types[op]];
        } else {
            uint8_t right = stack[--sp];
            uint8_t left  = stack[--sp];
            uint8_t result = sym_sub(&state, sym_exp(&state, left),
                                             sym_ln(&state, right));
            stack[sp++] = result;
            if (result == ID_UNDEF) [[unlikely]] { stack[0] = ID_UNDEF; break; }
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
