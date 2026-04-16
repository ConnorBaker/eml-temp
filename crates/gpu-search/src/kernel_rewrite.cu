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
 * 4. Mutual recursion (sym_mul ↔ sym_sub ↔ sym_add ↔ sym_recip)
 *    terminates because each call operates on node IDs allocated before
 *    the current call (children of existing pool nodes). Depth is bounded
 *    by POOL_SIZE.
 */

#include <cstdint>

// --- Constants ---

#define MAX_HITS   1048576
#define POOL_SIZE  64
#define INTERN_CAP 16
#define NONE       0xFF

static_assert(POOL_SIZE < NONE, "POOL_SIZE must be < NONE (0xFF sentinel)");

// --- Node tags ---
// The tag determines the node's kind and structure.

#define TAG_VAR    0
#define TAG_RAT    1
#define TAG_EXP    2
#define TAG_LN     3
#define TAG_SUB    4
#define TAG_ADD    5
#define TAG_MUL    6
#define TAG_RECIP  7
#define TAG_NEGINF 8
#define TAG_POSINF 9
#define TAG_UNDEF  10

// Kind classification. This is the core invariant:
// every operation checks kind before doing anything else.
__device__ bool is_finite(uint8_t tag) { return tag <= TAG_RECIP; }
__device__ bool is_undef(uint8_t tag)  { return tag == TAG_UNDEF; }

// --- Node layout ---

struct Node {
    uint8_t tag;
    int8_t  c1;    // child1 / var_index / rat_value
    uint8_t c2;    // child2 (binary nodes only)
    uint8_t _pad;
};

// --- Per-thread state ---

struct State {
    Node    pool[POOL_SIZE];
    uint8_t pool_size;
    bool    overflow;

    uint8_t exp_child[INTERN_CAP]; uint8_t exp_id[INTERN_CAP]; uint8_t n_exp;
    uint8_t ln_child[INTERN_CAP];  uint8_t ln_id[INTERN_CAP];  uint8_t n_ln;
    uint8_t rec_child[INTERN_CAP]; uint8_t rec_id[INTERN_CAP]; uint8_t n_rec;
    uint8_t sub_c1[INTERN_CAP]; uint8_t sub_c2[INTERN_CAP]; uint8_t sub_id[INTERN_CAP]; uint8_t n_sub;
    uint8_t add_c1[INTERN_CAP]; uint8_t add_c2[INTERN_CAP]; uint8_t add_id[INTERN_CAP]; uint8_t n_add;
    uint8_t mul_c1[INTERN_CAP]; uint8_t mul_c2[INTERN_CAP]; uint8_t mul_id[INTERN_CAP]; uint8_t n_mul;

    uint8_t id_neginf;
    uint8_t id_posinf;

    uint8_t var_id[2];
    int8_t  rat_vals[8];
    uint8_t rat_ids[8];
    uint8_t n_rat;
};

// Fixed IDs. Slot 0 = Undef, slot 1 = Rat(0), slot 2 = Rat(1).
#define ID_UNDEF    0
#define ID_RAT_ZERO 1
#define ID_RAT_ONE  2

// --- Accessors ---

__device__ uint8_t ntag(State* s, uint8_t id)  { return s->pool[id].tag; }
__device__ uint8_t nc1(State* s, uint8_t id)   { return (uint8_t)s->pool[id].c1; }
__device__ uint8_t nc2(State* s, uint8_t id)   { return s->pool[id].c2; }
__device__ int8_t  nrat(State* s, uint8_t id)  { return s->pool[id].c1; }

// --- Initialization ---

__device__ void init_state(State* s) {
    s->pool[0] = {TAG_UNDEF, 0, 0, 0};
    s->pool[1] = {TAG_RAT,   0, 0, 0};  // Rat(0)
    s->pool[2] = {TAG_RAT,   1, 0, 0};  // Rat(1)
    s->pool_size = 3;
    s->overflow = false;

    s->n_exp = 0; s->n_ln = 0; s->n_rec = 0;
    s->n_sub = 0; s->n_add = 0; s->n_mul = 0;

    s->rat_vals[0] = 0; s->rat_ids[0] = 1;
    s->rat_vals[1] = 1; s->rat_ids[1] = 2;
    s->n_rat = 2;

    s->id_neginf = NONE;
    s->id_posinf = NONE;
    s->var_id[0] = NONE;
    s->var_id[1] = NONE;
}

// --- Allocation + interning ---

__device__ uint8_t alloc(State* s, uint8_t tag, int8_t c1, uint8_t c2) {
    if (s->pool_size >= POOL_SIZE) { s->overflow = true; return ID_UNDEF; }
    uint8_t id = s->pool_size++;
    s->pool[id] = {tag, c1, c2, 0};
    return id;
}

// Every intern function: scan → capacity check → alloc → overflow check → store.
// If overflow occurs at any step, return ID_UNDEF without writing the table.

__device__ uint8_t intern_var(uint8_t idx, State* s) {
    if (idx >= 2) { s->overflow = true; return ID_UNDEF; }
    if (s->var_id[idx] != NONE) return s->var_id[idx];
    uint8_t id = alloc(s, TAG_VAR, (int8_t)idx, 0);
    if (s->overflow) return ID_UNDEF;
    s->var_id[idx] = id;
    return id;
}

__device__ uint8_t intern_rat(int8_t val, State* s) {
    for (int i = 0; i < s->n_rat; i++)
        if (s->rat_vals[i] == val) return s->rat_ids[i];
    if (s->n_rat >= 8) { s->overflow = true; return ID_UNDEF; }
    uint8_t id = alloc(s, TAG_RAT, val, 0);
    if (s->overflow) return ID_UNDEF;
    s->rat_vals[s->n_rat] = val;
    s->rat_ids[s->n_rat] = id;
    s->n_rat++;
    return id;
}

__device__ uint8_t get_neginf(State* s) {
    if (s->id_neginf != NONE) return s->id_neginf;
    uint8_t id = alloc(s, TAG_NEGINF, 0, 0);
    if (s->overflow) return ID_UNDEF;
    s->id_neginf = id;
    return id;
}

__device__ uint8_t get_posinf(State* s) {
    if (s->id_posinf != NONE) return s->id_posinf;
    uint8_t id = alloc(s, TAG_POSINF, 0, 0);
    if (s->overflow) return ID_UNDEF;
    s->id_posinf = id;
    return id;
}

// Macro: define an intern function for a unary node type.
#define DEF_INTERN_UNARY(name, arr, tag_val)                          \
__device__ uint8_t intern_##name(uint8_t child, State* s) {           \
    for (int i = 0; i < s->n_##arr; i++)                              \
        if (s->arr##_child[i] == child) return s->arr##_id[i];        \
    if (s->n_##arr >= INTERN_CAP) { s->overflow = true; return ID_UNDEF; } \
    uint8_t id = alloc(s, tag_val, (int8_t)child, 0);                \
    if (s->overflow) return ID_UNDEF;                                 \
    s->arr##_child[s->n_##arr] = child;                               \
    s->arr##_id[s->n_##arr] = id;                                     \
    s->n_##arr++;                                                     \
    return id;                                                        \
}

DEF_INTERN_UNARY(exp,   exp, TAG_EXP)
DEF_INTERN_UNARY(ln,    ln,  TAG_LN)
DEF_INTERN_UNARY(recip, rec, TAG_RECIP)

// Macro: define an intern function for a binary node type.
// `canon` = 1 for commutative ops (Add, Mul), 0 for non-commutative (Sub).
#define DEF_INTERN_BINARY(name, arr, tag_val, canon)                  \
__device__ uint8_t intern_##name(uint8_t c1, uint8_t c2, State* s) {  \
    uint8_t lo = canon ? ((c1 < c2) ? c1 : c2) : c1;                \
    uint8_t hi = canon ? ((c1 < c2) ? c2 : c1) : c2;                \
    for (int i = 0; i < s->n_##arr; i++)                              \
        if (s->arr##_c1[i] == lo && s->arr##_c2[i] == hi)            \
            return s->arr##_id[i];                                    \
    if (s->n_##arr >= INTERN_CAP) { s->overflow = true; return ID_UNDEF; } \
    uint8_t id = alloc(s, tag_val, (int8_t)lo, hi);                  \
    if (s->overflow) return ID_UNDEF;                                 \
    s->arr##_c1[s->n_##arr] = lo;                                     \
    s->arr##_c2[s->n_##arr] = hi;                                     \
    s->arr##_id[s->n_##arr] = id;                                     \
    s->n_##arr++;                                                     \
    return id;                                                        \
}

DEF_INTERN_BINARY(sub, sub, TAG_SUB, 0)
DEF_INTERN_BINARY(add, add, TAG_ADD, 1)
DEF_INTERN_BINARY(mul, mul, TAG_MUL, 1)

// --- Safe rat arithmetic ---

__device__ uint8_t rat_arith(int v, State* s) {
    if (v < -128 || v > 127) { s->overflow = true; return ID_UNDEF; }
    return intern_rat((int8_t)v, s);
}

// =====================================================================
// NORMALIZATION FUNCTIONS
//
// Every function follows the same structure:
//   1. Handle UNDEF (return UNDEF)
//   2. Handle infinities (small, exhaustive enumeration)
//   3. Handle finite case (tag-specific simplification or intern)
//
// This structure makes it impossible to forget Undef or infinity handling.
// =====================================================================

__device__ uint8_t sym_mul(uint8_t a, uint8_t b, State* s);
__device__ uint8_t sym_add(uint8_t a, uint8_t b, State* s);
__device__ uint8_t sym_sub(uint8_t a, uint8_t b, State* s);

// --- sym_exp: exp(x) ---

__device__ uint8_t sym_exp(uint8_t x, State* s) {
    uint8_t t = ntag(s, x);

    // 1. Undef
    if (is_undef(t)) return ID_UNDEF;

    // 2. Infinities
    if (t == TAG_NEGINF) return ID_RAT_ZERO;   // exp(-∞) = 0
    if (t == TAG_POSINF) return get_posinf(s);  // exp(+∞) = +∞

    // 3. Finite: cancellation and constant folding
    if (t == TAG_LN) return nc1(s, x);                         // exp(ln(a)) = a
    if (t == TAG_RAT && nrat(s, x) == 0) return ID_RAT_ONE;   // exp(0) = 1
    return intern_exp(x, s);
}

// --- sym_ln: ln(x) ---

__device__ uint8_t sym_ln(uint8_t x, State* s) {
    uint8_t t = ntag(s, x);

    // 1. Undef
    if (is_undef(t)) return ID_UNDEF;

    // 2. Infinities
    if (t == TAG_NEGINF) return ID_UNDEF;       // ln(-∞) = ⊥
    if (t == TAG_POSINF) return get_posinf(s);  // ln(+∞) = +∞

    // 3. Finite
    if (t == TAG_EXP) return nc1(s, x);                    // ln(exp(a)) = a
    if (t == TAG_RAT) {
        int8_t v = nrat(s, x);
        if (v == 1) return ID_RAT_ZERO;                    // ln(1) = 0
        if (v == 0) return get_neginf(s);                  // ln(0) = -∞
        if (v < 0)  return ID_UNDEF;                       // ln(negative) = ⊥
    }
    return intern_ln(x, s);
}

// --- sym_recip: 1/x ---

__device__ uint8_t sym_recip(uint8_t x, State* s) {
    uint8_t t = ntag(s, x);

    // 1. Undef
    if (is_undef(t)) return ID_UNDEF;

    // 2. Infinities
    if (t == TAG_NEGINF || t == TAG_POSINF) return ID_RAT_ZERO;  // 1/±∞ = 0

    // 3. Finite
    if (t == TAG_RECIP) return nc1(s, x);       // 1/(1/a) = a
    if (t == TAG_RAT) {
        int8_t v = nrat(s, x);
        if (v == 1 || v == -1) return x;        // 1/±1 = ±1
        if (v == 0) return ID_UNDEF;            // 1/0 = ⊥
    }
    if (t == TAG_MUL) {                          // 1/(a*b) = (1/a)*(1/b)
        uint8_t ra = sym_recip(nc1(s, x), s);
        uint8_t rb = sym_recip(nc2(s, x), s);
        return sym_mul(ra, rb, s);
    }
    return intern_recip(x, s);
}

// --- sym_mul: a * b ---

__device__ uint8_t sym_mul(uint8_t a, uint8_t b, State* s) {
    uint8_t ta = ntag(s, a);
    uint8_t tb = ntag(s, b);

    // 1. Undef
    if (is_undef(ta) || is_undef(tb)) return ID_UNDEF;

    // 2. Infinities (at least one infinite, neither undef)
    if (!is_finite(ta) || !is_finite(tb)) {
        // 0 * ±∞ = ⊥ (indeterminate)
        if (a == ID_RAT_ZERO || b == ID_RAT_ZERO) return ID_UNDEF;
        // ±∞ * finite_nonzero or ±∞ * ±∞: result is ±∞ based on signs.
        // We don't track sign of finite expressions, so just propagate infinity.
        // This is conservative: the result won't match any finite target.
        if (ta == TAG_POSINF || tb == TAG_POSINF) return get_posinf(s);
        return get_neginf(s);
    }

    // 3. Finite × Finite
    if (ta == TAG_RAT && tb == TAG_RAT)
        return rat_arith((int)nrat(s, a) * (int)nrat(s, b), s);
    if (a == ID_RAT_ONE) return b;
    if (b == ID_RAT_ONE) return a;
    if (a == ID_RAT_ZERO || b == ID_RAT_ZERO) return ID_RAT_ZERO;
    if (ta == TAG_RAT && nrat(s, a) == -1) return sym_sub(ID_RAT_ZERO, b, s);
    if (tb == TAG_RAT && nrat(s, b) == -1) return sym_sub(ID_RAT_ZERO, a, s);
    if (ta == TAG_RECIP && nc1(s, a) == b) return ID_RAT_ONE;
    if (tb == TAG_RECIP && nc1(s, b) == a) return ID_RAT_ONE;
    return intern_mul(a, b, s);
}

// --- sym_sub: a - b ---

__device__ uint8_t sym_sub(uint8_t a, uint8_t b, State* s) {
    uint8_t ta = ntag(s, a);
    uint8_t tb = ntag(s, b);

    // 1. Undef
    if (is_undef(ta) || is_undef(tb)) return ID_UNDEF;

    // 2. Infinities (at least one infinite, neither undef)
    if (!is_finite(ta) || !is_finite(tb)) {
        // Same-sign infinity: indeterminate
        if (ta == tb) return ID_UNDEF;  // -∞ - (-∞), +∞ - (+∞)
        // a - (-∞) = +∞, a - (+∞) = -∞
        if (tb == TAG_NEGINF) return get_posinf(s);
        if (tb == TAG_POSINF) return get_neginf(s);
        // (+∞) - b = +∞, (-∞) - b = -∞
        if (ta == TAG_POSINF) return get_posinf(s);
        return get_neginf(s);  // ta == TAG_NEGINF
    }

    // 3. Finite - Finite
    if (a == b) return ID_RAT_ZERO;                          // a - a = 0

    if (ta == TAG_RAT && tb == TAG_RAT)
        return rat_arith((int)nrat(s, a) - (int)nrat(s, b), s);

    if (b == ID_RAT_ZERO) return a;                          // a - 0 = a

    // Negation rules (a = 0)
    if (a == ID_RAT_ZERO) {
        if (tb == TAG_LN) {                                  // 0 - ln(x) = ln(1/x)
            uint8_t r = sym_recip(nc1(s, b), s);
            return sym_ln(r, s);
        }
        if (tb == TAG_SUB && nc1(s, b) == ID_RAT_ZERO)      // 0 - (0 - x) = x
            return nc2(s, b);
    }

    // a - (-b) = a + b
    if (tb == TAG_SUB && nc1(s, b) == ID_RAT_ZERO)
        return sym_add(a, nc2(s, b), s);

    // Sub identity rules (interned IDs make these O(1) comparisons)
    if (tb == TAG_SUB && a == nc1(s, b))                     // a - (a - b') = b'
        return nc2(s, b);
    if (ta == TAG_SUB && nc1(s, a) == b)                     // (a' - b') - a' = -(b')
        return sym_sub(ID_RAT_ZERO, nc2(s, a), s);
    if (ta == TAG_SUB && tb == TAG_SUB && nc1(s, a) == nc1(s, b))  // (a'-b')-(a'-c') = c'-b'
        return sym_sub(nc2(s, b), nc2(s, a), s);

    // Ln combination
    if (ta == TAG_LN && tb == TAG_LN) {                      // ln(a) - ln(b) = ln(a/b)
        uint8_t r = sym_recip(nc1(s, b), s);
        uint8_t p = sym_mul(nc1(s, a), r, s);
        return sym_ln(p, s);
    }

    return intern_sub(a, b, s);
}

// --- sym_add: a + b ---

__device__ uint8_t sym_add(uint8_t a, uint8_t b, State* s) {
    uint8_t ta = ntag(s, a);
    uint8_t tb = ntag(s, b);

    // 1. Undef
    if (is_undef(ta) || is_undef(tb)) return ID_UNDEF;

    // 2. Infinities (at least one infinite, neither undef)
    if (!is_finite(ta) || !is_finite(tb)) {
        // Opposite-sign infinity: indeterminate
        if ((ta == TAG_POSINF && tb == TAG_NEGINF) ||
            (ta == TAG_NEGINF && tb == TAG_POSINF)) return ID_UNDEF;
        if (ta == TAG_POSINF || tb == TAG_POSINF) return get_posinf(s);
        return get_neginf(s);
    }

    // 3. Finite + Finite
    if (ta == TAG_RAT && tb == TAG_RAT)
        return rat_arith((int)nrat(s, a) + (int)nrat(s, b), s);
    if (a == ID_RAT_ZERO) return b;
    if (b == ID_RAT_ZERO) return a;

    // Ln combination
    if (ta == TAG_LN && tb == TAG_LN) {                      // ln(a) + ln(b) = ln(a*b)
        uint8_t p = sym_mul(nc1(s, a), nc1(s, b), s);
        return sym_ln(p, s);
    }

    return intern_add(a, b, s);
}

// =====================================================================
// TARGET, LEAF, AND KERNEL
// =====================================================================

__device__ uint8_t build_target(int id, State* s) {
    uint8_t v0 = intern_var(0, s);
    uint8_t v1;
    switch (id) {
        case 0: return sym_exp(v0, s);                              // exp(x)
        case 1: return sym_ln(v0, s);                               // ln(x)
        case 2: return sym_sub(ID_RAT_ZERO, v0, s);                // -x
        case 3: return sym_recip(v0, s);                            // 1/x
        case 4: v1 = intern_var(1, s); return sym_sub(v0, v1, s);  // x - y
        case 5: v1 = intern_var(1, s); return sym_add(v0, v1, s);  // x + y
        case 6: v1 = intern_var(1, s); return sym_mul(v0, v1, s);  // x * y
        case 7: v1 = intern_var(1, s);                              // x / y
               return sym_mul(v0, sym_recip(v1, s), s);
        case 8: return sym_mul(v0, v0, s);                          // x²
        default: return NONE;
    }
}

__device__ uint8_t leaf_to_node(uint8_t leaf_type, int num_types, State* s) {
    if (num_types == 4) {
        switch (leaf_type) {
            case 0: return ID_RAT_ONE;
            case 1: return intern_var(0, s);
            case 2: return intern_var(1, s);
            case 3: return get_neginf(s);
        }
    } else {
        switch (leaf_type) {
            case 0: return ID_RAT_ONE;
            case 1: return intern_var(0, s);
            case 2: return get_neginf(s);
        }
    }
    s->overflow = true;
    return ID_UNDEF;
}

extern "C" __global__ void search_kernel_rewrite(
    const uint8_t* __restrict__ bytecode,
    int            num_instrs,
    int            num_leaves,
    int            num_types,
    uint64_t       num_assignments,
    int            target_id,
    uint64_t*      hit_assign_ids,
    uint32_t*      hit_count,
    uint32_t*      overflow_count
) {
    uint64_t assign_id = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (assign_id >= num_assignments) return;

    State state;
    init_state(&state);

    uint8_t target_root = build_target(target_id, &state);
    if (target_root == NONE) return;

    // Decode leaf assignment
    uint8_t leaf_types[16];
    uint64_t tmp = assign_id;
    for (int i = num_leaves - 1; i >= 0; i--) {
        leaf_types[i] = tmp % num_types;
        tmp /= num_types;
    }

    uint8_t type_nodes[4];
    for (int t = 0; t < num_types; t++)
        type_nodes[t] = leaf_to_node(t, num_types, &state);

    // Evaluate
    uint8_t stack[16];
    int sp = 0;

    for (int i = 0; i < num_instrs; i++) {
        uint8_t op = __ldg(&bytecode[i]);
        if (op < 128) {
            stack[sp++] = type_nodes[leaf_types[op]];
        } else {
            uint8_t right = stack[--sp];
            uint8_t left  = stack[--sp];
            uint8_t result = sym_sub(sym_exp(left, &state),
                                     sym_ln(right, &state), &state);
            stack[sp++] = result;
            if (result == ID_UNDEF) { stack[0] = ID_UNDEF; break; }
        }
    }

    if (state.overflow) { atomicAdd(overflow_count, 1); return; }
    if (stack[0] == target_root) {
        uint32_t idx = atomicAdd(hit_count, 1);
        if (idx < MAX_HITS) hit_assign_ids[idx] = assign_id;
    }
}
