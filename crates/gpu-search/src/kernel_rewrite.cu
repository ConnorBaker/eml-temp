/**
 * Term-rewriting search kernel for EML trees.
 *
 * Instead of evaluating eml(a,b) = exp(a) - ln(b) in floating-point,
 * each thread performs structural rewriting with eager normalization
 * (a miniature ExprDag per thread). The final result is compared
 * structurally against a target expression.
 *
 * Zero false positives. No epsilon. No CPU verification needed.
 *
 * Node representation: 4 bytes each, stored in a per-thread pool of
 * up to POOL_SIZE nodes. Node IDs are uint8_t indices into the pool.
 * Interning ensures structurally equal expressions get the same ID.
 *
 * Overflow handling: if any thread exhausts its pool or intern tables,
 * it sets a per-thread overflow flag, stops producing hits, and
 * atomically increments a global overflow counter. The host reads this
 * and reports an error. Once overflow is set, no intern table is written
 * to, preventing corruption of cached lookups.
 *
 * Confluence note: the normalization rules have not been formally proven
 * confluent. Correctness is validated empirically by comparing GPU
 * rewrite results against CPU ExprDag results for all targets at K<=17.
 *
 * Mutual recursion: sym_mul, sym_sub, sym_add, sym_recip, sym_ln, and
 * sym_exp call each other. This terminates because each recursive call
 * operates on node IDs that were allocated before the current call
 * (children of existing pool nodes), so recursion depth is bounded by
 * the pool's allocation depth, which is at most POOL_SIZE.
 */

#include <cstdint>

#define MAX_HITS  1048576
#define POOL_SIZE 64
#define INTERN_CAP 16

// NONE (0xFF) is used as "not present" in intern tables and as the
// invalid-target sentinel from build_target. Pool IDs must never reach it.
static_assert(POOL_SIZE < 0xFF, "POOL_SIZE must be < 0xFF (NONE sentinel)");

// --- Node tags ---
#define TAG_VAR    0   // Variable: c1 = var index (0 or 1)
#define TAG_RAT    1   // Small integer: c1 = value as int8_t
#define TAG_EXP    2   // Exp(child): c1 = child ID
#define TAG_LN     3   // Ln(child): c1 = child ID
#define TAG_SUB    4   // Sub(left, right): c1 = left, c2 = right
#define TAG_ADD    5   // Add(left, right): c1 = min(l,r), c2 = max(l,r) [canonical]
#define TAG_MUL    6   // Mul(left, right): c1 = min(l,r), c2 = max(l,r) [canonical]
#define TAG_RECIP  7   // Recip(child): c1 = child ID
#define TAG_NEGINF 8   // -∞
#define TAG_POSINF 9   // +∞
#define TAG_UNDEF  10  // Undefined

// Sentinel for "not present"
#define NONE 0xFF

// --- Per-thread node ---
struct Node {
    uint8_t tag;
    int8_t  c1;   // child1 / var_index / rat_value (signed for RAT)
    uint8_t c2;   // child2 (binary nodes only)
    uint8_t _pad;
};

// --- Per-thread evaluator state ---
struct State {
    Node pool[POOL_SIZE];
    uint8_t pool_size;
    bool overflow;  // set on pool or intern exhaustion; once set, no intern table writes

    // Intern tables: linear-scan arrays.
    uint8_t exp_child[INTERN_CAP]; uint8_t exp_id[INTERN_CAP]; uint8_t n_exp;
    uint8_t ln_child[INTERN_CAP];  uint8_t ln_id[INTERN_CAP];  uint8_t n_ln;
    uint8_t rec_child[INTERN_CAP]; uint8_t rec_id[INTERN_CAP]; uint8_t n_rec;
    uint8_t sub_c1[INTERN_CAP]; uint8_t sub_c2[INTERN_CAP]; uint8_t sub_id[INTERN_CAP]; uint8_t n_sub;
    uint8_t add_c1[INTERN_CAP]; uint8_t add_c2[INTERN_CAP]; uint8_t add_id[INTERN_CAP]; uint8_t n_add;
    uint8_t mul_c1[INTERN_CAP]; uint8_t mul_c2[INTERN_CAP]; uint8_t mul_id[INTERN_CAP]; uint8_t n_mul;

    uint8_t id_neginf;
    uint8_t id_posinf;
    // id_undef is always slot 0

    uint8_t var_id[2];
    int8_t  rat_vals[8];   // rat_vals[i] = value of i-th interned rational
    uint8_t rat_ids[8];    // rat_ids[i] = pool ID of i-th interned rational
    uint8_t n_rat;
};

// Undef is always at slot 0.
#define ID_UNDEF 0

// --- Initialize per-thread state ---
__device__ void init_state(State* s) {
    // Slot 0: permanently Undef.
    s->pool[0].tag = TAG_UNDEF;
    s->pool[0].c1 = 0;
    s->pool[0].c2 = 0;

    // Slots 1-2: pre-interned Rat(0) and Rat(1).
    s->pool[1].tag = TAG_RAT; s->pool[1].c1 = 0; s->pool[1].c2 = 0;
    s->pool[2].tag = TAG_RAT; s->pool[2].c1 = 1; s->pool[2].c2 = 0;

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

#define ID_RAT_ZERO 1
#define ID_RAT_ONE  2

// --- Pool allocation ---
__device__ uint8_t alloc_node(State* s, uint8_t tag, int8_t c1, uint8_t c2) {
    if (s->pool_size >= POOL_SIZE) {
        s->overflow = true;
        return ID_UNDEF;
    }
    uint8_t id = s->pool_size++;
    s->pool[id].tag = tag;
    s->pool[id].c1 = c1;
    s->pool[id].c2 = c2;
    return id;
}

// --- Intern functions ---
// Invariant: once s->overflow is set, no intern table is written to.
// This prevents poisoning cached lookups with ID_UNDEF.

__device__ uint8_t intern_var(uint8_t idx, State* s) {
    if (idx >= 2) { s->overflow = true; return ID_UNDEF; }
    if (s->var_id[idx] != NONE) return s->var_id[idx];
    uint8_t id = alloc_node(s, TAG_VAR, (int8_t)idx, 0);
    if (s->overflow) return ID_UNDEF;
    s->var_id[idx] = id;
    return id;
}

__device__ uint8_t intern_rat(int8_t val, State* s) {
    for (int i = 0; i < s->n_rat; i++)
        if (s->rat_vals[i] == val) return s->rat_ids[i];
    if (s->n_rat >= 8) { s->overflow = true; return ID_UNDEF; }
    uint8_t id = alloc_node(s, TAG_RAT, val, 0);
    if (s->overflow) return ID_UNDEF;
    s->rat_vals[s->n_rat] = val;
    s->rat_ids[s->n_rat] = id;
    s->n_rat++;
    return id;
}

__device__ uint8_t get_neginf(State* s) {
    if (s->id_neginf != NONE) return s->id_neginf;
    uint8_t id = alloc_node(s, TAG_NEGINF, 0, 0);
    if (s->overflow) return ID_UNDEF;
    s->id_neginf = id;
    return id;
}

__device__ uint8_t get_posinf(State* s) {
    if (s->id_posinf != NONE) return s->id_posinf;
    uint8_t id = alloc_node(s, TAG_POSINF, 0, 0);
    if (s->overflow) return ID_UNDEF;
    s->id_posinf = id;
    return id;
}

__device__ uint8_t get_undef(State* s) {
    return ID_UNDEF;
}

__device__ uint8_t intern_exp(uint8_t child, State* s) {
    for (int i = 0; i < s->n_exp; i++)
        if (s->exp_child[i] == child) return s->exp_id[i];
    if (s->n_exp >= INTERN_CAP) { s->overflow = true; return ID_UNDEF; }
    uint8_t id = alloc_node(s, TAG_EXP, (int8_t)child, 0);
    if (s->overflow) return ID_UNDEF;
    s->exp_child[s->n_exp] = child;
    s->exp_id[s->n_exp] = id;
    s->n_exp++;
    return id;
}

__device__ uint8_t intern_ln(uint8_t child, State* s) {
    for (int i = 0; i < s->n_ln; i++)
        if (s->ln_child[i] == child) return s->ln_id[i];
    if (s->n_ln >= INTERN_CAP) { s->overflow = true; return ID_UNDEF; }
    uint8_t id = alloc_node(s, TAG_LN, (int8_t)child, 0);
    if (s->overflow) return ID_UNDEF;
    s->ln_child[s->n_ln] = child;
    s->ln_id[s->n_ln] = id;
    s->n_ln++;
    return id;
}

__device__ uint8_t intern_recip(uint8_t child, State* s) {
    for (int i = 0; i < s->n_rec; i++)
        if (s->rec_child[i] == child) return s->rec_id[i];
    if (s->n_rec >= INTERN_CAP) { s->overflow = true; return ID_UNDEF; }
    uint8_t id = alloc_node(s, TAG_RECIP, (int8_t)child, 0);
    if (s->overflow) return ID_UNDEF;
    s->rec_child[s->n_rec] = child;
    s->rec_id[s->n_rec] = id;
    s->n_rec++;
    return id;
}

__device__ uint8_t intern_sub(uint8_t c1, uint8_t c2, State* s) {
    for (int i = 0; i < s->n_sub; i++)
        if (s->sub_c1[i] == c1 && s->sub_c2[i] == c2) return s->sub_id[i];
    if (s->n_sub >= INTERN_CAP) { s->overflow = true; return ID_UNDEF; }
    uint8_t id = alloc_node(s, TAG_SUB, (int8_t)c1, c2);
    if (s->overflow) return ID_UNDEF;
    s->sub_c1[s->n_sub] = c1;
    s->sub_c2[s->n_sub] = c2;
    s->sub_id[s->n_sub] = id;
    s->n_sub++;
    return id;
}

__device__ uint8_t intern_add(uint8_t c1, uint8_t c2, State* s) {
    uint8_t lo = (c1 < c2) ? c1 : c2;
    uint8_t hi = (c1 < c2) ? c2 : c1;
    for (int i = 0; i < s->n_add; i++)
        if (s->add_c1[i] == lo && s->add_c2[i] == hi) return s->add_id[i];
    if (s->n_add >= INTERN_CAP) { s->overflow = true; return ID_UNDEF; }
    uint8_t id = alloc_node(s, TAG_ADD, (int8_t)lo, hi);
    if (s->overflow) return ID_UNDEF;
    s->add_c1[s->n_add] = lo;
    s->add_c2[s->n_add] = hi;
    s->add_id[s->n_add] = id;
    s->n_add++;
    return id;
}

__device__ uint8_t intern_mul(uint8_t c1, uint8_t c2, State* s) {
    uint8_t lo = (c1 < c2) ? c1 : c2;
    uint8_t hi = (c1 < c2) ? c2 : c1;
    for (int i = 0; i < s->n_mul; i++)
        if (s->mul_c1[i] == lo && s->mul_c2[i] == hi) return s->mul_id[i];
    if (s->n_mul >= INTERN_CAP) { s->overflow = true; return ID_UNDEF; }
    uint8_t id = alloc_node(s, TAG_MUL, (int8_t)lo, hi);
    if (s->overflow) return ID_UNDEF;
    s->mul_c1[s->n_mul] = lo;
    s->mul_c2[s->n_mul] = hi;
    s->mul_id[s->n_mul] = id;
    s->n_mul++;
    return id;
}

// --- Helper: read node fields ---
__device__ uint8_t child1(State* s, uint8_t id) { return (uint8_t)s->pool[id].c1; }
__device__ uint8_t child2(State* s, uint8_t id) { return s->pool[id].c2; }
__device__ int8_t  rat_value(State* s, uint8_t id) { return s->pool[id].c1; }
__device__ uint8_t tag(State* s, uint8_t id) { return s->pool[id].tag; }

// --- Forward declarations ---
__device__ uint8_t sym_mul(uint8_t a, uint8_t b, State* s);
__device__ uint8_t sym_add(uint8_t a, uint8_t b, State* s);
__device__ uint8_t sym_sub(uint8_t a, uint8_t b, State* s);

// --- Normalization: sym_recip ---
__device__ uint8_t sym_recip(uint8_t x, State* s) {
    uint8_t t = tag(s, x);
    if (t == TAG_RECIP) return child1(s, x);           // Recip(Recip(a)) → a
    if (t == TAG_RAT) {
        int8_t v = rat_value(s, x);
        if (v == 1 || v == -1) return x;               // Recip(±1) → ±1
        if (v == 0) return ID_UNDEF;                    // Recip(0) → ⊥
        // Other integer values: 1/v not integer. Create Recip node.
    }
    if (t == TAG_MUL) {                                 // Recip(Mul(a,b)) → Mul(Recip(a), Recip(b))
        uint8_t ra = sym_recip(child1(s, x), s);
        uint8_t rb = sym_recip(child2(s, x), s);
        return sym_mul(ra, rb, s);
    }
    if (t == TAG_POSINF) return ID_RAT_ZERO;            // Recip(+∞) → 0
    if (t == TAG_NEGINF) return ID_RAT_ZERO;            // Recip(-∞) → 0
    if (t == TAG_UNDEF) return ID_UNDEF;                // Recip(⊥) → ⊥
    return intern_recip(x, s);
}

// --- Normalization: sym_exp ---
__device__ uint8_t sym_exp(uint8_t x, State* s) {
    uint8_t t = tag(s, x);
    if (t == TAG_RAT && rat_value(s, x) == 0) return ID_RAT_ONE;  // exp(0) = 1
    if (t == TAG_LN) return child1(s, x);                           // exp(ln(a)) = a
    if (t == TAG_NEGINF) return ID_RAT_ZERO;                        // exp(-∞) = 0
    if (t == TAG_POSINF) return get_posinf(s);                       // exp(+∞) = +∞
    if (t == TAG_UNDEF) return ID_UNDEF;                             // exp(⊥) = ⊥
    return intern_exp(x, s);
}

// --- Normalization: sym_ln ---
__device__ uint8_t sym_ln(uint8_t x, State* s) {
    uint8_t t = tag(s, x);
    if (t == TAG_RAT) {
        int8_t v = rat_value(s, x);
        if (v == 1) return ID_RAT_ZERO;                // ln(1) = 0
        if (v == 0) return get_neginf(s);               // ln(0) = -∞
        if (v < 0) return ID_UNDEF;                     // ln(negative) = ⊥
    }
    if (t == TAG_EXP) return child1(s, x);              // ln(exp(a)) = a
    if (t == TAG_POSINF) return get_posinf(s);          // ln(+∞) = +∞
    if (t == TAG_NEGINF) return ID_UNDEF;               // ln(-∞) = ⊥
    if (t == TAG_UNDEF) return ID_UNDEF;                // ln(⊥) = ⊥
    return intern_ln(x, s);
}

// --- Helper: safe rat arithmetic with overflow check ---
__device__ uint8_t rat_arith(int result, State* s) {
    if (result < -128 || result > 127) {
        s->overflow = true;
        return ID_UNDEF;
    }
    return intern_rat((int8_t)result, s);
}

// --- Normalization: sym_mul ---
__device__ uint8_t sym_mul(uint8_t a, uint8_t b, State* s) {
    uint8_t ta = tag(s, a);
    uint8_t tb = tag(s, b);

    if (ta == TAG_UNDEF || tb == TAG_UNDEF) return ID_UNDEF;

    // 0 * ±∞ and ±∞ * 0 are indeterminate.
    if ((a == ID_RAT_ZERO && (tb == TAG_POSINF || tb == TAG_NEGINF)) ||
        (b == ID_RAT_ZERO && (ta == TAG_POSINF || ta == TAG_NEGINF)))
        return ID_UNDEF;

    if (ta == TAG_RAT && tb == TAG_RAT)
        return rat_arith((int)rat_value(s, a) * (int)rat_value(s, b), s);

    if (b == ID_RAT_ONE) return a;                              // x * 1 → x
    if (a == ID_RAT_ONE) return b;                              // 1 * x → x
    if (b == ID_RAT_ZERO) return ID_RAT_ZERO;                  // x * 0 → 0  (safe: b=0 and a is not ±∞)
    if (a == ID_RAT_ZERO) return ID_RAT_ZERO;                  // 0 * x → 0  (safe: a=0 and b is not ±∞)

    if (ta == TAG_RAT && rat_value(s, a) == -1)                 // (-1) * x → -x
        return sym_sub(ID_RAT_ZERO, b, s);
    if (tb == TAG_RAT && rat_value(s, b) == -1)                 // x * (-1) → -x
        return sym_sub(ID_RAT_ZERO, a, s);

    if (ta == TAG_RECIP && child1(s, a) == b) return ID_RAT_ONE; // Recip(x) * x → 1
    if (tb == TAG_RECIP && child1(s, b) == a) return ID_RAT_ONE; // x * Recip(x) → 1

    return intern_mul(a, b, s);
}

// --- Normalization: sym_sub ---
__device__ uint8_t sym_sub(uint8_t a, uint8_t b, State* s) {
    uint8_t ta = tag(s, a);
    uint8_t tb = tag(s, b);

    // Indeterminate/undefined — must precede a == b.
    if (ta == TAG_UNDEF || tb == TAG_UNDEF) return ID_UNDEF;
    if (ta == TAG_NEGINF && tb == TAG_NEGINF) return ID_UNDEF;
    if (ta == TAG_POSINF && tb == TAG_POSINF) return ID_UNDEF;

    if (a == b) return ID_RAT_ZERO;                             // a - a → 0

    if (ta == TAG_RAT && tb == TAG_RAT)
        return rat_arith((int)rat_value(s, a) - (int)rat_value(s, b), s);

    if (b == ID_RAT_ZERO) return a;                             // a - 0 → a

    // 0 - Ln(x) → Ln(Recip(x))
    if (a == ID_RAT_ZERO && tb == TAG_LN) {
        uint8_t recip_inner = sym_recip(child1(s, b), s);
        return sym_ln(recip_inner, s);
    }

    // 0 - Sub(0, x) → x  [double negation]
    if (a == ID_RAT_ZERO && tb == TAG_SUB && child1(s, b) == ID_RAT_ZERO)
        return child2(s, b);

    // a - Sub(0, b') → Add(a, b')  [a - (-b') = a + b']
    if (tb == TAG_SUB && child1(s, b) == ID_RAT_ZERO)
        return sym_add(a, child2(s, b), s);

    // a - (a - b') → b'
    if (tb == TAG_SUB && a == child1(s, b)) return child2(s, b);

    // (a' - b') - a' → -(b')
    if (ta == TAG_SUB && child1(s, a) == b)
        return sym_sub(ID_RAT_ZERO, child2(s, a), s);

    // (a' - b') - (a' - c') → c' - b'
    if (ta == TAG_SUB && tb == TAG_SUB && child1(s, a) == child1(s, b))
        return sym_sub(child2(s, b), child2(s, a), s);

    // Ln(a') - Ln(b') → Ln(a' / b')
    if (ta == TAG_LN && tb == TAG_LN) {
        uint8_t recip_b = sym_recip(child1(s, b), s);
        uint8_t prod = sym_mul(child1(s, a), recip_b, s);
        return sym_ln(prod, s);
    }

    // Extended-real (asymmetric — symmetric handled above)
    if (tb == TAG_NEGINF) return get_posinf(s);
    if (tb == TAG_POSINF) return get_neginf(s);
    if (ta == TAG_POSINF) return get_posinf(s);
    if (ta == TAG_NEGINF) return get_neginf(s);

    return intern_sub(a, b, s);
}

// --- Normalization: sym_add ---
__device__ uint8_t sym_add(uint8_t a, uint8_t b, State* s) {
    uint8_t ta = tag(s, a);
    uint8_t tb = tag(s, b);

    // Indeterminate/undefined
    if (ta == TAG_UNDEF || tb == TAG_UNDEF) return ID_UNDEF;
    if ((ta == TAG_POSINF && tb == TAG_NEGINF) ||
        (ta == TAG_NEGINF && tb == TAG_POSINF)) return ID_UNDEF;

    if (ta == TAG_RAT && tb == TAG_RAT)
        return rat_arith((int)rat_value(s, a) + (int)rat_value(s, b), s);

    if (b == ID_RAT_ZERO) return a;                             // a + 0 → a
    if (a == ID_RAT_ZERO) return b;                             // 0 + a → a

    // Ln(a') + Ln(b') → Ln(a' * b')
    if (ta == TAG_LN && tb == TAG_LN) {
        uint8_t prod = sym_mul(child1(s, a), child1(s, b), s);
        return sym_ln(prod, s);
    }

    // Extended-real (non-indeterminate)
    if (ta == TAG_POSINF || tb == TAG_POSINF) return get_posinf(s);
    if (ta == TAG_NEGINF || tb == TAG_NEGINF) return get_neginf(s);

    return intern_add(a, b, s);
}

// --- Build target expression ---
__device__ uint8_t build_target(int target_id, State* s) {
    uint8_t v0 = intern_var(0, s);
    uint8_t v1;
    switch (target_id) {
        case 0: return sym_exp(v0, s);                          // exp(x)
        case 1: return sym_ln(v0, s);                           // ln(x)
        case 2: return sym_sub(ID_RAT_ZERO, v0, s);            // -x
        case 3: return sym_recip(v0, s);                        // 1/x
        case 4: v1 = intern_var(1, s); return sym_sub(v0, v1, s);  // x - y
        case 5: v1 = intern_var(1, s); return sym_add(v0, v1, s);  // x + y
        case 6: v1 = intern_var(1, s); return sym_mul(v0, v1, s);  // x * y
        case 7: {                                                    // x / y
            v1 = intern_var(1, s);
            uint8_t rv1 = sym_recip(v1, s);
            return sym_mul(v0, rv1, s);
        }
        case 8: return sym_mul(v0, v0, s);                      // x^2
        default: return NONE;
    }
}

// --- Leaf type encoding ---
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
    // Invalid leaf_type — should never happen, but report it.
    s->overflow = true;
    return ID_UNDEF;
}

// --- Main kernel ---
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
)
{
    uint64_t assign_id = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (assign_id >= num_assignments) return;

    State state;
    init_state(&state);

    uint8_t target_root = build_target(target_id, &state);
    if (target_root == NONE) return;

    // Decode leaf types
    uint8_t leaf_types[16];
    uint64_t tmp = assign_id;
    for (int i = num_leaves - 1; i >= 0; i--) {
        leaf_types[i] = tmp % num_types;
        tmp /= num_types;
    }

    // Pre-resolve leaf type → node ID
    uint8_t type_nodes[4];
    for (int t = 0; t < num_types; t++)
        type_nodes[t] = leaf_to_node(t, num_types, &state);

    // Stack-machine evaluation
    uint8_t stack[16];
    int sp = 0;

    for (int i = 0; i < num_instrs; i++) {
        uint8_t op = __ldg(&bytecode[i]);
        if (op < 128) {
            stack[sp++] = type_nodes[leaf_types[op]];
        } else {
            uint8_t right = stack[--sp];
            uint8_t left  = stack[--sp];
            uint8_t exp_l = sym_exp(left, &state);
            uint8_t ln_r  = sym_ln(right, &state);
            uint8_t result = sym_sub(exp_l, ln_r, &state);
            stack[sp++] = result;

            // Early exit: Undef propagates through all subsequent eml operations.
            // No need to continue — the final result will be Undef regardless.
            if (result == ID_UNDEF) {
                stack[0] = ID_UNDEF;
                break;
            }
        }
    }

    if (state.overflow) {
        atomicAdd(overflow_count, 1);
        return;
    }

    if (stack[0] == target_root) {
        uint32_t idx = atomicAdd(hit_count, 1);
        if (idx < MAX_HITS)
            hit_assign_ids[idx] = assign_id;
    }
}
