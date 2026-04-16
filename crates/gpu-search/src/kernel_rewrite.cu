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
 * 3. Overflow is observable. If any thread exhausts its pool (POOL_SIZE
 *    entries), it sets an overflow flag, stops producing hits, and
 *    increments a global atomic counter. The host reads this and errors.
 *    Once overflow is set, intern() refuses to allocate new entries.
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
 * NORMALIZATION VIA CPS TRAMPOLINE:
 *
 * The four normalization operations (recip, mul, sub, add) form a
 * mutually recursive system. Instead of recursive __device__ functions
 * (which cause 12-36B register spills per call via the CUDA ABI), they
 * are implemented as non-recursive "algebra" functions that return a
 * Decision (done / tail-call / call-with-continuation). A single
 * trampoline loop (hylo) drives them with an explicit continuation stack.
 *
 * TERMINATION: Every algebra operates on children of existing pool nodes.
 * Pool IDs are assigned in strictly increasing order, so children always
 * have lower IDs than their parent. Every Decision::CALL or TAIL targets
 * children (lower IDs), guaranteeing termination.
 *
 * CONTINUATION STACK DEPTH:
 *
 *   The primary source of stack growth is recip_alg on nested MUL nodes:
 *   recip(MUL(MUL(...), x)) pushes one K_RECIP_MUL per nesting level.
 *   Additional +1 if reached via sub_alg (K_MUL_LN) or (K_NEG).
 *
 *   Max depth = MUL nesting depth + (1 if via sub/add CALL).
 *   MUL nesting is bounded by INTERN_CAP (per-tag pool limit).
 *   Stack is sized to INTERN_CAP + 4 with an overflow guard.
 *
 * CONSTANT SIZING:
 *
 *   POOL_SIZE: No closed-form bound from K exists due to interning
 *     (deduplication makes the number of allocated nodes input-dependent).
 *     Fixed allocation: 5 (Undef, Rat(0), Rat(1), NegInf, PosInf) + up
 *     to 2 variables = 7 nodes. Per EML application: up to ~6 nodes in the
 *     worst case (normalization cascade through sym_sub LN/LN case).
 *     Empirically: POOL_SIZE=64 suffices through K=17, overflows at K=19;
 *     POOL_SIZE=128 covers K=21 with headroom.
 *
 *   Interning uses a linear scan of the pool itself (no separate intern
 *   tables). Each scan compares a packed uint32_t target against pool
 *   entries. The POOL_SIZE=128 limit applies globally across all tags.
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
static_assert(POOL_SIZE <= UINT8_MAX, "POOL_SIZE must fit in uint8_t (pool_size counter and FatID::idx)");
// Per-tag intern limit. No single tag may exceed this many pool entries.
// Prevents one tag from hogging the pool and exhausting space for others.
static constexpr int     INTERN_CAP = 32;
static_assert(INTERN_CAP <= POOL_SIZE, "INTERN_CAP cannot exceed POOL_SIZE");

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

[[nodiscard]] __forceinline__ constexpr bool is_finite(Tag t) {
    switch (t) {
        case Tag::VAR: case Tag::RAT: case Tag::EXP: case Tag::LN:
        case Tag::SUB: case Tag::ADD: case Tag::MUL: case Tag::RECIP: return true;
        case Tag::NEGINF: case Tag::POSINF: case Tag::UNDEF: return false;
    }
    __builtin_unreachable();
}


// --- FatID: tag + pool index in a single 16-bit word ---
//
// Carries the node's tag alongside its pool index so that tag dispatch
// is a free register extraction, not a pool read.
//
// IMPORTANT: stored as uint16_t, NOT as separate fields or bitfields.
// In isolated tests, nvcc CAN optimize separate-field operator== into
// a single-word compare. But in the full kernel's complex control flow
// (switch dispatch, continuations), it DOES NOT — empirically verified:
// separate fields produce 47% more setp.eq.s16 and 58% more ld.local.
// Bitfields are even worse (3 compares per == in isolation).
// The uint16_t backing guarantees a single compare in ALL contexts.

class FatID {
    // Private union: idx at low byte, tag at high byte of a uint16_t.
    // The uint16_t member enables single-instruction equality comparison,
    // which nvcc fails to synthesize from separate fields in complex CFGs.
    union {
        struct { uint8_t _idx; Tag _tag; };
        uint16_t _bits;
    };
public:
    FatID() = default;
    constexpr FatID(Tag t, uint8_t i) : _idx(i), _tag(t) {}

    [[nodiscard]] __forceinline__ constexpr Tag     tag() const { return _tag; }
    [[nodiscard]] __forceinline__ constexpr uint8_t idx() const { return _idx; }

    [[nodiscard]] __forceinline__ constexpr bool operator==(FatID o) const { return _bits == o._bits; }
    [[nodiscard]] __forceinline__ constexpr bool operator!=(FatID o) const { return _bits != o._bits; }
};

// Canonical constants. Pre-allocated in init_state at fixed pool indices.
static constexpr FatID UNDEF    {Tag::UNDEF,  0};
static constexpr FatID RAT_ZERO {Tag::RAT,    1};
static constexpr FatID RAT_ONE  {Tag::RAT,    2};
static constexpr FatID NEGINF   {Tag::NEGINF, 3};
static constexpr FatID POSINF   {Tag::POSINF, 4};

// --- Node ---
//
// A node in the per-thread expression pool. For compound nodes (EXP, LN,
// SUB, ADD, MUL, RECIP): c1/c2 are child pool indices. For RAT nodes:
// c1 is the rational value (via rat()).
//
// IMPORTANT: stored as uint32_t, NOT as separate fields or bitfields.
// In isolation, nvcc can merge separate-field comparisons into a single
// s32 compare. But in the full kernel (complex control flow from the
// hylo trampoline), it fails: separate fields produce 58% more ld.local,
// 89% more st.local. Bitfields are worse still (3 compares per ==).
// The uint32_t backing guarantees single-instruction load (ld.local.u32),
// store (st.local.u32), and comparison (setp.eq.s32) in ALL contexts.

class Node {
    // Private union: tag at byte 0, c1 at byte 1, c2 at byte 2, pad at byte 3.
    // The uint32_t member enables single-instruction load (ld.local.u32),
    // store (st.local.u32), and comparison (setp.eq.s32) — all critical
    // for the intern scan hot loop. nvcc does not synthesize these from
    // separate fields in complex control flow.
    union {
        struct { Tag _tag; uint8_t _c1; uint8_t _c2; uint8_t _pad; };
        uint32_t _bits;
    };
public:
    Node() = default;
    constexpr Node(Tag tag, int8_t c1, uint8_t c2)
        : _tag(tag), _c1(static_cast<uint8_t>(c1)), _c2(c2), _pad(0) {}

    [[nodiscard]] __forceinline__ constexpr Tag     tag() const { return _tag; }
    [[nodiscard]] __forceinline__ constexpr uint8_t c1()  const { return _c1; }
    [[nodiscard]] __forceinline__ constexpr uint8_t c2()  const { return _c2; }
    [[nodiscard]] __forceinline__ constexpr int8_t  rat() const { return static_cast<int8_t>(_c1); }

    [[nodiscard]] __forceinline__ constexpr bool operator==(Node o) const { return _bits == o._bits; }

    [[nodiscard]] __forceinline__ constexpr FatID to_fat(uint8_t idx) const { return {tag(), idx}; }
};

// --- Per-thread state ---

struct State {
    Node    pool[POOL_SIZE];
    uint8_t pool_size;
    bool    overflow;
};

// --- Pool helpers ---

// Load a child's FatID from a parent node (one pool read).
[[nodiscard]] __forceinline__ __device__ FatID child1_fat(const State& s, Node parent) {
    uint8_t ci = parent.c1();
    return s.pool[ci].to_fat(ci);
}

[[nodiscard]] __forceinline__ __device__ FatID child2_fat(const State& s, Node parent) {
    uint8_t ci = parent.c2();
    return s.pool[ci].to_fat(ci);
}

// --- Initialization ---

__forceinline__ __device__ void init_state(State* s) {
    s->pool[0] = {Tag::UNDEF,  0, 0};
    s->pool[1] = {Tag::RAT,    0, 0};
    s->pool[2] = {Tag::RAT,    1, 0};
    s->pool[3] = {Tag::NEGINF, 0, 0};
    s->pool[4] = {Tag::POSINF, 0, 0};
    s->pool_size = 5;
    s->overflow = false;
}

// --- Allocation + pool-scan interning ---
//
// The pool IS the intern table. Deduplication scans pool[0..pool_size] with
// a single uint32_t comparison per entry.
// This replaces 6 separate intern table structs (486B), halving State size.

// Core intern: scan pool for exact match, allocate if not found.
// Enforces both per-tag (INTERN_CAP) and global (POOL_SIZE) limits.
[[nodiscard]] __forceinline__ __device__ FatID intern(State* s, Tag tag, int8_t c1, uint8_t c2) {
    Node target{tag, c1, c2};
    uint8_t tag_count = 0;
    for (uint8_t i = 0; i < s->pool_size; i++) {
        Node n = s->pool[i];
        if (n == target) return n.to_fat(i);
        if (n.tag() == tag) tag_count++;
    }
    if (tag_count >= INTERN_CAP || s->pool_size >= POOL_SIZE) [[unlikely]] {
        s->overflow = true;
        return UNDEF;
    }
    uint8_t id = s->pool_size++;
    s->pool[id] = target;
    return FatID{tag, id};
}

// --- Tag classification (constexpr, exhaustive switch) ---

[[nodiscard]] __forceinline__ constexpr bool is_unary_tag(Tag t) {
    switch (t) {
        case Tag::EXP: case Tag::LN: case Tag::RECIP: case Tag::VAR: return true;
        case Tag::RAT: case Tag::SUB: case Tag::ADD: case Tag::MUL:
        case Tag::NEGINF: case Tag::POSINF: case Tag::UNDEF: return false;
    }
    __builtin_unreachable();
}

[[nodiscard]] __forceinline__ constexpr bool is_binary_tag(Tag t) {
    switch (t) {
        case Tag::SUB: case Tag::ADD: case Tag::MUL: return true;
        case Tag::VAR: case Tag::RAT: case Tag::EXP: case Tag::LN: case Tag::RECIP:
        case Tag::NEGINF: case Tag::POSINF: case Tag::UNDEF: return false;
    }
    __builtin_unreachable();
}

[[nodiscard]] __forceinline__ constexpr bool is_commutative(Tag t) {
    switch (t) {
        case Tag::ADD: case Tag::MUL: return true;
        case Tag::SUB: return false;
        case Tag::VAR: case Tag::RAT: case Tag::EXP: case Tag::LN: case Tag::RECIP:
        case Tag::NEGINF: case Tag::POSINF: case Tag::UNDEF: return false;
    }
    __builtin_unreachable();
}

// --- Typed intern wrappers ---
//
// Template on Tag so invalid tag/arity combinations are caught at
// compile time. The tag is a template parameter, not a runtime value.

template <Tag tag>
[[nodiscard]] __forceinline__ __device__
FatID intern_unary(State* s, uint8_t c1) {
    static_assert(is_unary_tag(tag), "intern_unary requires a unary tag (EXP, LN, RECIP, VAR)");
    return intern(s, tag, static_cast<int8_t>(c1), 0);
}

template <Tag tag>
[[nodiscard]] __forceinline__ __device__
FatID intern_binary(State* s, FatID c1, FatID c2) {
    static_assert(is_binary_tag(tag), "intern_binary requires a binary tag (SUB, ADD, MUL)");
    uint8_t a = c1.idx(), b = c2.idx();
    if constexpr (is_commutative(tag)) {
        if (a > b) { uint8_t t = a; a = b; b = t; }
    }
    return intern(s, tag, static_cast<int8_t>(a), b);
}

// Intern a rational constant by its int8_t value.
[[nodiscard]] __forceinline__ __device__
FatID intern_rat(State* s, int8_t val) {
    return intern(s, Tag::RAT, val, 0);
}

// --- Safe rat arithmetic ---

[[nodiscard]] __forceinline__ __device__ FatID rat_arith(State* s, int v) {
    if (v < -128 || v > 127) [[unlikely]] { s->overflow = true; return UNDEF; }
    return intern_rat(s, static_cast<int8_t>(v));
}

// =====================================================================
// NORMALIZATION VIA BOUNDED HYLOMORPHISM
//
// The four mutually recursive operations (mul, sub, add, recip) form a
// cycle that the CUDA compiler cannot inline, forcing 12-36 bytes of
// register spills per call via the function ABI (ptxas -v confirmed).
//
// We replace the recursion with a CPS-trampolined recursion scheme:
//
//   ALGEBRA: one non-recursive "step" function per operation. Each
//   inspects its arguments and returns a Decision — either a final
//   result, a tail call, or a sub-computation with a continuation.
//
//   CONTINUATION: a defunctionalized closure capturing "what to do with
//   the result of a sub-computation." Derived by enumerating every
//   non-tail recursive call site in the original code.
//
//   HYLO (trampoline): a single flat loop that drives the algebra,
//   handling tail calls by looping and non-tail calls by pushing
//   continuations onto a fixed-size stack (max depth 2).
//
// This is the defunctionalized CPS transform of the mutual recursion.
// The result is a single __forceinline__ function with zero `call`
// instructions, eliminating all ABI-mandated register spills.
// =====================================================================

// --- Functor: the "one layer" of a normalization computation ---

// Which operation to evaluate (the base functor's constructors).
enum class Alg : uint8_t { RECIP, MUL, SUB, ADD };

// What the algebra decides for one step.
//   Done(v)              — base case, return v (the catamorphism's leaf)
//   Tail(op, a, b)       — tail call: replace current redex (loop)
//   Call(op, a, b, k, s) — non-tail: push continuation k(s), evaluate op(a,b)
struct Decision {
    enum Kind : uint8_t { DONE, TAIL, CALL } kind;
    FatID val;          // DONE: result. TAIL/CALL: arg1.
    FatID arg2;         // TAIL/CALL: arg2 (0 for unary RECIP).
    Alg   alg;          // TAIL/CALL: which algebra to apply.
    uint8_t cont;       // CALL: continuation tag (see Kont below).
    FatID saved;        // CALL: captured variable in the continuation.
};

[[nodiscard]] __forceinline__ constexpr Decision done(FatID v) {
    return {Decision::DONE, v, {}, {}, 0, {}};
}
[[nodiscard]] __forceinline__ constexpr Decision tail(Alg a, FatID x, FatID y = {}) {
    return {Decision::TAIL, x, y, a, 0, {}};
}
[[nodiscard]] __forceinline__ constexpr Decision call(Alg a, FatID x, uint8_t k, FatID saved, FatID y = {}) {
    return {Decision::CALL, x, y, a, k, saved};
}

// --- Continuations (defunctionalized) ---
//
// Each variant is a closure from the CPS transform, representing
// "what to do with the result of a sub-computation."
//
// Derived from the non-tail call sites in the algebras:
//
//   recip(MUL(c1,c2)):     recip(c1) then recip(c2) then mul(ra,rb)
//   sub(0, LN(b)):         recip(c1_b) then ln(r)
//   sub(LN(a), LN(b)):     recip(c1_b) then mul(c1_a, r) then ln(p)
//   sub(SUB(0,x), y):      add(x, y) then sub(0, result)
//   add(LN(a), LN(b)):     mul(c1_a, c1_b) then ln(p)

enum Kont : uint8_t {
    // sym_ln(result). Non-recursive, applied inline during unwind.
    // From: sub(0,LN), sub(LN,LN) after mul, add(LN,LN) after mul.
    K_LN,

    // Tail-call mul(saved, result).
    // From: recip(MUL) after both recip children are computed.
    K_MUL,

    // Compute recip(saved), then push K_MUL(result).
    // From: recip(MUL) after first child's recip is computed.
    // saved=c2, result=recip(c1). Next: recip(c2), then mul(ra, rb).
    K_RECIP_MUL,

    // Push K_LN, then tail-call mul(saved, result).
    // From: sub(LN,LN) after recip(c1_b) is computed.
    // saved=c1_a, result=recip(c1_b). Next: mul(c1_a, r), then ln.
    K_MUL_LN,

    // Tail-call sub(0, result) — negate the result.
    // From: sub(SUB(0,x), y) after computing add(x, y).
    K_NEG,
};

// A continuation frame: the tag + one captured FatID.
struct Frame { uint8_t k; FatID saved; };

// --- Leaves of the recursion scheme (non-recursive, always inlined) ---

[[nodiscard]] __forceinline__ __device__ FatID sym_ln(State* s, FatID x) {
    Tag t = x.tag();
    if (t == Tag::UNDEF || t == Tag::NEGINF) [[unlikely]] return UNDEF;
    if (t == Tag::POSINF) return POSINF;
    uint8_t xi = x.idx();
    Node nx = s->pool[xi];
    if (t == Tag::EXP) return child1_fat(*s, nx);
    if (t == Tag::RAT) {
        int8_t v = nx.rat();
        if (v == 1) return RAT_ZERO;
        if (v == 0) return NEGINF;
        if (v < 0) [[unlikely]] return UNDEF;
    }
    return intern_unary<Tag::LN>(s, xi);
}

[[nodiscard]] __forceinline__ __device__ FatID sym_exp(State* s, FatID x) {
    Tag t = x.tag();
    if (t == Tag::UNDEF) [[unlikely]] return UNDEF;
    if (t == Tag::NEGINF) return RAT_ZERO;
    if (t == Tag::POSINF) return POSINF;
    uint8_t xi = x.idx();
    Node nx = s->pool[xi];
    if (t == Tag::LN) return child1_fat(*s, nx);
    if (t == Tag::RAT && nx.rat() == 0) return RAT_ONE;
    return intern_unary<Tag::EXP>(s, xi);
}

// --- Algebras: non-recursive, one-step normalization ---
//
// Each algebra inspects its arguments (tag dispatch via fat IDs, children
// via packed node loads) and returns a Decision. No function calls to
// other sym_* functions — only Decisions requesting further evaluation.

[[nodiscard]] __forceinline__ __device__ Decision recip_alg(State* s, FatID x) {
    Tag t = x.tag();
    if (t == Tag::UNDEF) [[unlikely]] return done(UNDEF);
    if (t == Tag::NEGINF || t == Tag::POSINF) return done(RAT_ZERO);
    uint8_t xi = x.idx();
    Node nx = s->pool[xi];
    if (t == Tag::RECIP) return done(child1_fat(*s, nx));
    if (t == Tag::RAT) {
        int8_t v = nx.rat();
        if (v == 1 || v == -1) return done(x);
        if (v == 0) [[unlikely]] return done(UNDEF);
    }
    if (t == Tag::MUL) {
        // recip(mul(c1,c2)) → mul(recip(c1), recip(c2))
        return call(Alg::RECIP, child1_fat(*s, nx), K_RECIP_MUL, child2_fat(*s, nx));
    }
    return done(intern_unary<Tag::RECIP>(s, xi));
}

[[nodiscard]] __forceinline__ __device__ Decision mul_alg(State* s, FatID a, FatID b) {
    Tag ta = a.tag(), tb = b.tag();
    if (ta == Tag::UNDEF || tb == Tag::UNDEF) [[unlikely]] return done(UNDEF);
    if (!is_finite(ta) || !is_finite(tb)) [[unlikely]] {
        if (a == RAT_ZERO || b == RAT_ZERO) return done(UNDEF);
        // Determine sign of each factor for sign(a)*sign(b).
        // Finite non-zero: check RAT sign (non-RAT finite are positive
        // since variables and exp/ln/sub/add/mul/recip over positive reals).
        // NEGINF is negative, POSINF is positive.
        bool a_neg = (ta == Tag::NEGINF) ||
                     (ta == Tag::RAT && s->pool[a.idx()].rat() < 0);
        bool b_neg = (tb == Tag::NEGINF) ||
                     (tb == Tag::RAT && s->pool[b.idx()].rat() < 0);
        return done((a_neg != b_neg) ? NEGINF : POSINF);
    }
    uint8_t ai = a.idx(), bi = b.idx();
    Node na = s->pool[ai], nb = s->pool[bi];
    if (ta == Tag::RAT && tb == Tag::RAT)
        return done(rat_arith(s, static_cast<int>(na.rat()) * static_cast<int>(nb.rat())));
    if (a == RAT_ONE) return done(b);
    if (b == RAT_ONE) return done(a);
    if (a == RAT_ZERO || b == RAT_ZERO) return done(RAT_ZERO);
    if (ta == Tag::RAT && na.rat() == -1) return tail(Alg::SUB, RAT_ZERO, b);
    if (tb == Tag::RAT && nb.rat() == -1) return tail(Alg::SUB, RAT_ZERO, a);
    if (ta == Tag::RECIP && na.c1()== bi) return done(RAT_ONE);
    if (tb == Tag::RECIP && nb.c1()== ai) return done(RAT_ONE);
    return done(intern_binary<Tag::MUL>(s, a, b));
}

[[nodiscard]] __forceinline__ __device__ Decision sub_alg(State* s, FatID a, FatID b) {
    Tag ta = a.tag(), tb = b.tag();
    if (ta == Tag::UNDEF || tb == Tag::UNDEF) [[unlikely]] return done(UNDEF);
    if (!is_finite(ta) || !is_finite(tb)) [[unlikely]] {
        if (ta == tb) return done(UNDEF);
        if (tb == Tag::NEGINF) return done(POSINF);
        if (tb == Tag::POSINF) return done(NEGINF);
        if (ta == Tag::POSINF) return done(POSINF);
        return done(NEGINF);
    }
    if (a == b) return done(RAT_ZERO);
    uint8_t ai = a.idx(), bi = b.idx();
    Node na = s->pool[ai], nb = s->pool[bi];
    if (ta == Tag::RAT && tb == Tag::RAT)
        return done(rat_arith(s, static_cast<int>(na.rat()) - static_cast<int>(nb.rat())));
    if (b == RAT_ZERO) return done(a);
    if (a == RAT_ZERO) {
        if (tb == Tag::LN) {
            // sub(0, ln(c)) → ln(recip(c))
            return call(Alg::RECIP, child1_fat(*s, nb), K_LN, {});
        }
        if (tb == Tag::SUB && nb.c1()== RAT_ZERO.idx())
            return done(child2_fat(*s, nb));
    }
    if (tb == Tag::SUB && nb.c1()== RAT_ZERO.idx())
        return tail(Alg::ADD, a, child2_fat(*s, nb));
    if (tb == Tag::SUB && ai == nb.c1())
        return done(child2_fat(*s, nb));
    if (ta == Tag::SUB && na.c1()== bi)
        return tail(Alg::SUB, RAT_ZERO, child2_fat(*s, na));
    if (ta == Tag::SUB && na.c1() == RAT_ZERO.idx()) {
        // sub(SUB(0,x), y) = -x - y = -(x+y) → sub(0, add(x, y))
        return call(Alg::ADD, child2_fat(*s, na), K_NEG, {}, b);
    }
    if (ta == Tag::SUB && tb == Tag::SUB && na.c1() == nb.c1())
        return tail(Alg::SUB, child2_fat(*s, nb), child2_fat(*s, na));
    if (ta == Tag::LN && tb == Tag::LN) {
        // sub(ln(a), ln(b)) → ln(mul(a_child, recip(b_child)))
        FatID c1_a = child1_fat(*s, na);
        FatID c1_b = child1_fat(*s, nb);
        return call(Alg::RECIP, c1_b, K_MUL_LN, c1_a);
    }
    return done(intern_binary<Tag::SUB>(s, a, b));
}

[[nodiscard]] __forceinline__ __device__ Decision add_alg(State* s, FatID a, FatID b) {
    Tag ta = a.tag(), tb = b.tag();
    if (ta == Tag::UNDEF || tb == Tag::UNDEF) [[unlikely]] return done(UNDEF);
    if (!is_finite(ta) || !is_finite(tb)) [[unlikely]] {
        if ((ta == Tag::POSINF && tb == Tag::NEGINF) ||
            (ta == Tag::NEGINF && tb == Tag::POSINF)) return done(UNDEF);
        if (ta == Tag::POSINF || tb == Tag::POSINF) return done(POSINF);
        return done(NEGINF);
    }
    uint8_t ai = a.idx(), bi = b.idx();
    Node na = s->pool[ai], nb = s->pool[bi];
    if (ta == Tag::RAT && tb == Tag::RAT)
        return done(rat_arith(s, static_cast<int>(na.rat()) + static_cast<int>(nb.rat())));
    if (a == RAT_ZERO) return done(b);
    if (b == RAT_ZERO) return done(a);
    // add(SUB(0,x), y) = y - x
    if (ta == Tag::SUB && na.c1() == RAT_ZERO.idx())
        return tail(Alg::SUB, b, child2_fat(*s, na));
    // add(x, SUB(0,y)) = x - y
    if (tb == Tag::SUB && nb.c1() == RAT_ZERO.idx())
        return tail(Alg::SUB, a, child2_fat(*s, nb));
    if (ta == Tag::LN && tb == Tag::LN) {
        // add(ln(a), ln(b)) → ln(mul(a_child, b_child))
        FatID c1_a = child1_fat(*s, na);
        FatID c1_b = child1_fat(*s, nb);
        return call(Alg::MUL, c1_a, K_LN, {}, c1_b);
    }
    // add(x, x) = 2x → mul(2, x)
    if (a == b) return tail(Alg::MUL, intern_rat(s, 2), a);
    return done(intern_binary<Tag::ADD>(s, a, b));
}

// --- Hylo: the trampoline (bounded hylomorphism) ---
//
// A single loop with all algebra functions force-inlined. Drives the
// algebras, eliminates tail calls by looping, and handles non-tail
// calls via an explicit continuation stack.
//
// Stack depth is bounded by MUL nesting depth (≤ INTERN_CAP) plus a
// small constant for sub/add entry points. Sized to INTERN_CAP + 4
// with an overflow guard.

static constexpr int HYLO_STACK_SIZE = INTERN_CAP + 4;

[[nodiscard]] __noinline__ __device__
FatID hylo(State* s, Alg alg, FatID a, FatID b = {}) {
    Frame conts[HYLO_STACK_SIZE];
    int sp = 0;

    for (;;) {
        // --- Apply the algebra for the current redex ---
        Decision d;
        switch (alg) {
            case Alg::RECIP: d = recip_alg(s, a);    break;
            case Alg::MUL:   d = mul_alg(s, a, b);   break;
            case Alg::SUB:   d = sub_alg(s, a, b);   break;
            case Alg::ADD:   d = add_alg(s, a, b);   break;
        }

        if (d.kind == Decision::TAIL) {
            alg = d.alg; a = d.val; b = d.arg2;
            continue;
        }
        if (d.kind == Decision::CALL) {
            if (sp >= HYLO_STACK_SIZE) [[unlikely]] { s->overflow = true; return UNDEF; }
            conts[sp++] = {d.cont, d.saved};
            alg = d.alg; a = d.val; b = d.arg2;
            continue;
        }

        // --- Done: unwind continuation stack ---
        FatID result = d.val;

        while (sp > 0) {
            Frame f = conts[--sp];
            switch (f.k) {
            case K_LN:
                // Apply sym_ln (non-recursive, inlined).
                result = sym_ln(s, result);
                continue;
            case K_MUL:
                // Tail-call mul(saved, result).
                alg = Alg::MUL; a = f.saved; b = result;
                goto step;
            case K_RECIP_MUL:
                // Got ra=result. Push K_MUL(ra), compute recip(saved=c2).
                if (sp >= HYLO_STACK_SIZE) [[unlikely]] { s->overflow = true; return UNDEF; }
                conts[sp++] = {K_MUL, result};
                alg = Alg::RECIP; a = f.saved; b = {};
                goto step;
            case K_MUL_LN:
                // Got r=result. Push K_LN, tail-call mul(saved=c1_a, r).
                if (sp >= HYLO_STACK_SIZE) [[unlikely]] { s->overflow = true; return UNDEF; }
                conts[sp++] = {K_LN, {}};
                alg = Alg::MUL; a = f.saved; b = result;
                goto step;
            case K_NEG:
                // Tail-call sub(0, result) — negate.
                alg = Alg::SUB; a = RAT_ZERO; b = result;
                goto step;
            }
        }
        return result;
    step: continue;
    }
}

// --- Public API: thin wrappers over hylo ---

// Thin wrappers: the compiler will inline these into a direct call to hylo.
[[nodiscard]] __forceinline__ __device__
FatID sym_recip(State* s, FatID x)          { return hylo(s, Alg::RECIP, x); }
[[nodiscard]] __forceinline__ __device__
FatID sym_mul(State* s, FatID a, FatID b)   { return hylo(s, Alg::MUL, a, b); }
[[nodiscard]] __forceinline__ __device__
FatID sym_sub(State* s, FatID a, FatID b)   { return hylo(s, Alg::SUB, a, b); }
[[nodiscard]] __forceinline__ __device__
FatID sym_add(State* s, FatID a, FatID b)   { return hylo(s, Alg::ADD, a, b); }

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

[[nodiscard]] __forceinline__ __device__ FatID build_target(State* s, Target target) {
    FatID v0 = intern_unary<Tag::VAR>(s,0);
    FatID v1;
    switch (target) {
        case Target::EXP:   return sym_exp(s, v0);
        case Target::LN:    return sym_ln(s, v0);
        case Target::NEG:   return sym_sub(s, RAT_ZERO, v0);
        case Target::RECIP: return sym_recip(s, v0);
        case Target::SUB:   v1 = intern_unary<Tag::VAR>(s,1); return sym_sub(s, v0, v1);
        case Target::ADD:   v1 = intern_unary<Tag::VAR>(s,1); return sym_add(s, v0, v1);
        case Target::MUL:   v1 = intern_unary<Tag::VAR>(s,1); return sym_mul(s, v0, v1);
        case Target::DIV:   v1 = intern_unary<Tag::VAR>(s,1); return sym_mul(s, v0, sym_recip(s, v1));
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

[[nodiscard]] __forceinline__ __device__ FatID leaf_to_node(State* s, Leaf leaf) {
    switch (leaf) {
        case Leaf::ONE:        return RAT_ONE;
        case Leaf::VAR0:       return intern_unary<Tag::VAR>(s,0);
        case Leaf::VAR1:       return intern_unary<Tag::VAR>(s,1);
        case Leaf::NEGINF:     return NEGINF;
        case Leaf::NUM_LEAVES_: break;
    }
    __builtin_unreachable();
}

__device__ static constexpr Leaf UNARY_LEAVES[]  = { Leaf::ONE, Leaf::VAR0, Leaf::NEGINF };
__device__ static constexpr Leaf BINARY_LEAVES[] = { Leaf::ONE, Leaf::VAR0, Leaf::VAR1, Leaf::NEGINF };

static constexpr uint32_t MAX_LEAVES = 16;

enum class Arity { UNARY, BINARY };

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

    // For binary targets, assignments_per_shape = 4^num_leaves = 2^(2*num_leaves),
    // so division/modulo can use shift/mask. For unary (3^n), falls back to division.
    uint64_t shape_idx, assign_id;
    if constexpr (ARITY == Arity::BINARY) {
        uint32_t shift = 2 * num_leaves;  // log2(4^num_leaves)
        shape_idx = global_id >> shift;
        assign_id = global_id & ((uint64_t{1} << shift) - 1);
    } else {
        shape_idx = global_id / assignments_per_shape;
        assign_id = global_id % assignments_per_shape;
    }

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
            if (result == UNDEF) [[unlikely]] { stack[0] = UNDEF; break; }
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
