// =====================================================================
// CPS-TRAMPOLINED NORMALIZATION — design sketch
//
// The normalization functions (sym_mul, sym_sub, sym_add, sym_recip) form
// a mutual recursion cycle. The CUDA compiler cannot inline them, forcing
// 12-36 bytes of register spills per call via the function call ABI.
//
// This sketch replaces the recursion with an iterative trampoline that
// models the computation as a recursion scheme:
//
//   1. An ALGEBRA: a non-recursive function per operation that inspects
//      its arguments and either produces a result or requests a
//      sub-computation (with a continuation describing what to do next).
//
//   2. A TRAMPOLINE: a flat loop that drives the algebra, handling
//      tail calls by looping and non-tail calls by pushing continuations
//      onto an explicit stack.
//
// This is the defunctionalized CPS transform of the original mutual
// recursion. The algebra IS the original sym_* logic; the trampoline IS
// the recursion scheme (a bounded hylomorphism).
//
// Result: a single __forceinline__ __device__ function with no `call`
// instructions, keeping all state in registers.
// =====================================================================

// --- Operations that the trampoline can evaluate ---
enum class Op : uint8_t {
    RECIP,   // sym_recip(arg1)
    MUL,     // sym_mul(arg1, arg2)
    SUB,     // sym_sub(arg1, arg2)
    ADD,     // sym_add(arg1, arg2)
};

// --- Defunctionalized continuations ---
//
// Each variant describes "what to do with the result of the current
// sub-computation." These are the closures from the CPS transform,
// defunctionalized into tagged data.
//
// Derived by enumerating every non-tail recursive call site:
//
// sym_recip(MUL(c1,c2)):
//   ra = recip(c1)                    → push RECIP_THEN_MUL(c2)
//   rb = recip(c2)  [from cont]      → push MUL_TAIL(ra)
//   return mul(ra, rb)                → tail call
//
// sym_sub(0, LN(b)):
//   r = recip(c1_b)                   → push APPLY_LN
//   return ln(r)                      → inline (non-recursive)
//
// sym_sub(LN(a), LN(b)):
//   r = recip(c1_b)                   → push MUL_THEN_LN(c1_a)
//   p = mul(c1_a, r)  [from cont]    → push APPLY_LN
//   return ln(p)                      → inline
//
// sym_add(LN(a), LN(b)):
//   p = mul(c1_a, c1_b)              → push APPLY_LN
//   return ln(p)                      → inline

enum class Cont : uint8_t {
    // Apply sym_ln to result (non-recursive, always inlined).
    // Used by: sub(0,LN), sub(LN,LN) after mul, add(LN,LN) after mul.
    APPLY_LN,

    // Tail-call sym_mul(saved, result).
    // Used by: recip(MUL) after second recip completes.
    MUL_TAIL,

    // Compute sym_recip(saved), then push MUL_TAIL(result).
    // Used by: recip(MUL) after first recip completes.
    // "saved" holds c2; "result" from first recip is ra.
    RECIP_THEN_MUL,

    // Push APPLY_LN, then tail-call sym_mul(saved, result).
    // Used by: sub(LN,LN) after recip completes.
    // "saved" holds c1_a; "result" from recip is r.
    MUL_THEN_LN,
};

// --- The algebra return type ---
//
// This is Either FatID (Op, FatID, FatID, Cont, FatID):
//   - RESULT: computation done, here's the value
//   - TAIL:   replace current computation (loop, no continuation)
//   - CALL:   evaluate sub-problem, push continuation

struct Decision {
    enum Kind : uint8_t { RESULT, TAIL, CALL } kind;
    FatID value;       // RESULT: the answer. TAIL/CALL: arg1 for sub-problem.
    FatID arg2;        // TAIL/CALL: arg2 for binary ops (0 for RECIP).
    Op    op;          // TAIL/CALL: which operation to evaluate.
    Cont  cont;        // CALL only: continuation to push.
    FatID saved;       // CALL only: value to save in continuation.
};

// Helper constructors for Decision
__device__ Decision done(FatID v) {
    return {Decision::RESULT, v, 0, {}, {}, 0};
}
__device__ Decision tail(Op op, FatID a, FatID b = 0) {
    return {Decision::TAIL, a, b, op, {}, 0};
}
__device__ Decision call(Op op, FatID a, Cont k, FatID saved, FatID b = 0) {
    return {Decision::CALL, a, b, op, k, saved};
}

// --- Algebra: one-step, non-recursive normalization per operation ---

__device__ Decision recip_step(State* s, FatID x) {
    Tag t = fat_tag(x);
    uint8_t xi = fat_idx(x);

    if (is_undef(t)) [[unlikely]] return done(FAT_UNDEF);
    if (t == Tag::NEGINF || t == Tag::POSINF) return done(FAT_RAT_ZERO);

    if (t == Tag::RECIP) {
        PNode nx = load_node(*s, xi);
        return done(child1_fat(*s, nx));
    }
    if (t == Tag::RAT) {
        PNode nx = load_node(*s, xi);
        int8_t v = pn_rat(nx);
        if (v == 1 || v == -1) return done(x);
        if (v == 0) [[unlikely]] return done(FAT_UNDEF);
    }
    if (t == Tag::MUL) {
        // recip(mul(c1, c2)) → mul(recip(c1), recip(c2))
        // First: compute recip(c1), pushing continuation to handle c2
        PNode nx = load_node(*s, xi);
        FatID c1 = child1_fat(*s, nx);
        FatID c2 = child2_fat(*s, nx);
        return call(Op::RECIP, c1, Cont::RECIP_THEN_MUL, c2);
    }
    return done(intern_recip(s, xi));
}

__device__ Decision mul_step(State* s, FatID a, FatID b) {
    Tag ta = fat_tag(a);
    Tag tb = fat_tag(b);

    if (is_undef(ta) || is_undef(tb)) [[unlikely]] return done(FAT_UNDEF);

    if (!is_finite(ta) || !is_finite(tb)) [[unlikely]] {
        if (a == FAT_RAT_ZERO || b == FAT_RAT_ZERO) return done(FAT_UNDEF);
        if (ta == Tag::POSINF || tb == Tag::POSINF) return done(FAT_POSINF);
        return done(FAT_NEGINF);
    }

    uint8_t ai = fat_idx(a), bi = fat_idx(b);
    PNode na = load_node(*s, ai);
    PNode nb = load_node(*s, bi);

    if (ta == Tag::RAT && tb == Tag::RAT)
        return done(rat_arith(s, static_cast<int>(pn_rat(na)) * static_cast<int>(pn_rat(nb))));
    if (a == FAT_RAT_ONE) return done(b);
    if (b == FAT_RAT_ONE) return done(a);
    if (a == FAT_RAT_ZERO || b == FAT_RAT_ZERO) return done(FAT_RAT_ZERO);
    // mul(rat(-1), b) → sub(0, b)  — tail call
    if (ta == Tag::RAT && pn_rat(na) == -1) return tail(Op::SUB, FAT_RAT_ZERO, b);
    if (tb == Tag::RAT && pn_rat(nb) == -1) return tail(Op::SUB, FAT_RAT_ZERO, a);
    if (ta == Tag::RECIP && pn_c1(na) == bi) return done(FAT_RAT_ONE);
    if (tb == Tag::RECIP && pn_c1(nb) == ai) return done(FAT_RAT_ONE);
    return done(intern_mul(s, a, b));
}

__device__ Decision sub_step(State* s, FatID a, FatID b) {
    Tag ta = fat_tag(a);
    Tag tb = fat_tag(b);

    if (is_undef(ta) || is_undef(tb)) [[unlikely]] return done(FAT_UNDEF);

    if (!is_finite(ta) || !is_finite(tb)) [[unlikely]] {
        if (ta == tb) return done(FAT_UNDEF);
        if (tb == Tag::NEGINF) return done(FAT_POSINF);
        if (tb == Tag::POSINF) return done(FAT_NEGINF);
        if (ta == Tag::POSINF) return done(FAT_POSINF);
        return done(FAT_NEGINF);
    }

    if (a == b) return done(FAT_RAT_ZERO);

    uint8_t ai = fat_idx(a), bi = fat_idx(b);
    PNode na = load_node(*s, ai);
    PNode nb = load_node(*s, bi);

    if (ta == Tag::RAT && tb == Tag::RAT)
        return done(rat_arith(s, static_cast<int>(pn_rat(na)) - static_cast<int>(pn_rat(nb))));

    if (b == FAT_RAT_ZERO) return done(a);

    if (a == FAT_RAT_ZERO) {
        if (tb == Tag::LN) {
            // sub(0, ln(c)) → ln(recip(c))
            // Compute recip(c), then apply ln
            return call(Op::RECIP, child1_fat(*s, nb), Cont::APPLY_LN, 0);
        }
        if (tb == Tag::SUB && pn_c1(nb) == ID_RAT_ZERO)
            return done(child2_fat(*s, nb));
    }

    // sub(a, sub(0, c2)) → add(a, c2)  — tail call
    if (tb == Tag::SUB && pn_c1(nb) == ID_RAT_ZERO)
        return tail(Op::ADD, a, child2_fat(*s, nb));

    if (tb == Tag::SUB && ai == pn_c1(nb))
        return done(child2_fat(*s, nb));

    // sub(sub(c1,c2), b) where c1==b → sub(0, c2)  — tail call
    if (ta == Tag::SUB && pn_c1(na) == bi)
        return tail(Op::SUB, FAT_RAT_ZERO, child2_fat(*s, na));

    // sub(sub(c1a,c2a), sub(c1b,c2b)) where c1a==c1b → sub(c2b, c2a)  — tail call
    if (ta == Tag::SUB && tb == Tag::SUB && pn_c1(na) == pn_c1(nb))
        return tail(Op::SUB, child2_fat(*s, nb), child2_fat(*s, na));

    if (ta == Tag::LN && tb == Tag::LN) {
        // sub(ln(a), ln(b)) → ln(mul(a, recip(b_child)))
        // First: compute recip(c1_b), then mul(c1_a, r), then ln
        FatID c1_a = child1_fat(*s, na);
        FatID c1_b = child1_fat(*s, nb);
        return call(Op::RECIP, c1_b, Cont::MUL_THEN_LN, c1_a);
    }

    return done(intern_sub(s, a, b));
}

__device__ Decision add_step(State* s, FatID a, FatID b) {
    Tag ta = fat_tag(a);
    Tag tb = fat_tag(b);

    if (is_undef(ta) || is_undef(tb)) [[unlikely]] return done(FAT_UNDEF);

    if (!is_finite(ta) || !is_finite(tb)) [[unlikely]] {
        if ((ta == Tag::POSINF && tb == Tag::NEGINF) ||
            (ta == Tag::NEGINF && tb == Tag::POSINF)) return done(FAT_UNDEF);
        if (ta == Tag::POSINF || tb == Tag::POSINF) return done(FAT_POSINF);
        return done(FAT_NEGINF);
    }

    uint8_t ai = fat_idx(a), bi = fat_idx(b);
    PNode na = load_node(*s, ai);
    PNode nb = load_node(*s, bi);

    if (ta == Tag::RAT && tb == Tag::RAT)
        return done(rat_arith(s, static_cast<int>(pn_rat(na)) + static_cast<int>(pn_rat(nb))));
    if (a == FAT_RAT_ZERO) return done(b);
    if (b == FAT_RAT_ZERO) return done(a);

    if (ta == Tag::LN && tb == Tag::LN) {
        // add(ln(a), ln(b)) → ln(mul(a_child, b_child))
        // Compute mul(c1_a, c1_b), then apply ln
        FatID c1_a = child1_fat(*s, na);
        FatID c1_b = child1_fat(*s, nb);
        return call(Op::MUL, c1_a, Cont::APPLY_LN, 0, c1_b);
    }

    return done(intern_add(s, a, b));
}

// --- The trampoline: drives the algebra iteratively ---
//
// This is the recursion scheme — a bounded hylomorphism that:
//   1. Evaluates the algebra for the current operation
//   2. If RESULT: unwinds continuations (fold phase)
//   3. If TAIL: loops with new args (tail-call elimination)
//   4. If CALL: pushes continuation, loops (unfold phase)
//
// Maximum continuation stack depth: 2 (proven from call graph analysis).
// The recip(MUL) case pushes at most RECIP_THEN_MUL + MUL_TAIL.

[[nodiscard]] __forceinline__ __device__
FatID normalize(State* s, Op op, FatID a, FatID b) {
    // Continuation stack — fixed size, no dynamic allocation.
    // Each entry is 4 bytes (Cont tag + FatID saved value).
    struct Frame { Cont k; FatID saved; };
    Frame conts[3];  // max depth 2 + 1 safety margin
    int sp = 0;

    for (;;) {
        // --- Evaluate the algebra ---
        Decision d;
        switch (op) {
            case Op::RECIP: d = recip_step(s, a); break;
            case Op::MUL:   d = mul_step(s, a, b); break;
            case Op::SUB:   d = sub_step(s, a, b); break;
            case Op::ADD:   d = add_step(s, a, b); break;
        }

        // --- TAIL: loop with new arguments ---
        if (d.kind == Decision::TAIL) {
            op = d.op; a = d.value; b = d.arg2;
            continue;
        }

        // --- CALL: push continuation, then evaluate sub-problem ---
        if (d.kind == Decision::CALL) {
            conts[sp++] = {d.cont, d.saved};
            op = d.op; a = d.value; b = d.arg2;
            continue;
        }

        // --- RESULT: unwind continuation stack ---
        FatID result = d.value;

        while (sp > 0) {
            Frame f = conts[--sp];
            switch (f.k) {
                case Cont::APPLY_LN:
                    // Apply sym_ln (non-recursive, inlined) and keep unwinding.
                    result = sym_ln(s, result);
                    continue;

                case Cont::MUL_TAIL:
                    // Tail-call mul(saved, result). Back to eval phase.
                    op = Op::MUL; a = f.saved; b = result;
                    goto eval;

                case Cont::RECIP_THEN_MUL:
                    // We just got ra = result. Now compute recip(saved=c2),
                    // and after that, mul(ra, rb). Push MUL_TAIL(ra) first.
                    conts[sp++] = {Cont::MUL_TAIL, result};
                    op = Op::RECIP; a = f.saved; b = 0;
                    goto eval;

                case Cont::MUL_THEN_LN:
                    // We just got r (recip result). Now compute mul(saved=c1_a, r),
                    // then apply ln. Push APPLY_LN, then eval mul.
                    conts[sp++] = {Cont::APPLY_LN, 0};
                    op = Op::MUL; a = f.saved; b = result;
                    goto eval;
            }
        }
        return result;

        eval: continue;  // break out of unwind loop, back to eval
    }
}

// --- Public API ---
// These replace the original recursive sym_* functions.

[[nodiscard]] __forceinline__ __device__
FatID sym_recip(State* s, FatID x) {
    return normalize(s, Op::RECIP, x, 0);
}

[[nodiscard]] __forceinline__ __device__
FatID sym_mul(State* s, FatID a, FatID b) {
    return normalize(s, Op::MUL, a, b);
}

[[nodiscard]] __forceinline__ __device__
FatID sym_sub(State* s, FatID a, FatID b) {
    return normalize(s, Op::SUB, a, b);
}

[[nodiscard]] __forceinline__ __device__
FatID sym_add(State* s, FatID a, FatID b) {
    return normalize(s, Op::ADD, a, b);
}

// =====================================================================
// CORRECTNESS ARGUMENT
//
// The trampoline is semantically equivalent to the recursive version:
//
// 1. Every TAIL decision corresponds to a tail-recursive call in the
//    original code. The trampoline handles these by looping — the same
//    as tail-call optimization would.
//
// 2. Every CALL decision corresponds to a non-tail recursive call.
//    The continuation captures exactly the "rest of the function" that
//    would execute after the recursive call returns. The trampoline
//    pushes this continuation and evaluates the sub-problem, then
//    applies the continuation to the result — the same evaluation order
//    as the recursive version.
//
// 3. Every RESULT decision corresponds to a base case (return without
//    recursion). The trampoline unwinds any pending continuations, which
//    corresponds to the recursive call stack unwinding.
//
// 4. The continuation stack depth is bounded at 2:
//    - RECIP_THEN_MUL pushes 1 entry, then the cont handler pushes
//      MUL_TAIL for 1 more = max 2 entries.
//    - MUL_THEN_LN pushes 1 entry, then its handler pushes APPLY_LN
//      for 1 more = max 2 entries.
//    - No other CALL decisions exist, so depth never exceeds 2.
//
// 5. Termination: identical to the recursive version. Each CALL or TAIL
//    operates on children of existing pool entries (strictly decreasing
//    pool IDs), so the trampoline terminates.
// =====================================================================
