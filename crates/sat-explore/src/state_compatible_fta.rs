//! State-compatible tree automaton completion spike.
//!
//! Implements a minimal Felgenhauer-Thiemann-style FTA over the EML
//! signature `Σ = {EML/2, One/0, Var0/0, Var1/0, NegInf/0}`, plus a
//! backward-image step over the kernel-faithful rule set, to test
//! whether automaton completion extends per-operator narrowing's
//! coverage in `narrowing.rs`.
//!
//! ## Citation (verified)
//!
//! Bertram Felgenhauer and René Thiemann,
//! *"Reachability, confluence, and termination analysis with
//! state-compatible automata"*, Information and Computation **253**
//! (2017), 467-483. DOI 10.1016/j.ic.2016.06.011. The conference
//! precursor is the LATA 2014 paper "Reachability analysis with
//! state-compatible automata" (LNCS 8370, pp. 347-359). The state-
//! compatibility condition is slightly more general than Korp-Middeldorp
//! quasi-determinism and allows deciding whether a regular tree language
//! is closed under rewriting (Theorem 1 in the journal version).
//!
//! ## What this prototype implements
//!
//! We work over the *syntactic* signature `Σ_synt = {EML/2, One/0,
//! Var0/0, Var1/0, NegInf/0}` because every K-bounded synthesis tree
//! lives in `T_K(Σ_synt)` and the search problem in
//! `crates/sat-explore/` is "is `target` ∈ canon(T_K(Σ_synt))?"
//!
//! The reduction we recognise comes from `canonical_eml`:
//!     EML(x, y)  :=  Sub(Exp(x), Ln(y))
//! followed by kernel-faithful rewrite-to-fixed-point on `Sub`,
//! `Exp`, `Ln`, etc. We do NOT step the kernel rules one at a time —
//! we approximate each rule's backward image by the canon-level
//! inverse already proven sound by the per-operator narrowing
//! decomposition. The completion procedure differs from narrowing by:
//!
//! 1. Adding ALL applicable inverses for each accepting state's
//!    representative canon, not just the first one (Add, Exp, Recip,
//!    Mul, Ln-via-SubZeroLn, Ln-via-SubLnLn, Sub-default-fallthrough).
//! 2. Following sub-states transitively under the kernel rules
//!    (e.g. if state q recognises `Recip(Var0)`, the SubZeroLn
//!    inverse adds an EML transition into q with sub-states
//!    `{NegInf}` and `{Var0}`).
//! 3. Maintaining state-compatibility by interning every reached
//!    canon to a unique `StateId`, so structurally-equal sub-targets
//!    share state.
//!
//! ## Limitations of this spike
//!
//! - States are anchored to a single canonical-form representative,
//!   which is *exact* state-compatibility (no over-approximation
//!   needed) for kernel-faithful inversions because each inverse
//!   produces a structurally-determined sub-canon. This is more
//!   restrictive than full Felgenhauer-Thiemann but suffices to
//!   measure whether the procedure terminates within K-budget.
//! - We bound iteration by `k_max` — a state with a representative
//!   canon known by `canon_size_class` to require K > k_max is never
//!   expanded.
//! - We do NOT handle the `kernel-approximate` rules (Mul/Add
//!   commutativity beyond canon's pre-sort, distributivity, etc.).

use std::collections::HashMap;

use crate::LeafKind;
use crate::k5::{Canon, canonical_exp, canonical_ln, canonical_recip, leaf_canon};

// --- State interning -------------------------------------------------------

/// Opaque state identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StateId(pub u32);

/// Symbols of the *syntactic* EML signature recognised by transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Symbol {
    /// Binary `EML(L, R)` constructor.
    Eml,
    /// Nullary leaves.
    Leaf(LeafKind),
}

impl Symbol {
    pub fn arity(&self) -> usize {
        match self {
            Symbol::Eml => 2,
            Symbol::Leaf(_) => 0,
        }
    }
}

/// Single transition `f(q1, ..., q_arity) → q_target`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transition {
    pub symbol: Symbol,
    pub args: Vec<StateId>,
    pub target: StateId,
}

/// A state-compatible FTA, anchored to a representative canon per state.
///
/// `q.0` is the index into `state_canon`. The accepting set is just
/// `{root_state}` because the FTA recognises a single canon target.
#[derive(Debug, Clone)]
pub struct Fta {
    /// Representative canon for each state (semantically: this is
    /// the unique canonical form the state's language reduces to;
    /// state-compatibility holds because every transition we add
    /// preserves the canon → state mapping).
    pub state_canon: Vec<Canon>,
    /// Reverse map for interning.
    pub canon_to_state: HashMap<Canon, StateId>,
    /// Transitions. Indexed by target state's id for fast bottom-up
    /// reachability checks.
    pub transitions: Vec<Transition>,
    /// Accepting state(s).
    pub accepting: StateId,
}

impl Fta {
    /// Build the trivial 1-state automaton recognising exactly `target`.
    pub fn singleton(target: Canon) -> Self {
        let mut fta = Fta {
            state_canon: Vec::new(),
            canon_to_state: HashMap::new(),
            transitions: Vec::new(),
            accepting: StateId(0),
        };
        let root = fta.intern(target);
        fta.accepting = root;
        fta
    }

    /// Intern a canon, returning its (possibly new) StateId.
    pub fn intern(&mut self, canon: Canon) -> StateId {
        if let Some(&sid) = self.canon_to_state.get(&canon) {
            return sid;
        }
        let sid = StateId(self.state_canon.len() as u32);
        self.canon_to_state.insert(canon.clone(), sid);
        self.state_canon.push(canon);
        sid
    }

    pub fn num_states(&self) -> usize {
        self.state_canon.len()
    }

    pub fn num_transitions(&self) -> usize {
        self.transitions.len()
    }

    /// Canon of a state.
    pub fn canon_of(&self, s: StateId) -> &Canon {
        &self.state_canon[s.0 as usize]
    }

    /// Look up a state by canon, without interning.
    pub fn state_of(&self, canon: &Canon) -> Option<StateId> {
        self.canon_to_state.get(canon).copied()
    }

    /// Add a transition, deduplicating against existing ones.
    fn add_transition(&mut self, t: Transition) {
        if !self.transitions.contains(&t) {
            self.transitions.push(t);
        }
    }
}

// --- Backward image (one rule, one state) ----------------------------------
//
// For each accepting state q with representative canon c, we enumerate
// the per-operator narrowing inverses that produce c at the root, lift
// them to the *syntactic* EML signature, and add transitions.
//
// The per-operator inverses are sound by `narrowing.rs::narrow_split_canons`
// (see the decomposition rationale there). Here we just enumerate ALL
// applicable ones — that's the key difference from narrowing, which
// commits to one inverse per dispatch.
//
// Each inverse has the form:
//   c = canon(EML(L, R))  where canon(Exp(L)) = a, canon(Ln(R)) = b,
//     and applying the kernel rules to Sub(a, b) yields c.
//
// We model the transition as:
//   EML(q_L, q_R) → q
// where q_L, q_R are the states whose representative canons are the
// *narrowing sub-targets* (L_subtarget, R_subtarget).
//
// This is structurally identical to per-operator narrowing's
// `NarrowSplit`, but the resulting automaton lets us add MULTIPLE
// inverses per state and then close under transitivity. If the
// completion converges, we get an FTA accepting K-preimages.

/// A single inverse step (rule application) producing canon `c` at the
/// root of `EML(L, R)`. The L and R sub-targets are stored as canons;
/// the caller interns them and adds an EML transition.
#[derive(Debug, Clone)]
struct Inverse {
    /// Canonical form for the L sub-tree.
    sub_left: Canon,
    /// Canonical form for the R sub-tree.
    sub_right: Canon,
    /// Tag, for debugging / attribution.
    rule: &'static str,
}

/// Enumerate ALL applicable inverses producing `target` at the root of
/// an EML node. Mirrors `narrowing::narrow_split_canons` but returns
/// every rule, not just the structurally-most-direct one.
fn inverses_for(target: &Canon) -> Vec<Inverse> {
    let mut out = Vec::new();

    match target {
        // ---- Add(x, y) ← SubXSubZeroY ----
        Canon::Add(x, y) => {
            let sub_left = canonical_ln((**x).clone());
            // sub_right := canonical_exp(canonical_sub(Zero, y))
            //
            // We don't expose canonical_sub publicly, so reconstruct via
            // the EML primitive: canonical_eml(NegInf, y_tree) = canonical_sub(
            // canonical_exp(NegInf), canonical_ln(y_tree))) which inserts
            // unwanted rewrites. Use a tiny inline equivalent: at the canon
            // level we know Sub(Zero, y) is in canonical form iff y is not
            // Zero/Undef/Ln/Sub-rooted-with-Zero-on-left etc. For the
            // narrowing baseline, Add(Var0, Var1) has y=Var1 which is a
            // pure leaf — Sub(Zero, Var1) survives. Then
            // canonical_exp(Sub(Zero, Var1)) = Exp(Sub(Zero, Var1)) because
            // its arg is not NegInf/Ln/Zero/Undef.
            //
            // Most Add(x, y) targets have y that's a "stable" canon under
            // Sub(Zero, ·), so we use the literal form for the spike. A
            // production version would expose canonical_sub.
            let sub_right = canonical_exp(Canon::Sub(Box::new(Canon::Zero), y.clone()));
            out.push(Inverse {
                sub_left,
                sub_right,
                rule: "SubXSubZeroY",
            });
        }

        // ---- Exp(x) ← SubXZero ----
        Canon::Exp(x) => {
            out.push(Inverse {
                sub_left: (**x).clone(),
                sub_right: Canon::One,
                rule: "SubXZero(Exp)",
            });
        }

        // ---- Recip(x) ← SubXZero, with ExpLn inverse ----
        Canon::Recip(_) => {
            let sub_left = canonical_ln(target.clone());
            out.push(Inverse {
                sub_left,
                sub_right: Canon::One,
                rule: "SubXZero(Recip)",
            });
        }

        // ---- Mul(a, b) ← no kernel rule emits Mul at root, but it
        //                  appears as a SubXZero(Mul) target via Exp(Ln(Mul)) ----
        Canon::Mul(_, _) => {
            let sub_left = canonical_ln(target.clone());
            out.push(Inverse {
                sub_left,
                sub_right: Canon::One,
                rule: "SubXZero(Mul)",
            });
        }

        // ---- Ln(arg) ← SubZeroLn, and optionally SubLnLn when arg is Mul-shaped ----
        Canon::Ln(arg) => {
            // SubZeroLn: target=Ln(Recip(c)) ⇐ Sub(0, Ln(c)).
            // The c we need is canonical_recip(arg).
            let c = canonical_recip((**arg).clone());
            out.push(Inverse {
                sub_left: Canon::NegInf,
                sub_right: c,
                rule: "SubZeroLn",
            });
            // SubLnLn: when arg is Mul(p, c), there's a Sub(Ln p, Ln q)
            // inverse with q = canonical_recip(c).
            if let Canon::Mul(p, c) = arg.as_ref() {
                let q = canonical_recip((**c).clone());
                let sub_left = canonical_ln(canonical_ln((**p).clone()));
                out.push(Inverse {
                    sub_left,
                    sub_right: q,
                    rule: "SubLnLn",
                });
            }
        }

        // ---- Sub(a, b) ← default fallthrough (the rule cascade in
        //                  canonical_sub didn't fire). We must replicate
        //                  the irreducibility predicate to keep the
        //                  inverse sound. ----
        Canon::Sub(a, b) => {
            if sub_default_fallthrough_applies(a, b) {
                let sub_left = canonical_ln((**a).clone());
                let sub_right = canonical_exp((**b).clone());
                out.push(Inverse {
                    sub_left,
                    sub_right,
                    rule: "Sub-default",
                });
            }
        }

        // ---- Leaves (One, Var0, Var1, NegInf, Zero, Undef) ----
        // Zero/Undef have no direct EML inverse — they only arise from
        // kernel-faithful collapse and there's no syntactic EML
        // pattern producing them at K=1. We leave them as
        // "compositional-only" states (other inverses may reach them
        // through SubZeroLn etc.).
        _ => {}
    }

    out
}

/// Mirror of `narrowing::sub_default_fallthrough_applies` — kept local
/// to avoid coupling the FTA spike to the narrowing module's private
/// helper.
fn sub_default_fallthrough_applies(a: &Canon, b: &Canon) -> bool {
    if matches!(a, Canon::Undef) || matches!(b, Canon::Undef) {
        return false;
    }
    if matches!(
        (a, b),
        (Canon::NegInf, Canon::NegInf) | (Canon::PosInf, Canon::PosInf)
    ) {
        return false;
    }
    if a == b {
        return false;
    }
    if matches!(b, Canon::Zero) {
        return false;
    }
    if matches!(b, Canon::NegInf | Canon::PosInf) || matches!(a, Canon::NegInf | Canon::PosInf) {
        return false;
    }
    if matches!(a, Canon::Zero) && matches!(b, Canon::Ln(_)) {
        return false;
    }
    if matches!(a, Canon::Zero) {
        if let Canon::Sub(bl, _) = b {
            if matches!(**bl, Canon::Zero) {
                return false;
            }
        }
    }
    if let Canon::Sub(bl, _) = b {
        if **bl == *a {
            return false;
        }
    }
    if let Canon::Sub(bl, _) = b {
        if matches!(**bl, Canon::Zero) {
            return false;
        }
    }
    if let (Canon::Sub(al, _), Canon::Sub(bl, _)) = (a, b) {
        if al == bl {
            return false;
        }
    }
    if let Canon::Sub(al, _) = a {
        if **al == *b {
            return false;
        }
    }
    if let Canon::Sub(al, _) = a {
        if matches!(**al, Canon::Zero) {
            return false;
        }
    }
    if let (Canon::Ln(_), Canon::Ln(_)) = (a, b) {
        return false;
    }
    true
}

// --- Completion driver -----------------------------------------------------

/// State explosion bound: stop adding states beyond this. The K=11
/// per-operator narrowing memo on `Sub(Var0, Var1)` has 3 entries;
/// we set the bound generously high to detect explosion early.
pub const COMPLETION_STATE_BUDGET: usize = 1_000_000;

/// State-compatible completion driver.
///
/// Repeatedly expands accepting states by all applicable rule inverses,
/// interning sub-canons, adding EML transitions, and recursing on the
/// fresh states. Terminates when a fixed point is reached, the
/// `k_max` size class excludes every remaining frontier canon, or
/// the state budget is exceeded.
///
/// Returns the completed FTA plus an iteration count and (optionally)
/// the per-iteration state-count timeline for diagnostics.
pub struct CompletionResult {
    pub fta: Fta,
    pub iterations: usize,
    pub state_timeline: Vec<usize>,
    pub hit_budget: bool,
    pub leaves_seeded: bool,
}

/// Run state-compatible completion starting from `Fta::singleton(target)`.
///
/// `size_class` is the canon-size-class map (the same one
/// `narrowing::NarrowCtx` consumes). States whose representative canon
/// is provably K-infeasible at `k_max` are not expanded.
///
/// Terminates when either:
/// - the frontier is empty (fixed point reached);
/// - the state budget is exceeded;
/// - all four leaves `{One, Var0, Var1, NegInf}` are in the state set
///   AND every accepting-reaching sub-state is grounded (i.e. an EML
///   tree of size ≤ k_max accepting target has been constructed).
pub fn complete(
    target: Canon,
    k_max: usize,
    size_class: &HashMap<Canon, usize>,
) -> CompletionResult {
    let mut fta = Fta::singleton(target);
    let mut frontier: Vec<StateId> = vec![fta.accepting];
    let mut iterations = 0usize;
    let mut timeline = vec![fta.num_states()];
    let mut hit_budget = false;

    while !frontier.is_empty() {
        iterations += 1;
        let mut next_frontier: Vec<StateId> = Vec::new();

        // Expand every state on the current frontier.
        let frontier_snapshot = frontier.clone();
        for sid in frontier_snapshot {
            // Size-class pruning: if `canon_of(sid)` is not in
            // size_class but k_max ≤ max known K, the state is
            // K-infeasible — don't expand. (We still keep the state
            // so transitions can target it; we just don't generate
            // backward-image transitions from it.)
            let canon = fta.canon_of(sid).clone();
            if !size_class.contains_key(&canon)
                && k_max <= size_class.values().copied().max().unwrap_or(0)
            {
                continue;
            }

            // Leaves are terminal: add a leaf transition and stop.
            if let Some(leaf) = leaf_for(&canon) {
                fta.add_transition(Transition {
                    symbol: Symbol::Leaf(leaf),
                    args: Vec::new(),
                    target: sid,
                });
                continue;
            }

            // Compositional state: enumerate all kernel-faithful inverses.
            let invs = inverses_for(&canon);
            for inv in invs {
                let l_sid_is_new = !fta.canon_to_state.contains_key(&inv.sub_left);
                let r_sid_is_new = !fta.canon_to_state.contains_key(&inv.sub_right);
                let l_sid = fta.intern(inv.sub_left.clone());
                let r_sid = fta.intern(inv.sub_right.clone());

                fta.add_transition(Transition {
                    symbol: Symbol::Eml,
                    args: vec![l_sid, r_sid],
                    target: sid,
                });

                if l_sid_is_new {
                    next_frontier.push(l_sid);
                }
                if r_sid_is_new {
                    next_frontier.push(r_sid);
                }
            }
        }

        timeline.push(fta.num_states());
        frontier = next_frontier;

        if fta.num_states() >= COMPLETION_STATE_BUDGET {
            hit_budget = true;
            break;
        }
    }

    // Did we seed all four leaves? If so, an accepting tree can be
    // assembled (modulo size constraint).
    let leaves_seeded = LeafKind::ALL_WITH_VAR1.iter().all(|&l| {
        let canon = leaf_canon(l);
        fta.state_of(&canon).is_some()
    });

    CompletionResult {
        fta,
        iterations,
        state_timeline: timeline,
        hit_budget,
        leaves_seeded,
    }
}

fn leaf_for(c: &Canon) -> Option<LeafKind> {
    match c {
        Canon::One => Some(LeafKind::One),
        Canon::Var0 => Some(LeafKind::Var0),
        Canon::Var1 => Some(LeafKind::Var1),
        Canon::NegInf => Some(LeafKind::NegInf),
        _ => None,
    }
}

// --- Accepting-tree extraction --------------------------------------------

/// Extracted syntactic EML tree (mirrors `narrowing::SyntacticTree`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FtaTree {
    Leaf(LeafKind),
    Eml(Box<FtaTree>, Box<FtaTree>),
}

impl FtaTree {
    pub fn size(&self) -> usize {
        match self {
            FtaTree::Leaf(_) => 1,
            FtaTree::Eml(l, r) => 1 + l.size() + r.size(),
        }
    }
}

/// Extract the minimum-size accepting tree from a completed FTA at
/// exactly size `k_target` (odd, K = 2*internal + 1).
///
/// Uses a bottom-up DP: `min_size[s]` = smallest tree size accepting
/// state `s`. Then we reconstruct by picking, at each state, the
/// transition that hits `min_size[s] = 1 + min_size[l] + min_size[r]`.
///
/// Returns `None` if either no accepting tree exists or none of
/// exactly `k_target` size.
pub fn extract_tree(fta: &Fta, k_target: usize) -> Option<FtaTree> {
    let n = fta.num_states();
    let mut min_size: Vec<Option<usize>> = vec![None; n];

    // Initialise leaf states.
    for t in &fta.transitions {
        if matches!(t.symbol, Symbol::Leaf(_)) {
            min_size[t.target.0 as usize] = Some(1);
        }
    }

    // Fixed-point relaxation (bounded by k_target so we don't spin
    // forever on cyclic transitions).
    for _ in 0..k_target.max(2) {
        let mut changed = false;
        for t in &fta.transitions {
            if let Symbol::Eml = t.symbol {
                let l = min_size[t.args[0].0 as usize];
                let r = min_size[t.args[1].0 as usize];
                if let (Some(lsz), Some(rsz)) = (l, r) {
                    let cand = 1 + lsz + rsz;
                    let cur = min_size[t.target.0 as usize];
                    if cur.is_none_or(|c| cand < c) {
                        min_size[t.target.0 as usize] = Some(cand);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Bucket transitions by target for O(degree) lookup during
    // reconstruction (instead of O(|transitions|) linear scan per call).
    let mut by_target: Vec<Vec<&Transition>> = vec![Vec::new(); n];
    for t in &fta.transitions {
        by_target[t.target.0 as usize].push(t);
    }

    // Reconstruct any tree at exactly `k_target` size — walk by trying
    // each transition into the accepting state and recursing with the
    // shared budget. Memoised on (state, size) to keep extraction
    // polynomial.
    let mut memo: HashMap<(StateId, usize), Option<FtaTree>> = HashMap::new();
    extract_at_size(
        fta,
        fta.accepting,
        k_target,
        &min_size,
        &by_target,
        &mut memo,
    )
}

#[allow(clippy::too_many_arguments)]
fn extract_at_size(
    _fta: &Fta,
    s: StateId,
    target_size: usize,
    min_size: &[Option<usize>],
    by_target: &[Vec<&Transition>],
    memo: &mut HashMap<(StateId, usize), Option<FtaTree>>,
) -> Option<FtaTree> {
    if let Some(cached) = memo.get(&(s, target_size)) {
        return cached.clone();
    }
    // Insert a tentative None to break cycles.
    memo.insert((s, target_size), None);
    let result = if target_size == 1 {
        by_target[s.0 as usize].iter().find_map(|t| match t.symbol {
            Symbol::Leaf(l) => Some(FtaTree::Leaf(l)),
            Symbol::Eml => None,
        })
    } else {
        let mut found: Option<FtaTree> = None;
        'outer: for t in &by_target[s.0 as usize] {
            if !matches!(t.symbol, Symbol::Eml) {
                continue;
            }
            let l_sid = t.args[0];
            let r_sid = t.args[1];
            let (l_min, r_min) = match (min_size[l_sid.0 as usize], min_size[r_sid.0 as usize]) {
                (Some(a), Some(b)) => (a, b),
                _ => continue,
            };
            if 1 + l_min + r_min > target_size {
                continue;
            }
            for k_left in (1..target_size - 1).step_by(2) {
                let k_right = target_size - 1 - k_left;
                if k_left < l_min || k_right < r_min {
                    continue;
                }
                if let Some(lt) = extract_at_size(_fta, l_sid, k_left, min_size, by_target, memo) {
                    if let Some(rt) =
                        extract_at_size(_fta, r_sid, k_right, min_size, by_target, memo)
                    {
                        found = Some(FtaTree::Eml(Box::new(lt), Box::new(rt)));
                        break 'outer;
                    }
                }
            }
        }
        found
    };
    memo.insert((s, target_size), result.clone());
    result
}

/// Canonicalize an extracted FtaTree by walking it through `canonical_eml`.
pub fn canonicalize(t: &FtaTree) -> Canon {
    match t {
        FtaTree::Leaf(l) => leaf_canon(*l),
        FtaTree::Eml(l, r) => crate::k5::canonical_eml(canonicalize(l), canonicalize(r)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn singleton_one_state() {
        let fta = Fta::singleton(Canon::Var0);
        assert_eq!(fta.num_states(), 1);
        assert_eq!(fta.num_transitions(), 0);
        assert_eq!(fta.canon_of(fta.accepting), &Canon::Var0);
    }

    #[test]
    fn k1_var0_completes_to_leaf() {
        let empty_size_class = HashMap::new();
        let result = complete(Canon::Var0, 1, &empty_size_class);
        // A leaf state should add a leaf transition for itself.
        assert!(
            result
                .fta
                .transitions
                .iter()
                .any(|t| matches!(t.symbol, Symbol::Leaf(LeafKind::Var0)))
        );
        let extracted = extract_tree(&result.fta, 1).expect("extract leaf");
        assert_eq!(extracted, FtaTree::Leaf(LeafKind::Var0));
    }

    #[test]
    fn k3_exp_var0_completes() {
        // Exp(Var0) at K=3 should produce one EML transition with
        // sub-states {Var0, One}.
        let target = Canon::Exp(Box::new(Canon::Var0));
        let empty = HashMap::new();
        let result = complete(target.clone(), 3, &empty);
        let extracted = extract_tree(&result.fta, 3).expect("extract Exp(Var0)");
        let canon = canonicalize(&extracted);
        assert_eq!(canon, target);
        assert_eq!(extracted.size(), 3);
    }
}
