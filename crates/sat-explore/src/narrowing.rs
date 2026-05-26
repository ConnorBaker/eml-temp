//! Narrowing class-change synthesis (round-14 follow-on).
//!
//! Implements `narrow(target, K)` — a recursive, memoized decomposition
//! from canonical-form targets to syntactic EML trees of exact size K,
//! exploiting the per-operator narrowing structure verified by
//! `tests/per_operator_narrowing_decomposition.rs`.
//!
//! ## The decomposition
//!
//! Every synthesis tree is built from `Eml(L, R)` and the four leaves
//! `{One, Var0, Var1, NegInf}`. Canonicalization `EML(L, R) := Sub(Exp L, Ln R)`
//! plus the kernel-faithful rules in `crates/sat-explore/src/k5.rs::canonical_*`
//! determine which canonical form each syntactic tree maps to.
//!
//! For root operators with a UNIQUE rule producing them, narrowing inverts
//! the rule structurally, deriving sub-targets that must themselves be
//! synthesized recursively:
//!
//! - `Add(x, y)` ← `Sub(x', Sub(0, y'))` with `x' = Exp(L_canon)` and
//!   `Sub(0, y') = Ln(R_canon)`. Working backward through canonicalization:
//!   `L_canon = Ln(x)` (so `canon(Exp(Ln(x))) = x` via ExpLn) and
//!   `R_canon = Exp(Sub(0, y))` (so `canon(Ln(Exp(Sub(0, y)))) = Sub(0, y)`
//!   via LnExp).  Sub-problems: `narrow(Ln(x), K_left) × narrow(Exp(Sub(0, y)), K_right)`.
//! - `Exp(x)` ← outer Sub collapses via SubXZero with `R = One`:
//!   `narrow(x, K_left) × narrow(One, 1)`.
//! - `Recip(x)` ← outer Sub collapses via SubXZero with `L_canon = Recip(x)`,
//!   so we narrow `Ln(Recip(x))` as the L sub-target:
//!   `narrow(Ln(Recip(x)), K_left) × narrow(One, 1)`.
//! - `Mul(x, y)` ← same structure as Recip (no kernel rule has Mul-rooted RHS):
//!   `narrow(Ln(Mul(x, y)), K_left) × narrow(One, 1)`.
//! - `Ln(arg)` — TWO candidate inverses, tried in order:
//!   (A) SubZeroLn-inverse: `L = NegInf` (so `canon(Exp(NegInf)) = Zero`),
//!       `R` synthesizes `canonical_recip(arg)` (so SubZeroLn fires and
//!       returns `canonical_ln(canonical_recip(canonical_recip(arg))) =
//!       canonical_ln(arg) = Ln(arg)`).
//!   (B) SubLnLn-inverse (only when `arg = Mul(p, c)`): `L_canon = Ln(Ln(p))`
//!       (so `canon(Exp(L)) = Ln(p)` via ExpLn), `R_canon = canonical_recip(c)`
//!       (so `canonical_ln(R_canon) = Ln(canonical_recip(c))`, then SubLnLn
//!       fires giving `Ln(Mul(p, canonical_recip(canonical_recip(c)))) = Ln(Mul(p, c)) = Ln(arg)`).
//!   The K=11 Ln(Var0) test gates (A); the K=17 Mul test (through the
//!   inner `Ln(Mul(...))` recursion) gates (B).
//! - `Sub(a, b)` ← default-fallthrough `canonical_sub` (no inner Sub rule
//!   fires). Working backward via ExpLn / LnExp:
//!   `canon(Exp L) = a  ⇒  L = Ln(a)`;
//!   `canon(Ln R) = b  ⇒  R = Exp(b)`.
//!   Sub-problems: `narrow(Ln(a), K_left) × narrow(Exp(b), K_right)`.
//!
//!   This is the unique inverse only when no other `canonical_sub` rule
//!   would fire on `(canon(Exp L), canon(Ln R)) = (a, b)`. The
//!   `sub_default_fallthrough_applies` predicate enforces the
//!   "irreducibility constraint" of Aguirre-Escobar-Sapiña arXiv:2307.06348:
//!   reject a candidate narrowing step whose preimage would canonicalize
//!   to something other than the target. For Sub-rooted targets that fail
//!   the predicate (e.g. `Sub(0, Ln(_))` would fire `SubZeroLn`), Sub
//!   narrowing returns None and the caller falls back to enumeration.
//!
//! When all listed inverses fail (or return empty for Zero/Undef/leaves at K>1),
//! `narrow_impl` falls back to brute-force enumeration of all syntactic
//! trees of size `k_max` searching for one canonicalizing to the target.
//!
//! Leaves at K=1: return a Leaf tree directly when target ∈ {One, Var0, Var1, NegInf}.

use std::collections::HashMap;

use crate::LeafKind;
use crate::k5::{Canon, canonical_eml, leaf_canon};
use crate::k11::CATALAN;

// --- Syntactic tree --------------------------------------------------------

/// A syntactic EML tree of exact size K. Counts leaves AND internal `Eml`
/// nodes (an Eml has cost 1, a leaf has cost 1). A K=1 tree is a single
/// leaf; a K=3 tree is `Eml(leaf, leaf)`; etc.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SyntacticTree {
    Leaf(LeafKind),
    Eml(Box<SyntacticTree>, Box<SyntacticTree>),
}

impl SyntacticTree {
    /// Total cost (1 per leaf, 1 per Eml node; sum to a count of all nodes).
    pub fn size(&self) -> usize {
        match self {
            SyntacticTree::Leaf(_) => 1,
            SyntacticTree::Eml(l, r) => 1 + l.size() + r.size(),
        }
    }

    /// Canonicalize the syntactic tree by walking it and applying
    /// `canonical_eml` at every internal node — same canonicalizer as
    /// `build_tree_from_id` and `build_k15_canon`.
    pub fn canonicalize(&self) -> Canon {
        match self {
            SyntacticTree::Leaf(l) => leaf_canon(*l),
            SyntacticTree::Eml(l, r) => canonical_eml(l.canonicalize(), r.canonicalize()),
        }
    }
}

// --- Enumeration fallback --------------------------------------------------

/// Brute-force enumeration K cutoff. Trees with K ≤ this are enumerated
/// directly rather than recursively narrowed; sub-problems below this
/// threshold are resolved by enumeration too.
///
/// K=9 gives 14 × 4^5 = 14,336 candidate trees per call — well under a
/// millisecond. The cap is chosen so the K=15 Add path's two K=7 sub-
/// problems hit enumeration directly without re-narrowing.
const ENUM_THRESHOLD: usize = 9;

/// Recursively build a syntactic tree of a given (internal count, shape ID)
/// from a flat slice of leaves, returning the tree + the unconsumed leaves.
/// Mirrors `build_tree_from_id` from k11.rs but produces a `SyntacticTree`
/// instead of a `Canon`.
fn build_syntactic<'a>(
    internal: usize,
    shape_id: usize,
    leaves: &'a [LeafKind],
) -> (SyntacticTree, &'a [LeafKind]) {
    if internal == 0 {
        return (SyntacticTree::Leaf(leaves[0]), &leaves[1..]);
    }
    let mut id = shape_id;
    for left_internal in 0..internal {
        let right_internal = internal - 1 - left_internal;
        let left_count = CATALAN[left_internal];
        let right_count = CATALAN[right_internal];
        let block = left_count * right_count;
        if id < block {
            let left_sub_id = id / right_count;
            let right_sub_id = id % right_count;
            let (left_tree, rest) = build_syntactic(left_internal, left_sub_id, leaves);
            let (right_tree, rest2) = build_syntactic(right_internal, right_sub_id, rest);
            return (
                SyntacticTree::Eml(Box::new(left_tree), Box::new(right_tree)),
                rest2,
            );
        }
        id -= block;
    }
    panic!("shape_id {shape_id} out of range for internal={internal}");
}

/// Enumerate every syntactic tree of exact size K and return the first one
/// canonicalizing to `target`. Returns None when no such tree exists.
fn enumerate_for_canon(k_max: usize, target: &Canon) -> Option<SyntacticTree> {
    if k_max == 1 {
        return leaf_for(target).map(SyntacticTree::Leaf);
    }
    if k_max % 2 == 0 {
        return None;
    }
    let internal = (k_max - 1) / 2;
    if internal >= CATALAN.len() {
        return None;
    }
    let shapes = CATALAN[internal];
    let leaves_n = internal + 1;
    let alpha = &LeafKind::ALL_WITH_VAR1;
    let alpha_len = alpha.len();
    let combos = alpha_len.pow(leaves_n as u32);
    let mut leaf_seq = vec![LeafKind::One; leaves_n];
    for s_idx in 0..shapes {
        for counter in 0..combos {
            let mut t = counter;
            for pos in 0..leaves_n {
                leaf_seq[pos] = alpha[t % alpha_len];
                t /= alpha_len;
            }
            // Canonicalize via the same path build_tree_from_id uses.
            let (canon, rest) = crate::k11::build_tree_from_id(internal, s_idx, &leaf_seq);
            debug_assert!(rest.is_empty());
            if &canon == target {
                let (tree, rest2) = build_syntactic(internal, s_idx, &leaf_seq);
                debug_assert!(rest2.is_empty());
                return Some(tree);
            }
        }
    }
    None
}

// --- Narrowing -------------------------------------------------------------

/// Memo key for `narrow`: (target canon, K_required).
type MemoKey = (Canon, usize);

/// Memo value: `Some(tree)` on success, `None` for proven failure.
type MemoVal = Option<SyntacticTree>;

/// Recursive narrowing memo. The caller's `narrow_with_stats` records
/// the table size at termination so we can gauge fan-out.
pub struct NarrowCtx<'a> {
    pub size_class: &'a HashMap<Canon, usize>,
    pub memo: HashMap<MemoKey, MemoVal>,
    trace_enabled: bool,
    trace: Vec<NarrowEvent>,
    /// Lazy-cached largest K covered by `size_class` (max value in the map).
    /// Computed on first use because iterating ~10⁶-10⁷ HashMap entries to
    /// compute `max()` adds ~1-30 ms; we only need this for the fast-fail
    /// path. `None` = not yet computed; `Some(k)` = cached.
    size_class_max_k: std::cell::Cell<Option<usize>>,
}

impl<'a> NarrowCtx<'a> {
    pub fn new(size_class: &'a HashMap<Canon, usize>) -> Self {
        Self {
            size_class,
            memo: HashMap::new(),
            trace_enabled: false,
            trace: Vec::new(),
            size_class_max_k: std::cell::Cell::new(None),
        }
    }

    /// Enable in-memory trace collection for audit/prototype runs.
    ///
    /// Tracing is disabled by default and does not affect narrowing semantics.
    pub fn enable_trace(&mut self) {
        self.trace_enabled = true;
    }

    /// Events recorded since this context was created or `clear_trace` ran.
    pub fn trace(&self) -> &[NarrowEvent] {
        &self.trace
    }

    /// Drop all currently recorded trace events.
    pub fn clear_trace(&mut self) {
        self.trace.clear();
    }

    fn emit(&mut self, build: impl FnOnce() -> NarrowEvent) {
        if self.trace_enabled {
            self.trace.push(build());
        }
    }

    /// Lazy accessor for the size_class's max K. The first call iterates
    /// the HashMap; subsequent calls return the cached value.
    fn size_class_max_k(&self) -> usize {
        if let Some(k) = self.size_class_max_k.get() {
            return k;
        }
        let k = self.size_class.values().copied().max().unwrap_or(0);
        self.size_class_max_k.set(Some(k));
        k
    }

    /// Top-level entry point. Returns `Some(tree)` iff a syntactic
    /// EML tree of EXACTLY size `k_max` canonicalizes to `target`.
    pub fn narrow(&mut self, target: &Canon, k_max: usize) -> Option<SyntacticTree> {
        if let Some(v) = self.memo.get(&(target.clone(), k_max)).cloned() {
            self.emit(|| NarrowEvent::MemoHit {
                target: target.clone(),
                k: k_max,
                success: v.is_some(),
            });
            return v;
        }
        self.emit(|| NarrowEvent::Enter {
            target: target.clone(),
            k: k_max,
        });
        // Insert a tentative None to break cycles (no cycles can actually
        // arise in well-formed narrowing — every recursive call strictly
        // decreases K — but the guard keeps the memo total).
        self.memo.insert((target.clone(), k_max), None);
        let result = self.narrow_impl(target, k_max);
        self.memo.insert((target.clone(), k_max), result.clone());
        result
    }

    fn narrow_impl(&mut self, target: &Canon, k_max: usize) -> Option<SyntacticTree> {
        // K=1 base case: only the four leaf canons are reachable.
        if k_max == 1 {
            let result = leaf_for(target).map(SyntacticTree::Leaf);
            self.emit(|| NarrowEvent::BaseLeaf {
                target: target.clone(),
                k: k_max,
                success: result.is_some(),
            });
            return result;
        }

        // K must be odd (every Eml adds 2 to the leaf count: K = 2*internal+1).
        if k_max % 2 == 0 {
            self.emit(|| NarrowEvent::RejectEvenK {
                target: target.clone(),
                k: k_max,
            });
            return None;
        }

        // Size-class completeness fast-fail: if `k_max ≤ size_class_max_k`
        // and `target` is NOT in `size_class`, the target is provably
        // K-infeasible at this K (its K-min exceeds the size_class coverage).
        // This avoids multi-second K=11/13/15 fallback enumerations on
        // genuinely-infeasible sub-targets (e.g. Ln(Mul(Var0,Var1)) at K=15
        // when its kernel-faithful K-min is 19; see
        // `tests/narrowing_k17_mul.rs`).
        //
        // The check is structured to skip `size_class_max_k()` (a HashMap
        // iteration on first call) when the cheaper `contains_key` short-
        // circuits. For feasible targets the size_class lookup succeeds
        // immediately, avoiding the max-K computation entirely — preserves
        // the sub-millisecond K=15 Add wall-clock.
        if !self.size_class.contains_key(target) && k_max <= self.size_class_max_k() {
            let covered_k = self.size_class_max_k();
            self.emit(|| NarrowEvent::SizeClassFastFail {
                target: target.clone(),
                k: k_max,
                covered_k,
            });
            return None;
        }

        // Brute-force enumeration for small K. Below this threshold the
        // search space is small enough that enumerating all syntactic trees
        // is faster than recursive narrowing (and crucially: enumeration
        // handles the rules-with-free-variables cases like SubXSubXY that
        // recursive narrowing can't invert).
        //
        // K=7 has 5 × 4^4 = 1280 trees; K=9 has 14 × 4^5 = 14336. Both
        // canonicalize in microseconds total.
        if k_max <= ENUM_THRESHOLD {
            return self.enumerate_with_trace(k_max, target, EnumReason::Threshold);
        }

        // Compute candidate (sub_left, sub_right) splits per root operator.
        // Most operators have a single canonical inverse, but Ln-rooted
        // targets that match the SubLnLn output shape `Ln(Mul(p, Recip(q)))`
        // have a second inverse via the SubLnLn rule; we try both. Returning
        // a Vec keeps the architecture extensible to other multi-inverse
        // cases (Recip-via-RecipRecip, etc.) without further refactoring.
        let splits = narrow_split_canons(target);
        if splits.is_empty() {
            // No safe structural inverse; fall back to enumeration.
            let reason = match target {
                Canon::Sub(a, b) if !sub_default_fallthrough_applies(a, b) => {
                    EnumReason::RejectedIrreducibility
                }
                _ => EnumReason::NoStructuralInverse,
            };
            return self.enumerate_with_trace(k_max, target, reason);
        }

        for split in &splits {
            self.emit(|| NarrowEvent::SplitGenerated {
                target: target.clone(),
                k: k_max,
                rule: split.rule,
                sub_left: split.sub_left.clone(),
                sub_right: split.sub_right.clone(),
                split_kind: split.k_split_kind,
            });
            // Determine k_left, k_right per split.
            //
            // For unique-rule operators with a "filler" leaf (Exp/Recip/Mul/Ln):
            //   one side is K=1 (the leaf), the other is K=k_max-2.
            //
            // For Add and SubLnLn-inverse (both sides carry info), size_class
            // tells us which K each side lives at. When both sub-targets are
            // in size_class and their K's + 1 == k_max, that's the K-minimal
            // split. Otherwise we enumerate (k_left, k_right) with k_left +
            // k_right = k_max - 1.
            let assembled_opt: Option<SyntacticTree> = match split.k_split_kind {
                NarrowSplitKind::LeftK1 => self.try_fixed_split(target, split, 1, k_max - 2, k_max),
                NarrowSplitKind::RightK1 => {
                    self.try_fixed_split(target, split, k_max - 2, 1, k_max)
                }
                NarrowSplitKind::BothCarry => self.try_both_carry_split(target, split, k_max),
            };

            if let Some(tree) = assembled_opt {
                return Some(tree);
            }
        }

        // All structural inverses failed. Enumeration as a safety net is only
        // affordable for K ≤ ENUM_THRESHOLD (already handled above) and small
        // overshoots: K=11 = 172k trees, K=13 = 2.1M. For K ≥ 15 enumeration
        // costs >10s/call and the result is reliably None for any target
        // outside the kernel-faithful K-feasible space (e.g. Mul(Var0,Var1)
        // at K=17). Bounding the enumeration cap to K ≤ 13 keeps the safety
        // net for legitimate recursion shortfalls while preventing the
        // 255 s pathology observed in `tests/narrowing_k17_mul.rs` when the
        // structural inverses correctly determine infeasibility.
        const ENUM_FALLBACK_CAP: usize = 13;
        if k_max <= ENUM_FALLBACK_CAP {
            self.enumerate_with_trace(k_max, target, EnumReason::SafetyNet)
        } else {
            None
        }
    }

    fn enumerate_with_trace(
        &mut self,
        k_max: usize,
        target: &Canon,
        reason: EnumReason,
    ) -> Option<SyntacticTree> {
        self.emit(|| NarrowEvent::EnumerateStart {
            target: target.clone(),
            k: k_max,
            reason,
        });
        let result = enumerate_for_canon(k_max, target);
        self.emit(|| NarrowEvent::EnumerateDone {
            target: target.clone(),
            k: k_max,
            reason,
            success: result.is_some(),
        });
        result
    }

    /// Helper: try a split with fixed `k_left`/`k_right`, returning the
    /// assembled Eml tree iff both children narrow.
    fn try_fixed_split(
        &mut self,
        target: &Canon,
        split: &NarrowSplit,
        k_left: usize,
        k_right: usize,
        k_max: usize,
    ) -> Option<SyntacticTree> {
        debug_assert_eq!(k_left + k_right + 1, k_max);

        // Sub-target pre-pruning via size_class: bail out if a sub-target's
        // K-minimal size already exceeds the budget. (Cheap; avoids work.)
        if let Some(&k_first) = self.size_class.get(&split.sub_left) {
            if k_first > k_left {
                self.emit(|| NarrowEvent::BudgetPruned {
                    target: target.clone(),
                    k: k_max,
                    rule: split.rule,
                    side: NarrowSide::Left,
                    child_target: split.sub_left.clone(),
                    child_k: k_left,
                    known_min: k_first,
                });
                return None;
            }
        }
        if let Some(&k_first) = self.size_class.get(&split.sub_right) {
            if k_first > k_right {
                self.emit(|| NarrowEvent::BudgetPruned {
                    target: target.clone(),
                    k: k_max,
                    rule: split.rule,
                    side: NarrowSide::Right,
                    child_target: split.sub_right.clone(),
                    child_k: k_right,
                    known_min: k_first,
                });
                return None;
            }
        }

        let left_tree = self.narrow(&split.sub_left, k_left);
        self.emit(|| NarrowEvent::ChildResult {
            target: target.clone(),
            k: k_max,
            rule: split.rule,
            side: NarrowSide::Left,
            child_target: split.sub_left.clone(),
            child_k: k_left,
            success: left_tree.is_some(),
        });
        let left_tree = left_tree?;

        let right_tree = self.narrow(&split.sub_right, k_right);
        self.emit(|| NarrowEvent::ChildResult {
            target: target.clone(),
            k: k_max,
            rule: split.rule,
            side: NarrowSide::Right,
            child_target: split.sub_right.clone(),
            child_k: k_right,
            success: right_tree.is_some(),
        });
        let right_tree = right_tree?;

        let assembled = SyntacticTree::Eml(Box::new(left_tree), Box::new(right_tree));
        debug_assert_eq!(assembled.size(), k_max);
        self.emit(|| NarrowEvent::Assemble {
            target: target.clone(),
            k: k_max,
            rule: split.rule,
            success: true,
        });
        Some(assembled)
    }

    /// Helper: BothCarry split — try size_class-informed assignment first,
    /// then enumerate (k_left, k_right) pairs as a fallback.
    fn try_both_carry_split(
        &mut self,
        target: &Canon,
        split: &NarrowSplit,
        k_max: usize,
    ) -> Option<SyntacticTree> {
        // Size_class-informed split: if both sub-targets are in size_class
        // and their K's + 1 == k_max, narrow at exactly those K's.
        let kl_min = self.size_class.get(&split.sub_left).copied();
        let kr_min = self.size_class.get(&split.sub_right).copied();
        if let (Some(kl), Some(kr)) = (kl_min, kr_min) {
            if kl + kr + 1 == k_max {
                let left_tree = self.narrow(&split.sub_left, kl);
                self.emit(|| NarrowEvent::ChildResult {
                    target: target.clone(),
                    k: k_max,
                    rule: split.rule,
                    side: NarrowSide::Left,
                    child_target: split.sub_left.clone(),
                    child_k: kl,
                    success: left_tree.is_some(),
                });
                if let Some(lt) = left_tree {
                    let right_tree = self.narrow(&split.sub_right, kr);
                    self.emit(|| NarrowEvent::ChildResult {
                        target: target.clone(),
                        k: k_max,
                        rule: split.rule,
                        side: NarrowSide::Right,
                        child_target: split.sub_right.clone(),
                        child_k: kr,
                        success: right_tree.is_some(),
                    });
                    if let Some(rt) = right_tree {
                        let assembled = SyntacticTree::Eml(Box::new(lt), Box::new(rt));
                        debug_assert_eq!(assembled.size(), k_max);
                        self.emit(|| NarrowEvent::Assemble {
                            target: target.clone(),
                            k: k_max,
                            rule: split.rule,
                            success: true,
                        });
                        return Some(assembled);
                    }
                }
            }
            // K-minimal sum disagrees with k_max — caller may try another
            // structural inverse, so don't short-circuit None here.
        }
        // Brute-force pair enumeration (only when size_class is incomplete
        // or kl + kr + 1 ≠ k_max; cost = k_max/2 narrow() calls per child).
        for kl in (1..k_max - 1).step_by(2) {
            let kr = k_max - 1 - kl;
            let left_tree = self.narrow(&split.sub_left, kl);
            self.emit(|| NarrowEvent::ChildResult {
                target: target.clone(),
                k: k_max,
                rule: split.rule,
                side: NarrowSide::Left,
                child_target: split.sub_left.clone(),
                child_k: kl,
                success: left_tree.is_some(),
            });
            if let Some(lt) = left_tree {
                let right_tree = self.narrow(&split.sub_right, kr);
                self.emit(|| NarrowEvent::ChildResult {
                    target: target.clone(),
                    k: k_max,
                    rule: split.rule,
                    side: NarrowSide::Right,
                    child_target: split.sub_right.clone(),
                    child_k: kr,
                    success: right_tree.is_some(),
                });
                if let Some(rt) = right_tree {
                    let assembled = SyntacticTree::Eml(Box::new(lt), Box::new(rt));
                    debug_assert_eq!(assembled.size(), k_max);
                    self.emit(|| NarrowEvent::Assemble {
                        target: target.clone(),
                        k: k_max,
                        rule: split.rule,
                        success: true,
                    });
                    return Some(assembled);
                }
            }
        }
        None
    }
}

/// Why a narrowing run used exact enumeration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum EnumReason {
    /// Target is at or below the configured small-K enumeration threshold.
    Threshold,
    /// No structural inverse exists for the target root/operator shape.
    NoStructuralInverse,
    /// A candidate inverse exists syntactically, but irreducibility rejected it
    /// because that preimage would canonicalize through another rule.
    RejectedIrreducibility,
    /// Structural inverses failed and the safety-net cap still allows
    /// enumeration.
    SafetyNet,
}

/// Side of an EML child subgoal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NarrowSide {
    Left,
    Right,
}

/// Structural inverse rule used by narrowing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NarrowRule {
    AddSubXSubZeroY,
    ExpSubXZero,
    RecipSubXZero,
    MulViaLn,
    LnSubZeroLn,
    LnSubLnLn,
    SubDefaultFallthrough,
}

/// Whether the narrowing split puts the filler leaf on the left, right, or
/// neither (Add — both children carry information).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NarrowSplitKind {
    /// k_left = 1 (filler leaf), k_right = k_max - 2.
    LeftK1,
    /// k_right = 1 (filler leaf), k_left = k_max - 2.
    RightK1,
    /// Both children carry information; K split is determined by size_class.
    BothCarry,
}

/// What we derived from a unique-rule narrowing step. K split is decided
/// in `narrow_impl` using `k_split_kind`.
struct NarrowSplit {
    rule: NarrowRule,
    sub_left: Canon,
    sub_right: Canon,
    k_split_kind: NarrowSplitKind,
}

/// Trace event emitted by `NarrowCtx` when tracing is enabled.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum NarrowEvent {
    Enter {
        target: Canon,
        k: usize,
    },
    MemoHit {
        target: Canon,
        k: usize,
        success: bool,
    },
    BaseLeaf {
        target: Canon,
        k: usize,
        success: bool,
    },
    RejectEvenK {
        target: Canon,
        k: usize,
    },
    SizeClassFastFail {
        target: Canon,
        k: usize,
        covered_k: usize,
    },
    EnumerateStart {
        target: Canon,
        k: usize,
        reason: EnumReason,
    },
    EnumerateDone {
        target: Canon,
        k: usize,
        reason: EnumReason,
        success: bool,
    },
    SplitGenerated {
        target: Canon,
        k: usize,
        rule: NarrowRule,
        sub_left: Canon,
        sub_right: Canon,
        split_kind: NarrowSplitKind,
    },
    BudgetPruned {
        target: Canon,
        k: usize,
        rule: NarrowRule,
        side: NarrowSide,
        child_target: Canon,
        child_k: usize,
        known_min: usize,
    },
    ChildResult {
        target: Canon,
        k: usize,
        rule: NarrowRule,
        side: NarrowSide,
        child_target: Canon,
        child_k: usize,
        success: bool,
    },
    Assemble {
        target: Canon,
        k: usize,
        rule: NarrowRule,
        success: bool,
    },
}

/// Irreducibility constraint for the Sub default-fallthrough narrowing:
/// return true iff `canonical_sub(a, b)` would return `Sub(a, b)` literally
/// (no rewrite rule fires).
///
/// Mirrors the rule cascade in `crates/sat-explore/src/k5.rs::canonical_sub`.
/// When any of the 10 non-default rules would fire on `(a, b)`, default
/// inversion is unsound (the actual preimage would canonicalize to a
/// different shape), so we reject the narrowing step and let the caller
/// fall back to enumeration. This is exactly the irreducibility constraint
/// from Aguirre-Escobar-Sapiña arXiv:2307.06348 §3: only narrow when the
/// resulting term is in canonical form for the target rewrite system.
fn sub_default_fallthrough_applies(a: &Canon, b: &Canon) -> bool {
    // SubUndefPropagation
    if matches!(a, Canon::Undef) || matches!(b, Canon::Undef) {
        return false;
    }
    // SubNegInfNegInf / SubPosInfPosInf
    if matches!(
        (a, b),
        (Canon::NegInf, Canon::NegInf) | (Canon::PosInf, Canon::PosInf)
    ) {
        return false;
    }
    // SubSelf
    if a == b {
        return false;
    }
    // SubXZero
    if matches!(b, Canon::Zero) {
        return false;
    }
    // SubXNegInf / SubXPosInf / SubPosInfX / SubNegInfX
    if matches!(b, Canon::NegInf | Canon::PosInf) || matches!(a, Canon::NegInf | Canon::PosInf) {
        return false;
    }
    // SubZeroLn: a=Zero, b=Ln(_)
    if matches!(a, Canon::Zero) {
        if matches!(b, Canon::Ln(_)) {
            return false;
        }
    }
    // SubZeroSubZeroX: a=Zero, b=Sub(Zero, _)
    if matches!(a, Canon::Zero) {
        if let Canon::Sub(bl, _) = b {
            if matches!(**bl, Canon::Zero) {
                return false;
            }
        }
    }
    // SubXSubXY: b=Sub(a, _)
    if let Canon::Sub(bl, _) = b {
        if **bl == *a {
            return false;
        }
    }
    // SubXSubZeroY: b=Sub(Zero, _)
    if let Canon::Sub(bl, _) = b {
        if matches!(**bl, Canon::Zero) {
            return false;
        }
    }
    // SubSubXYSubXZ: both Sub sharing left child
    if let (Canon::Sub(al, _), Canon::Sub(bl, _)) = (a, b) {
        if al == bl {
            return false;
        }
    }
    // SubSubXYX: a=Sub(x, y), b=x
    if let Canon::Sub(al, _) = a {
        if **al == *b {
            return false;
        }
    }
    // SubSubZeroYC: a=Sub(Zero, _)
    if let Canon::Sub(al, _) = a {
        if matches!(**al, Canon::Zero) {
            return false;
        }
    }
    // SubLnLn: both Ln
    if let (Canon::Ln(_), Canon::Ln(_)) = (a, b) {
        return false;
    }
    true
}

/// Map a canonical form to its leaf alphabet kind. Returns None when
/// `c` is not a syntactic-tree leaf (e.g. `Zero`, `Undef`, or compound).
fn leaf_for(c: &Canon) -> Option<LeafKind> {
    match c {
        Canon::One => Some(LeafKind::One),
        Canon::Var0 => Some(LeafKind::Var0),
        Canon::Var1 => Some(LeafKind::Var1),
        Canon::NegInf => Some(LeafKind::NegInf),
        _ => None,
    }
}

/// Per-root-operator narrowing inverses. Returns one or more candidate
/// `(sub_left, sub_right, k_split_kind)` decompositions, ordered by
/// preference (the structurally most direct inverse first). Most operators
/// have exactly one inverse, but Ln-rooted targets matching the SubLnLn
/// output shape `Ln(Mul(p, Recip(q)))` (or equivalent) have a SECONDARY
/// SubLnLn-inverse — the SubZeroLn-inverse is tried first, SubLnLn second.
///
/// Returns an empty vector for:
/// - Zero, Undef (multi-rule sources, no narrowable structural shape)
/// - Sub-rooted targets where `sub_default_fallthrough_applies` is false
///   (non-default canonical_sub rule applies, so default-inverse is unsound)
fn narrow_split_canons(target: &Canon) -> Vec<NarrowSplit> {
    match target {
        // ---- Add: unique rule SubXSubZeroY ----
        // canon(Exp L) = x  ⇒  L synthesizes Ln(x) (via ExpLn)
        // canon(Ln R) = Sub(0, y)  ⇒  R synthesizes Exp(Sub(0, y)) (via LnExp)
        // Both children carry information; size_class determines the K split.
        Canon::Add(x, y) => {
            let sub_left = Canon::Ln(x.clone());
            let sub_right = Canon::Exp(Box::new(Canon::Sub(Box::new(Canon::Zero), y.clone())));
            vec![NarrowSplit {
                rule: NarrowRule::AddSubXSubZeroY,
                sub_left,
                sub_right,
                k_split_kind: NarrowSplitKind::BothCarry,
            }]
        }

        // ---- Exp: outer Sub collapses via SubXZero (right=Zero, so R=One) ----
        // canon(Exp L) = Exp(x)  ⇒  L synthesizes x directly.
        // R synthesizes One (K=1).
        Canon::Exp(x) => vec![NarrowSplit {
            rule: NarrowRule::ExpSubXZero,
            sub_left: (**x).clone(),
            sub_right: Canon::One,
            k_split_kind: NarrowSplitKind::RightK1,
        }],

        // ---- Recip: outer Sub collapses via SubXZero with canon(Exp L) = Recip(x) ----
        // Working backward via ExpLn: L synthesizes Ln(Recip(x)).
        Canon::Recip(x) => {
            let sub_left = Canon::Ln(Box::new(Canon::Recip(x.clone())));
            vec![NarrowSplit {
                rule: NarrowRule::RecipSubXZero,
                sub_left,
                sub_right: Canon::One,
                k_split_kind: NarrowSplitKind::RightK1,
            }]
        }

        // ---- Mul: no kernel rule has Mul at RHS root. ----
        // Mul at the root means canon(Exp L) = Mul(.,.), so L synthesizes
        // Ln(Mul(.,.)) via ExpLn.
        Canon::Mul(_, _) => {
            let sub_left = Canon::Ln(Box::new(target.clone()));
            vec![NarrowSplit {
                rule: NarrowRule::MulViaLn,
                sub_left,
                sub_right: Canon::One,
                k_split_kind: NarrowSplitKind::RightK1,
            }]
        }

        // ---- Ln(arg): two possible inverses ----
        //
        // Inverse A (SubZeroLn): L=NegInf, R synthesizes c such that
        // canonical_recip(c) = arg. By the canon-level involution of
        // canonical_recip:
        //   - arg = Recip(inner)  ⇒  c = inner
        //   - arg ≠ Recip(_)       ⇒  c = Recip(arg)
        //
        // Inverse B (SubLnLn): when arg matches the SubLnLn output shape
        // `Mul(p, Recip(q))`, we can synthesize Sub(Ln p, Ln q) → Ln(Mul p (Recip q)).
        // That requires L_canon = Ln(Ln(p)) (so canon(Exp(L)) = Ln(p) via ExpLn)
        // and R_canon = q (so canonical_ln(q) = Ln(q)). Both children carry
        // information; size_class picks the K split.
        //
        // Generalizing: ANY arg of the form Mul(p, c) can come from SubLnLn
        // if we set Recip(q) = c (so q = canonical_recip(c)). When c is
        // Recip(inner), q = inner; otherwise q = Recip(c). This covers
        // every Mul-shaped Ln argument.
        //
        // The K=11 Ln test (`tests/narrowing_k11_ln.rs`) regresses the
        // SubZeroLn path. The K=17 Mul test (`tests/narrowing_k17_mul.rs`)
        // regresses the SubLnLn path (the K=17 Mul tree in reductions.csv
        // routes through SubLnLn at an internal node).
        Canon::Ln(arg) => {
            let mut splits = Vec::with_capacity(2);

            // Inverse A: SubZeroLn-inverse.
            let sub_right_a = match arg.as_ref() {
                Canon::Recip(inner) => (**inner).clone(),
                _ => Canon::Recip(arg.clone()),
            };
            splits.push(NarrowSplit {
                rule: NarrowRule::LnSubZeroLn,
                sub_left: Canon::NegInf,
                sub_right: sub_right_a,
                k_split_kind: NarrowSplitKind::LeftK1,
            });

            // Inverse B: SubLnLn-inverse. Only fires when arg is Mul(p, c)-shaped.
            if let Canon::Mul(p, c) = arg.as_ref() {
                let q = match c.as_ref() {
                    Canon::Recip(inner) => (**inner).clone(),
                    _ => Canon::Recip(c.clone()),
                };
                let sub_left_b = Canon::Ln(Box::new(Canon::Ln(p.clone())));
                splits.push(NarrowSplit {
                    rule: NarrowRule::LnSubLnLn,
                    sub_left: sub_left_b,
                    sub_right: q,
                    k_split_kind: NarrowSplitKind::BothCarry,
                });
            }

            splits
        }

        // ---- Sub: default-fallthrough inversion ----
        // 7 source rules can produce Sub-rooted output; we invert only
        // the default-fallthrough (no inner canonical_sub rule fires) case
        // and use the irreducibility predicate to filter out targets that
        // would have been produced by one of the other 6 rules.
        //
        // Default fallthrough: target Sub(a, b) ← `Sub(canon(Exp L), canon(Ln R))`
        // with no rule firing. canon(Exp L) = a needs L = Ln(a) (via ExpLn,
        // when a is not Exp/NegInf/Zero/Ln/Undef shaped); canon(Ln R) = b
        // needs R = Exp(b) (via LnExp, when b is not One/Exp/NegInf/Zero/Undef).
        // Both children carry information; size_class picks the K split.
        Canon::Sub(a, b) => {
            if !sub_default_fallthrough_applies(a, b) {
                return Vec::new(); // non-default rule applies; defer to enumeration
            }
            let sub_left = Canon::Ln(a.clone());
            let sub_right = Canon::Exp(b.clone());
            vec![NarrowSplit {
                rule: NarrowRule::SubDefaultFallthrough,
                sub_left,
                sub_right,
                k_split_kind: NarrowSplitKind::BothCarry,
            }]
        }

        // ---- Leaves: only K=1 (handled before reaching this fn). ----
        // Zero/Undef at K>=3: multi-rule, defer.
        Canon::One
        | Canon::Var0
        | Canon::Var1
        | Canon::NegInf
        | Canon::PosInf
        | Canon::Zero
        | Canon::Undef => Vec::new(),
    }
}

/// Convenience: run narrowing and verify the result.
///
/// Returns `(tree, memo_size)` on success.
pub fn narrow_with_verify(
    target: &Canon,
    k_max: usize,
    size_class: &HashMap<Canon, usize>,
) -> Result<(SyntacticTree, usize), NarrowError> {
    let mut ctx = NarrowCtx::new(size_class);
    let tree = ctx
        .narrow(target, k_max)
        .ok_or(NarrowError::NoDecomposition)?;
    let canon = tree.canonicalize();
    if &canon != target {
        return Err(NarrowError::CanonMismatch {
            expected: target.clone(),
            got: canon,
        });
    }
    if tree.size() != k_max {
        return Err(NarrowError::SizeMismatch {
            expected: k_max,
            got: tree.size(),
        });
    }
    Ok((tree, ctx.memo.len()))
}

#[derive(Debug, Clone)]
pub enum NarrowError {
    NoDecomposition,
    CanonMismatch { expected: Canon, got: Canon },
    SizeMismatch { expected: usize, got: usize },
}

impl std::fmt::Display for NarrowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NarrowError::NoDecomposition => write!(f, "narrowing produced no decomposition"),
            NarrowError::CanonMismatch { expected, got } => {
                write!(
                    f,
                    "narrowing tree canonicalizes to {got:?}, expected {expected:?}"
                )
            }
            NarrowError::SizeMismatch { expected, got } => {
                write!(f, "narrowing tree size {got}, expected {expected}")
            }
        }
    }
}

impl std::error::Error for NarrowError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k1_leaves_roundtrip() {
        let size_class: HashMap<Canon, usize> = HashMap::new();
        let mut ctx = NarrowCtx::new(&size_class);
        for &leaf in &[
            LeafKind::One,
            LeafKind::Var0,
            LeafKind::Var1,
            LeafKind::NegInf,
        ] {
            let canon = leaf_canon(leaf);
            let tree = ctx.narrow(&canon, 1).expect("leaf narrowing");
            assert_eq!(tree.size(), 1);
            assert_eq!(tree.canonicalize(), canon);
        }
    }

    #[test]
    fn k3_exp_var0_roundtrip() {
        // Exp(Var0) at K=3: EML(Var0, One). canon(Exp(Var0)) = Exp(Var0).
        let target = Canon::Exp(Box::new(Canon::Var0));
        let size_class: HashMap<Canon, usize> = HashMap::new();
        let (tree, memo) = narrow_with_verify(&target, 3, &size_class).expect("Exp(Var0) at K=3");
        assert_eq!(tree.size(), 3);
        assert_eq!(tree.canonicalize(), target);
        assert!(memo > 0);
    }

    #[test]
    fn trace_records_enumeration_without_changing_result() {
        let target = Canon::Exp(Box::new(Canon::Var0));
        let size_class: HashMap<Canon, usize> = HashMap::new();
        let mut ctx = NarrowCtx::new(&size_class);
        ctx.enable_trace();

        let tree = ctx.narrow(&target, 3).expect("Exp(Var0) at K=3");
        assert_eq!(tree.size(), 3);
        assert_eq!(tree.canonicalize(), target);

        assert!(matches!(
            ctx.trace().first(),
            Some(NarrowEvent::Enter {
                target: t,
                k: 3,
            }) if *t == Canon::Exp(Box::new(Canon::Var0))
        ));
        assert!(ctx.trace().iter().any(|event| matches!(
            event,
            NarrowEvent::EnumerateDone {
                target: t,
                k: 3,
                reason: EnumReason::Threshold,
                success: true,
            } if *t == Canon::Exp(Box::new(Canon::Var0))
        )));

        ctx.clear_trace();
        assert!(ctx.trace().is_empty());
    }

    #[test]
    fn trace_disabled_records_nothing() {
        let target = Canon::Exp(Box::new(Canon::Var0));
        let size_class: HashMap<Canon, usize> = HashMap::new();
        let mut ctx = NarrowCtx::new(&size_class);

        let tree = ctx.narrow(&target, 3).expect("Exp(Var0) at K=3");
        assert_eq!(tree.canonicalize(), target);
        assert!(ctx.trace().is_empty());
    }

    #[test]
    fn trace_records_memo_hits() {
        let target = Canon::Exp(Box::new(Canon::Var0));
        let size_class: HashMap<Canon, usize> = HashMap::new();
        let mut ctx = NarrowCtx::new(&size_class);
        ctx.enable_trace();

        let first = ctx.narrow(&target, 3);
        let second = ctx.narrow(&target, 3);
        assert!(first.is_some());
        assert_eq!(first, second);
        assert!(ctx.trace().iter().any(|event| matches!(
            event,
            NarrowEvent::MemoHit {
                target: t,
                k: 3,
                success: true,
            } if *t == Canon::Exp(Box::new(Canon::Var0))
        )));
    }
}
