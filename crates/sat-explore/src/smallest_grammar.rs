//! Smallest Grammar Problem (SGP) as a polynomial-time LOWER-BOUND primitive
//! for K-minimal EML synthesis.
//!
//! ## Theoretical premise
//!
//! Charikar-Lehman-Liu-Panigrahy-Prabhakaran-Sahai-Shelat 2005
//! "The Smallest Grammar Problem" (IEEE Trans. Info. Theory 51(7):2554)
//! proves: the smallest grammar for an input string of length `n` is
//! NP-hard to approximate within a constant factor `8569/8568`, but
//! `O(log(n/m*))`-approximations are polynomial time via the LZ77
//! connection (Theorem 4.2: the number of distinct phrases in an LZ77
//! parse of `T` is a lower bound on `m*`).
//!
//! The PROPOSED USE for K-minimal synthesis:
//!
//! Given a canonical-form tree T, compute m*(T). If m*(T) > K_target,
//! prune narrow/SAT searches at K_target — no syntactic tree of size
//! < m*(T) could canonicalize to T because the canonical form itself
//! is incompressible below m*(T).
//!
//! ## Honest caveat (must be checked empirically)
//!
//! The claim "m*(T) ≤ K_min(T)" relies on syntactic-tree compression
//! being at LEAST as strong as canonical-form compression. With strong
//! collapse rules (e.g., `Sub(Exp(Ln(x)), Ln(One)) → x`), a K=3
//! syntactic tree like `EML(Var0, One)` collapses to `Exp(Var0)`
//! (canon size 2), so m*(Exp(Var0)) ≈ 2 < K_min(Exp(Var0)) = 3. The
//! lower bound holds direction-wise (m* ≤ K_min) but is generally
//! VERY LOOSE because canonicalization rules synthesize structure that
//! the smallest grammar cannot anticipate.
//!
//! This module exists to MEASURE the looseness so we can give an
//! evidence-based PROMOTE/TRACK/DROP verdict; see
//! `tests/smallest_grammar_lower_bound.rs`.
//!
//! ## Algorithms implemented
//!
//! 1. **Tree serialization** — preorder DFS over `Canon`, emitting one
//!    `Token` per node (operator discriminant or leaf kind). The
//!    serialization is unique (constructors fix arity) so the smallest
//!    grammar of the serialization is at most a constant factor away
//!    from a tree-grammar smallest production count (modulo the
//!    constant-arity caveat from Lohrey-Maneth TCS 2006).
//!
//! 2. **Re-Pair** (Larsson-Moffat 2000, "Off-Line Dictionary-Based
//!    Compression", Proc. IEEE 88(11):1722). Greedy bigram-replacement
//!    heuristic for the smallest grammar. Achieves `O(g* · log g*)`
//!    in practice and is a constant-factor approximation for typical
//!    inputs (no provable bound, but very tight on regular trees).
//!    Returns the production count = `non_terminals + final_sequence_len`.
//!
//! 3. **LZ77 distinct-phrase lower bound** (Charikar et al. Theorem 4.2).
//!    A self-referential LZ77 parse of T yields a sequence of phrases;
//!    the number of DISTINCT phrases is `≤ m*(T)`. Computable in
//!    `O(n · |alphabet|)` here (simple suffix scan; we have ≤30 tokens
//!    on the canons we care about).
//!
//! ## API
//!
//! Public entry points:
//! - `serialize_canon(&Canon) -> Vec<Token>` — preorder token stream.
//! - `repair_grammar_size(&[Token]) -> usize` — Re-Pair upper-bound on m*.
//! - `lz77_lower_bound(&[Token]) -> usize` — distinct-phrase lower bound on m*.
//! - `smallest_grammar_bounds(&Canon) -> Bounds` — both bounds + raw size.

use crate::k5::Canon;

// --- Token alphabet --------------------------------------------------------

/// One node in the linearized Canon tree.
///
/// Internal-node arity is fixed by constructor (Exp/Ln/Recip unary,
/// Sub/Mul/Add binary, leaves nullary), so a preorder DFS suffices for
/// unique deserialization. We don't need parentheses or arity tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Token {
    // Leaves.
    One,
    Var0,
    Var1,
    NegInf,
    PosInf,
    Zero,
    Undef,
    // Unary operators.
    Exp,
    Ln,
    Recip,
    // Binary operators.
    Sub,
    Mul,
    Add,
    /// Non-terminal introduced during Re-Pair. The `u32` is the production
    /// index. Used only inside `repair_*` routines; the public token
    /// alphabet is the first 12 variants.
    NonTerminal(u32),
}

// --- Tree serialization ---------------------------------------------------

/// Serialize a canonical form to a preorder token stream.
///
/// Length equals the node count of the canon. For `Add(Var0, Var1)`
/// returns `[Add, Var0, Var1]` (length 3); for the K=17 mul canon
/// `Mul(Var0, Var1)` returns `[Mul, Var0, Var1]` (also length 3).
pub fn serialize_canon(c: &Canon) -> Vec<Token> {
    let mut out = Vec::with_capacity(canon_node_count(c));
    push_canon(c, &mut out);
    out
}

fn push_canon(c: &Canon, out: &mut Vec<Token>) {
    match c {
        Canon::One => out.push(Token::One),
        Canon::Var0 => out.push(Token::Var0),
        Canon::Var1 => out.push(Token::Var1),
        Canon::NegInf => out.push(Token::NegInf),
        Canon::PosInf => out.push(Token::PosInf),
        Canon::Zero => out.push(Token::Zero),
        Canon::Undef => out.push(Token::Undef),
        Canon::Exp(x) => {
            out.push(Token::Exp);
            push_canon(x, out);
        }
        Canon::Ln(x) => {
            out.push(Token::Ln);
            push_canon(x, out);
        }
        Canon::Recip(x) => {
            out.push(Token::Recip);
            push_canon(x, out);
        }
        Canon::Sub(a, b) => {
            out.push(Token::Sub);
            push_canon(a, out);
            push_canon(b, out);
        }
        Canon::Mul(a, b) => {
            out.push(Token::Mul);
            push_canon(a, out);
            push_canon(b, out);
        }
        Canon::Add(a, b) => {
            out.push(Token::Add);
            push_canon(a, out);
            push_canon(b, out);
        }
    }
}

/// Recursively count nodes in a canonical form.
pub fn canon_node_count(c: &Canon) -> usize {
    match c {
        Canon::One
        | Canon::Var0
        | Canon::Var1
        | Canon::NegInf
        | Canon::PosInf
        | Canon::Zero
        | Canon::Undef => 1,
        Canon::Exp(x) | Canon::Ln(x) | Canon::Recip(x) => 1 + canon_node_count(x),
        Canon::Sub(a, b) | Canon::Mul(a, b) | Canon::Add(a, b) => {
            1 + canon_node_count(a) + canon_node_count(b)
        }
    }
}

// --- Re-Pair (Larsson-Moffat 2000) ----------------------------------------

/// A grammar production: `lhs := (left, right)`.
///
/// LHS is implicit (the index into the `productions` Vec); RHS is always
/// a bigram of two tokens (terminals or earlier non-terminals).
#[derive(Debug, Clone, Copy)]
pub struct Production {
    pub left: Token,
    pub right: Token,
}

/// Output of Re-Pair: the start sequence (after all replacements) and
/// the production list.
///
/// The grammar size (Charikar's `g`) is conventionally `productions.len() +
/// start.len()` — one symbol per non-terminal's RHS pair (since each
/// production has exactly 2 RHS symbols, that's `2 * productions.len()`
/// in the symbol-count sense, but the "production count" sense used by
/// most SGP papers is what we report). We use the symbol-sum sense
/// `2 * productions.len() + start.len()` in `grammar_size_symbols`, and
/// the production-count sense (productions.len() + start.len()) in
/// `grammar_size_productions`. Both bounds are valid m* upper bounds.
#[derive(Debug, Clone)]
pub struct RepairGrammar {
    pub start: Vec<Token>,
    pub productions: Vec<Production>,
}

impl RepairGrammar {
    /// "Production count" measure (most common in SGP literature).
    /// One per non-terminal, plus the start production = `|productions| + |start|`.
    /// Lohrey-Maneth TCS 2006 §2 uses this sense ("|G|"); Charikar et al.
    /// 2005 §2.1 also uses this sense ("m" = number of productions =
    /// `|productions| + 1` when start has one production).
    pub fn grammar_size_productions(&self) -> usize {
        self.productions.len() + self.start.len()
    }

    /// "Symbol sum" measure (used by some compression-focused papers).
    /// Sum over productions of RHS length, plus start length. Since every
    /// Re-Pair production is a bigram, this is `2 * |productions| + |start|`.
    pub fn grammar_size_symbols(&self) -> usize {
        2 * self.productions.len() + self.start.len()
    }
}

/// Run Re-Pair on a token sequence.
///
/// Greedily finds the most-frequent adjacent pair, replaces all
/// non-overlapping occurrences with a fresh non-terminal, repeats until
/// no pair has frequency ≥ 2. Uses an `O(n^2)` naive implementation
/// because the canons we measure (n ≤ ~30) make the asymptotic
/// optimization (Larsson-Moffat's hash-and-doubly-linked-list trick)
/// pointless.
///
/// Returns the final grammar (start sequence + productions).
pub fn repair(seq: &[Token]) -> RepairGrammar {
    let mut start: Vec<Token> = seq.to_vec();
    let mut productions: Vec<Production> = Vec::new();
    let mut next_nt: u32 = 0;

    loop {
        // Find most-frequent bigram with non-overlapping count ≥ 2.
        let (best_pair, best_count) = most_frequent_bigram(&start);
        if best_count < 2 {
            break;
        }
        let (l, r) = best_pair;
        productions.push(Production { left: l, right: r });
        let nt = Token::NonTerminal(next_nt);
        next_nt += 1;
        start = replace_bigram(&start, l, r, nt);
    }

    RepairGrammar { start, productions }
}

/// Return `((left, right), non_overlapping_count)` for the most-frequent
/// adjacent bigram in `seq`. Ties broken by leftmost-occurrence (stable).
fn most_frequent_bigram(seq: &[Token]) -> ((Token, Token), usize) {
    if seq.len() < 2 {
        return ((Token::One, Token::One), 0);
    }
    use std::collections::HashMap;
    let mut counts: HashMap<(Token, Token), usize> = HashMap::new();
    let mut first_idx: HashMap<(Token, Token), usize> = HashMap::new();

    // Non-overlapping count: scan greedily, skipping the next index when
    // a bigram matches a previous one. Per Larsson-Moffat §3, Re-Pair
    // uses *non-overlapping* counts so that subsequent replacement does
    // not undercount (e.g., "aaa" has only ONE non-overlapping "aa").
    let mut i = 0;
    while i + 1 < seq.len() {
        let pair = (seq[i], seq[i + 1]);
        let entry = counts.entry(pair).or_insert(0);
        *entry += 1;
        first_idx.entry(pair).or_insert(i);
        // Skip the next position if this bigram overlaps itself
        // (e.g., "aa" matched at i, next "aa" can start at i+2).
        if seq[i] == seq[i + 1] {
            i += 2;
        } else {
            i += 1;
        }
    }

    let mut best: Option<((Token, Token), usize, usize)> = None;
    for (pair, count) in counts.into_iter() {
        let idx = first_idx[&pair];
        if let Some((_, best_count, best_idx)) = best {
            if count > best_count || (count == best_count && idx < best_idx) {
                best = Some((pair, count, idx));
            }
        } else {
            best = Some((pair, count, idx));
        }
    }

    match best {
        Some((p, c, _)) => (p, c),
        None => ((Token::One, Token::One), 0),
    }
}

/// Replace every non-overlapping occurrence of `(l, r)` in `seq` with `nt`.
fn replace_bigram(seq: &[Token], l: Token, r: Token, nt: Token) -> Vec<Token> {
    let mut out = Vec::with_capacity(seq.len());
    let mut i = 0;
    while i < seq.len() {
        if i + 1 < seq.len() && seq[i] == l && seq[i + 1] == r {
            out.push(nt);
            i += 2;
        } else {
            out.push(seq[i]);
            i += 1;
        }
    }
    out
}

/// Re-Pair grammar size (production-count sense) — upper bound on m*.
pub fn repair_grammar_size(seq: &[Token]) -> usize {
    repair(seq).grammar_size_productions()
}

// --- LZ77 distinct-phrase lower bound (Charikar et al. 2005 Theorem 4.2) --

/// Compute the number of distinct phrases in an LZ77 (LZ-self-referential)
/// parse of `seq`. By Charikar et al. 2005 Theorem 4.2, this is a LOWER
/// bound on the smallest grammar size m*(seq).
///
/// LZ77 parse: greedily emit the longest substring that already appears
/// earlier (with self-referential overlap allowed) plus the next single
/// token. Each emitted phrase is `(start, len, next_token)` or
/// `(literal, next_token)`; we count distinct (substring) phrases.
///
/// Naive O(n^2) implementation; we only run it on n ≤ ~30.
pub fn lz77_lower_bound(seq: &[Token]) -> usize {
    if seq.is_empty() {
        return 0;
    }
    use std::collections::HashSet;
    let mut phrases: HashSet<Vec<Token>> = HashSet::new();
    let mut i = 0;
    while i < seq.len() {
        // Find longest match starting at i that begins somewhere in [0, i).
        // Self-referential matches (overlap into [i, ...]) are allowed.
        let mut best_len: usize = 0;
        for j in 0..i {
            let mut m = 0;
            while i + m < seq.len() && seq[j + m] == seq[i + m] {
                m += 1;
                // Cap match length at the suffix length to avoid runaway
                // (self-ref means seq[j + m] indexes into the extending match
                // for j + m >= i, which is fine — but stop if we'd overrun
                // the source string at j + m).
                if j + m >= seq.len() {
                    break;
                }
            }
            if m > best_len {
                best_len = m;
            }
        }
        let phrase_len = best_len.max(1);
        let phrase: Vec<Token> = seq[i..i + phrase_len].to_vec();
        phrases.insert(phrase);
        i += phrase_len;
    }
    phrases.len()
}

// --- Combined bounds ------------------------------------------------------

/// Bundle of bounds for one canonical form.
#[derive(Debug, Clone)]
pub struct Bounds {
    /// Number of nodes in the canonical form (= length of token sequence).
    pub raw_size: usize,
    /// Re-Pair upper bound on m* (production-count sense).
    pub repair_upper: usize,
    /// LZ77 distinct-phrase lower bound on m*.
    pub lz77_lower: usize,
}

impl Bounds {
    /// The Re-Pair output is an upper bound; LZ77 is a lower bound. So:
    ///   `lz77_lower ≤ m* ≤ repair_upper`
    /// Both are polynomial-time. We use `lz77_lower` as the candidate
    /// pruning oracle because we want a SOUND lower bound on m*
    /// (rejecting K_target < lz77_lower is safe, though incomplete).
    pub fn lower_bound_on_m_star(&self) -> usize {
        self.lz77_lower
    }
}

/// Compute both LZ77 (lower) and Re-Pair (upper) bounds for `target`.
pub fn smallest_grammar_bounds(target: &Canon) -> Bounds {
    let seq = serialize_canon(target);
    let raw_size = seq.len();
    let repair_upper = repair_grammar_size(&seq);
    let lz77_lower = lz77_lower_bound(&seq);
    Bounds {
        raw_size,
        repair_upper,
        lz77_lower,
    }
}

// --- Tests (unit) ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn add_var0_var1() -> Canon {
        Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1))
    }

    #[test]
    fn serialize_simple() {
        let t = add_var0_var1();
        let toks = serialize_canon(&t);
        assert_eq!(toks, vec![Token::Add, Token::Var0, Token::Var1]);
    }

    #[test]
    fn repair_on_singleton() {
        // A 3-token sequence with no repeated bigrams: Re-Pair makes no
        // productions; grammar size = start.len() = 3.
        let toks = serialize_canon(&add_var0_var1());
        let g = repair(&toks);
        assert!(g.productions.is_empty());
        assert_eq!(g.grammar_size_productions(), 3);
    }

    #[test]
    fn repair_on_repeated_pair() {
        // `(a b a b)` → introduce X = a b, start = X X. Grammar size = 1+2 = 3.
        let seq = vec![Token::Var0, Token::Var1, Token::Var0, Token::Var1];
        let g = repair(&seq);
        assert_eq!(g.productions.len(), 1);
        assert_eq!(g.start.len(), 2);
        assert_eq!(g.grammar_size_productions(), 3);
    }

    #[test]
    fn lz77_lower_bound_simple() {
        // Single-character string: 1 distinct phrase.
        assert_eq!(lz77_lower_bound(&[Token::Var0]), 1);
        // "abab" — phrase 1 = "a", phrase 2 = "b", phrase 3 = "ab"
        // (self-ref of length 2 starting at j=0 matches positions 2..4).
        // Distinct phrases: {a, b, ab} → 3.
        let seq = vec![Token::Var0, Token::Var1, Token::Var0, Token::Var1];
        let lb = lz77_lower_bound(&seq);
        assert!(lb >= 2 && lb <= 4, "got {lb}");
    }

    #[test]
    fn bounds_well_ordered() {
        let t = add_var0_var1();
        let b = smallest_grammar_bounds(&t);
        assert!(b.lz77_lower <= b.repair_upper);
        assert!(b.repair_upper <= b.raw_size);
    }
}
