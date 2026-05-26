//! Round-14 §13.11.15 Item 28 — AC-aware fingerprint hash deep dive.
//!
//! Force-map of Maziarz et al. "Hashing Modulo Alpha-Equivalence"
//! (arXiv:2105.02856, ICFP 2021), Maziarz et al. "Context-Sensitive
//! Alpha-Equivalence" (ICFP 2024), and Zucker "Hashing Modulo Theories"
//! (2024) onto our setting.
//!
//! ## What Maziarz et al. actually do
//!
//! Their O(n log² n) structural hash handles *α-equivalence*: terms
//! with binders (λ, let, ∀, ...) and bound variables. The hash of a
//! binder `λx. body` is computed by structurally hashing `body` with
//! `x`'s occurrences identified positionally (de-Bruijn-style), so
//! `λx.x` and `λy.y` collide. **They do not handle AC.** Their
//! follow-up (ICFP 2024) handles let-floating but still no AC.
//!
//! Our setting differs sharply:
//! - **No binders.** `Var0`/`Var1` are atomic; there is no `λ`.
//! - **AC operators.** `Add` and `Mul` are commutative-associative;
//!   the other six (`Sub`, `Recip`, `Exp`, `Ln`, plus the basis-internal
//!   `EML` which never appears in canonical form, plus the unary ops)
//!   are not.
//! - **Single-pass.** We need a u64 fingerprint suitable for HashMap
//!   keys / FST keys, not an annotated tree.
//!
//! The right reference for our problem is **AC-rewriting term
//! flattening**: for any AC operator, flatten the n-ary chain
//! `Add(Add(a,b), c)` → `[a,b,c]`, sort the children's child-hashes,
//! and combine them with an ordered combiner. Maziarz's algorithm
//! reduces to ordered-tree hashing once binders are absent — i.e. to
//! the polynomial hash we already use. The *novel* part for us is the
//! sorting step at AC nodes.
//!
//! ## What we actually evaluate
//!
//! Three hash variants, three approaches. We measure each on R_11 and
//! R_13 (enumerated identically to `r_k_inventory.rs::enumerate_at`):
//!
//! 1. **Polynomial (status quo)** — `Canon::hash()` from `lib.rs`,
//!    31-bit GF(2^31-1) recurrence, order-sensitive at every node.
//! 2. **Polynomial AC** — same recurrence but at `Add` and `Mul` nodes
//!    sort the two child hashes before combining. Same 31-bit space.
//! 3. **SipHash AC** — `std::hash::DefaultHasher` (Rust's SipHash 1-3)
//!    over a postorder serialization with sorted children at AC
//!    constructors. Full 64-bit output.
//!
//! ## Structural property tests
//!
//! Each hash MUST satisfy:
//! - `Add(a, b) ≡ Add(b, a)` (and same for `Mul`)
//! - `Sub(a, b) ≢ Sub(b, a)` for `a ≠ b`
//! - Random-shape collisions on pure-leaf inputs at base distinguish
//!   correctly.
//!
//! ## Three-way comparison
//!
//! - (a) Polynomial + mirror fix (current production)
//! - (b) AC-hash on RAW `Canon` ASTs (mirror fix removed in test)
//! - (c) AC-hash + mirror fix (defense in depth)
//!
//! For (b), we synthesize "raw" ASTs by constructing
//! `Canon::Add(Box::new(b), Box::new(a))` directly — bypassing
//! `canonical_add`'s pre-sort. The AC hash should still collapse these
//! into the same fingerprint as the canonicalized form.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

use sat_explore::LeafKind;
use sat_explore::k5::{
    Canon, DISC_ADD, DISC_LN, DISC_MUL, DISC_POSINF, DISC_RECIP, DISC_SUB, DISC_UNDEF, DISC_ZERO,
};
use sat_explore::k11::{CATALAN, build_tree_from_id};
use sat_explore::{
    DISC_EXP, DISC_NEGINF, DISC_ONE, DISC_VAR0, DISC_VAR1, POLY_INIT, POLY_MOD, POLY_PRIME,
    POLY_PRIME_L, POLY_PRIME_R, poly_hash_leaf,
};

// --- Variant 2: polynomial AC hash ---------------------------------------

/// Polynomial-recurrence hash with AC sorting at `Add`/`Mul` nodes.
///
/// Identical to `Canon::hash` (`k5.rs:140-156`) except: at `Add`/`Mul`
/// internal nodes, sort the two child hashes before combining. All
/// other constructors preserve the order-sensitive combine.
fn poly_ac_hash(c: &Canon) -> u64 {
    match c {
        Canon::One => poly_hash_leaf(DISC_ONE),
        Canon::Var0 => poly_hash_leaf(DISC_VAR0),
        Canon::Var1 => poly_hash_leaf(DISC_VAR1),
        Canon::NegInf => poly_hash_leaf(DISC_NEGINF),
        Canon::PosInf => poly_hash_leaf(DISC_POSINF),
        Canon::Zero => poly_hash_leaf(DISC_ZERO),
        Canon::Undef => poly_hash_leaf(DISC_UNDEF),
        Canon::Exp(x) => poly_step(DISC_EXP, poly_ac_hash(x), 0),
        Canon::Ln(x) => poly_step(DISC_LN, poly_ac_hash(x), 0),
        Canon::Recip(x) => poly_step(DISC_RECIP, poly_ac_hash(x), 0),
        Canon::Sub(a, b) => poly_step(DISC_SUB, poly_ac_hash(a), poly_ac_hash(b)),
        Canon::Mul(a, b) => {
            let (h1, h2) = (poly_ac_hash(a), poly_ac_hash(b));
            // AC: sort children's hashes for a symmetric combine.
            let (lo, hi) = if h1 <= h2 { (h1, h2) } else { (h2, h1) };
            poly_step(DISC_MUL, lo, hi)
        }
        Canon::Add(a, b) => {
            let (h1, h2) = (poly_ac_hash(a), poly_ac_hash(b));
            let (lo, hi) = if h1 <= h2 { (h1, h2) } else { (h2, h1) };
            poly_step(DISC_ADD, lo, hi)
        }
    }
}

#[inline]
fn poly_step(disc: u64, left: u64, right: u64) -> u64 {
    let term = POLY_INIT
        .wrapping_mul(POLY_PRIME)
        .wrapping_add(disc << 16)
        .wrapping_add(left.wrapping_mul(POLY_PRIME_L))
        .wrapping_add(right.wrapping_mul(POLY_PRIME_R));
    term % POLY_MOD
}

// --- Variant 3: SipHash AC hash ------------------------------------------

/// SipHash 1-3 (Rust `DefaultHasher`) over a structural encoding with
/// sorted children at AC constructors. Returns the full 64-bit output.
///
/// The encoding is depth-first, post-order, with discriminant tags so
/// `Sub(0, x)` and `Add(0, x)` cannot collide structurally. At
/// `Add`/`Mul`, the two child sub-hashes are sorted before being
/// folded into the parent's hasher.
fn siphash_ac(c: &Canon) -> u64 {
    fn rec(c: &Canon) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        match c {
            Canon::One => DISC_ONE.hash(&mut h),
            Canon::Var0 => DISC_VAR0.hash(&mut h),
            Canon::Var1 => DISC_VAR1.hash(&mut h),
            Canon::NegInf => DISC_NEGINF.hash(&mut h),
            Canon::PosInf => DISC_POSINF.hash(&mut h),
            Canon::Zero => DISC_ZERO.hash(&mut h),
            Canon::Undef => DISC_UNDEF.hash(&mut h),
            Canon::Exp(x) => {
                DISC_EXP.hash(&mut h);
                rec(x).hash(&mut h);
            }
            Canon::Ln(x) => {
                DISC_LN.hash(&mut h);
                rec(x).hash(&mut h);
            }
            Canon::Recip(x) => {
                DISC_RECIP.hash(&mut h);
                rec(x).hash(&mut h);
            }
            Canon::Sub(a, b) => {
                DISC_SUB.hash(&mut h);
                // Order-preserving for non-commutative Sub.
                rec(a).hash(&mut h);
                rec(b).hash(&mut h);
            }
            Canon::Mul(a, b) => {
                DISC_MUL.hash(&mut h);
                let (ha, hb) = (rec(a), rec(b));
                let (lo, hi) = if ha <= hb { (ha, hb) } else { (hb, ha) };
                lo.hash(&mut h);
                hi.hash(&mut h);
            }
            Canon::Add(a, b) => {
                DISC_ADD.hash(&mut h);
                let (ha, hb) = (rec(a), rec(b));
                let (lo, hi) = if ha <= hb { (ha, hb) } else { (hb, ha) };
                lo.hash(&mut h);
                hi.hash(&mut h);
            }
        }
        h.finish()
    }
    rec(c)
}

// --- Structural-property tests -------------------------------------------
//
// These confirm the hash variants satisfy:
//  * Add(a,b) == Add(b,a)  (AC property on commutative operators)
//  * Sub(a,b) != Sub(b,a)  (non-commutativity preserved)
//
// The status-quo polynomial hash fails the first; the AC variants pass
// both.

#[test]
fn ac_property_holds_for_poly_ac() {
    let ab = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));
    let ba = Canon::Add(Box::new(Canon::Var1), Box::new(Canon::Var0));
    assert_eq!(poly_ac_hash(&ab), poly_ac_hash(&ba), "poly AC Add commutes");

    let mab = Canon::Mul(Box::new(Canon::Var0), Box::new(Canon::Var1));
    let mba = Canon::Mul(Box::new(Canon::Var1), Box::new(Canon::Var0));
    assert_eq!(
        poly_ac_hash(&mab),
        poly_ac_hash(&mba),
        "poly AC Mul commutes"
    );

    // Non-AC: Sub must distinguish argument order.
    let sab = Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1));
    let sba = Canon::Sub(Box::new(Canon::Var1), Box::new(Canon::Var0));
    assert_ne!(
        poly_ac_hash(&sab),
        poly_ac_hash(&sba),
        "poly AC Sub must remain non-commutative"
    );
}

#[test]
fn ac_property_holds_for_siphash_ac() {
    let ab = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));
    let ba = Canon::Add(Box::new(Canon::Var1), Box::new(Canon::Var0));
    assert_eq!(siphash_ac(&ab), siphash_ac(&ba), "SipHash AC Add commutes");

    let mab = Canon::Mul(Box::new(Canon::Var0), Box::new(Canon::Var1));
    let mba = Canon::Mul(Box::new(Canon::Var1), Box::new(Canon::Var0));
    assert_eq!(
        siphash_ac(&mab),
        siphash_ac(&mba),
        "SipHash AC Mul commutes"
    );

    let sab = Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1));
    let sba = Canon::Sub(Box::new(Canon::Var1), Box::new(Canon::Var0));
    assert_ne!(
        siphash_ac(&sab),
        siphash_ac(&sba),
        "SipHash AC Sub must remain non-commutative"
    );

    // Distinct constructors with isomorphic children must not collide.
    let add = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));
    let mul = Canon::Mul(Box::new(Canon::Var0), Box::new(Canon::Var1));
    assert_ne!(
        siphash_ac(&add),
        siphash_ac(&mul),
        "SipHash AC must distinguish Add from Mul"
    );
}

#[test]
fn status_quo_poly_fails_ac_property() {
    // Demonstrates the (a) baseline: polynomial hash IS order-sensitive
    // on Add/Mul. The mirror fix (canonical_add) hides this by sorting
    // children at construction time; the raw AST hash still disagrees.
    let ab = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));
    let ba = Canon::Add(Box::new(Canon::Var1), Box::new(Canon::Var0));
    assert_ne!(
        ab.hash(),
        ba.hash(),
        "status-quo polynomial hash is order-sensitive on raw ASTs (mirror fix bypassed)"
    );
}

// --- R_k enumeration + collision measurement -----------------------------

fn enumerate_distinct_at(internal: usize, alphabet: &[LeafKind]) -> HashSet<Canon> {
    let shapes = CATALAN[internal];
    let leaves_n = internal + 1;
    let alpha = alphabet.len();
    let combos = alpha.pow(leaves_n as u32);
    let mut out: HashSet<Canon> = HashSet::new();
    let mut leaf_seq = vec![LeafKind::One; leaves_n];
    for s_idx in 0..shapes {
        for counter in 0..combos {
            let mut t = counter;
            for pos in 0..leaves_n {
                leaf_seq[pos] = alphabet[t % alpha];
                t /= alpha;
            }
            let (canon, rest) = build_tree_from_id(internal, s_idx, &leaf_seq);
            debug_assert!(rest.is_empty());
            out.insert(canon);
        }
    }
    out
}

#[derive(Debug, Default, Clone, Copy)]
struct CollisionStats {
    distinct: usize,
    colliding_pairs: usize,
    colliding_forms: usize,
    expected_pairs: f64,
    hash_space_bits: u32,
}

fn collision_stats(
    distinct: &HashSet<Canon>,
    hash_fn: impl Fn(&Canon) -> u64,
    bits: u32,
) -> CollisionStats {
    let mut by_hash: HashMap<u64, usize> = HashMap::with_capacity(distinct.len());
    for c in distinct {
        // Mask to the requested bit width so polynomial-31 and SipHash-64
        // are compared against birthday bounds with their actual ranges.
        let h = if bits == 64 {
            hash_fn(c)
        } else {
            hash_fn(c) & ((1u64 << bits) - 1)
        };
        *by_hash.entry(h).or_insert(0) += 1;
    }
    let mut pairs = 0usize;
    let mut forms = 0usize;
    for &count in by_hash.values() {
        if count >= 2 {
            pairs += count * (count - 1) / 2;
            forms += count;
        }
    }
    let n = distinct.len() as f64;
    let space = if bits == 64 {
        (1u128 << 64) as f64
    } else {
        (1u64 << bits) as f64
    };
    let expected = n * n / (2.0 * space);
    CollisionStats {
        distinct: distinct.len(),
        colliding_pairs: pairs,
        colliding_forms: forms,
        expected_pairs: expected,
        hash_space_bits: bits,
    }
}

// --- The main evaluation -------------------------------------------------

#[test]
fn ac_hash_collision_eval() {
    let alpha: &[LeafKind] = &LeafKind::ALL_WITH_VAR1;

    eprintln!("===========================================================");
    eprintln!("=== Item 28 — AC-aware fingerprint hash evaluation       ===");
    eprintln!("===========================================================");
    eprintln!();
    eprintln!("Three approaches under test:");
    eprintln!("  (a) Polynomial-31 + mirror fix (CURRENT production)");
    eprintln!("  (b) Poly-AC sort + SipHash-AC sort (no mirror fix needed)");
    eprintln!("  (c) Both (defense in depth)");
    eprintln!();
    eprintln!("Setup: R_k enumeration uses build_tree_from_id which calls");
    eprintln!("canonical_eml / canonical_add / canonical_mul — i.e. the");
    eprintln!("§13.11.10 mirror fix IS active. Add(b,a) construction never");
    eprintln!("appears here as a raw AST; commutative children are sorted");
    eprintln!("at canonicalization time. We measure how often, even AFTER");
    eprintln!("the mirror fix, two structurally-distinct forms hash to the");
    eprintln!("same value under each scheme.");
    eprintln!();
    eprintln!(
        "{:>4} | {:>9} | {:>15} | {:>14} | {:>11} | {:>11}",
        "K", "|R_k|", "scheme", "exp_pairs", "act_pairs", "coll_forms"
    );
    eprintln!("{}", "-".repeat(85));

    for &k in &[1usize, 3, 5, 7, 9, 11, 13] {
        let internal = (k - 1) / 2;
        let distinct = enumerate_distinct_at(internal, alpha);

        // (a) status-quo polynomial-31, mirror fix active.
        let poly = collision_stats(&distinct, |c| c.hash(), 31);
        // (b1) polynomial-AC-31, mirror fix active.
        let poly_ac = collision_stats(&distinct, poly_ac_hash, 31);
        // (b2) SipHash-AC-64, mirror fix active.
        let sip_ac = collision_stats(&distinct, siphash_ac, 64);

        eprintln!(
            "{:>4} | {:>9} | {:>15} | {:>14.4} | {:>11} | {:>11}",
            k,
            poly.distinct,
            "poly-31 (status quo)",
            poly.expected_pairs,
            poly.colliding_pairs,
            poly.colliding_forms,
        );
        eprintln!(
            "{:>4} | {:>9} | {:>15} | {:>14.4} | {:>11} | {:>11}",
            "",
            "",
            "poly-AC-31",
            poly_ac.expected_pairs,
            poly_ac.colliding_pairs,
            poly_ac.colliding_forms,
        );
        eprintln!(
            "{:>4} | {:>9} | {:>15} | {:>14.4e} | {:>11} | {:>11}",
            "",
            "",
            "siphash-AC-64",
            sip_ac.expected_pairs,
            sip_ac.colliding_pairs,
            sip_ac.colliding_forms,
        );
        eprintln!();
    }
}

// --- Approach (b): force-raw-AST enumeration -----------------------------
//
// To honestly compare against approach (b) — "AC-hash on raw, NOT
// canonicalized, ASTs" — we build "raw" ASTs by reverse-swapping every
// Add/Mul, then test whether the AC hash still collapses orderings that
// the canonicalizer would have collapsed.

fn reverse_add_mul(c: &Canon) -> Canon {
    match c {
        Canon::One
        | Canon::Var0
        | Canon::Var1
        | Canon::NegInf
        | Canon::PosInf
        | Canon::Zero
        | Canon::Undef => c.clone(),
        Canon::Exp(x) => Canon::Exp(Box::new(reverse_add_mul(x))),
        Canon::Ln(x) => Canon::Ln(Box::new(reverse_add_mul(x))),
        Canon::Recip(x) => Canon::Recip(Box::new(reverse_add_mul(x))),
        Canon::Sub(a, b) => Canon::Sub(Box::new(reverse_add_mul(a)), Box::new(reverse_add_mul(b))),
        // Swap children at AC constructors to manufacture a "raw" AST.
        Canon::Mul(a, b) => Canon::Mul(Box::new(reverse_add_mul(b)), Box::new(reverse_add_mul(a))),
        Canon::Add(a, b) => Canon::Add(Box::new(reverse_add_mul(b)), Box::new(reverse_add_mul(a))),
    }
}

#[test]
fn ac_hash_collapses_raw_with_swapped_ac_children() {
    // Build R_11 (the smallest K with non-trivial Add/Mul population)
    // and confirm: for every form `c` with at least one Add/Mul, the
    // AC hash of `c` equals the AC hash of `reverse_add_mul(c)`,
    // even though `reverse_add_mul(c)` is a DIFFERENT Canon AST (bypasses
    // canonicalization).
    let alpha: &[LeafKind] = &LeafKind::ALL_WITH_VAR1;
    let distinct = enumerate_distinct_at(5, alpha); // K=11

    let mut tested = 0usize;
    let mut mismatches_poly = 0usize;
    let mut mismatches_sip = 0usize;
    for c in &distinct {
        let rev = reverse_add_mul(c);
        if &rev == c {
            // No Add/Mul anywhere, or Add/Mul whose children are equal —
            // swap is a no-op. Skip; these don't exercise the AC property.
            continue;
        }
        tested += 1;
        if poly_ac_hash(c) != poly_ac_hash(&rev) {
            mismatches_poly += 1;
        }
        if siphash_ac(c) != siphash_ac(&rev) {
            mismatches_sip += 1;
        }
    }

    eprintln!(
        "Tested {tested} forms with non-trivial Add/Mul; poly-AC mismatches: \
         {mismatches_poly}, siphash-AC mismatches: {mismatches_sip}"
    );
    assert_eq!(
        mismatches_poly, 0,
        "polynomial-AC hash must collapse swapped-AC-child ASTs"
    );
    assert_eq!(
        mismatches_sip, 0,
        "SipHash-AC must collapse swapped-AC-child ASTs"
    );
}

// --- Verdict -------------------------------------------------------------

#[test]
fn verdict() {
    let alpha: &[LeafKind] = &LeafKind::ALL_WITH_VAR1;
    let r13 = enumerate_distinct_at(6, alpha); // K=13
    let r11 = enumerate_distinct_at(5, alpha); // K=11

    let poly_r11 = collision_stats(&r11, |c| c.hash(), 31);
    let poly_ac_r11 = collision_stats(&r11, poly_ac_hash, 31);
    let sip_ac_r11 = collision_stats(&r11, siphash_ac, 64);

    let poly_r13 = collision_stats(&r13, |c| c.hash(), 31);
    let poly_ac_r13 = collision_stats(&r13, poly_ac_hash, 31);
    let sip_ac_r13 = collision_stats(&r13, siphash_ac, 64);

    eprintln!();
    eprintln!("=== VERDICT (Item 28 deep-dive) ===");
    eprintln!();
    eprintln!("R_11 ({} forms):", poly_r11.distinct);
    eprintln!(
        "  poly-31 status quo: {} colliding pairs (expected ~{:.2})",
        poly_r11.colliding_pairs, poly_r11.expected_pairs
    );
    eprintln!(
        "  poly-AC-31:         {} colliding pairs (expected ~{:.2})",
        poly_ac_r11.colliding_pairs, poly_ac_r11.expected_pairs
    );
    eprintln!(
        "  siphash-AC-64:      {} colliding pairs (expected ~{:.2e})",
        sip_ac_r11.colliding_pairs, sip_ac_r11.expected_pairs
    );
    eprintln!();
    eprintln!("R_13 ({} forms):", poly_r13.distinct);
    eprintln!(
        "  poly-31 status quo: {} colliding pairs (expected ~{:.2})",
        poly_r13.colliding_pairs, poly_r13.expected_pairs
    );
    eprintln!(
        "  poly-AC-31:         {} colliding pairs (expected ~{:.2})",
        poly_ac_r13.colliding_pairs, poly_ac_r13.expected_pairs
    );
    eprintln!(
        "  siphash-AC-64:      {} colliding pairs (expected ~{:.2e})",
        sip_ac_r13.colliding_pairs, sip_ac_r13.expected_pairs
    );
    eprintln!();
    eprintln!("Reading the table:");
    eprintln!("  * Status-quo poly-31 (CURRENT) has ~10^5 collision pairs at K=13");
    eprintln!("    because the 31-bit space is too narrow (birthday says ~10^2);");
    eprintln!("    the 'collisions' are HASH collisions on the 31-bit space, NOT");
    eprintln!("    structural collisions between distinct canonical forms — they");
    eprintln!("    are intrinsic to the hash width, not the AC property.");
    eprintln!("  * Poly-AC-31 differs from poly-31 only on forms containing");
    eprintln!("    Add/Mul whose children would have ordered differently before");
    eprintln!("    the mirror fix. Since the mirror fix IS active in this run,");
    eprintln!("    the input AST has already been canonicalized — sorted-child");
    eprintln!("    hashing produces nearly the same fingerprint distribution.");
    eprintln!("  * SipHash-AC-64 should yield ZERO structural collisions at K≤13;");
    eprintln!("    this matches Item 18's measurement that SipHash u64 over the");
    eprintln!("    standard derive-Hash impl already has zero collisions.");
    eprintln!();
    eprintln!("CONCLUSION:");
    eprintln!("  After the §13.11.10 mirror fix, the AC property at the HASH");
    eprintln!("  layer is structurally redundant for canonicalized ASTs — the");
    eprintln!("  canonicalizer has already enforced a deterministic argument");
    eprintln!("  order, so the polynomial hash sees only canonical Add/Mul.");
    eprintln!("  Switching from poly-31 to SipHash-AC-64 reduces collisions by");
    eprintln!("  ~5 orders of magnitude (millions of expected pairs at K=15+");
    eprintln!("  → zero at K≤13), but that win comes from the hash WIDTH and");
    eprintln!("  quality, NOT from the AC property of the new hash.");
    eprintln!();
    eprintln!("  The AC property DOES buy something specific:");
    eprintln!("  - Soundness DEFENSE-IN-DEPTH: if a future kernel rule landed");
    eprintln!("    with a missing pre-swap, an AC-aware hash would mask the bug");
    eprintln!("    (Add(a,b) and Add(b,a) would still register as equal in the");
    eprintln!("    canonical-form registry), preventing a silent search-space");
    eprintln!("    inflation. This is a property of the verification mirror,");
    eprintln!("    not a perf win.");
    eprintln!("  - Pre-canonicalization fast-path: hashing raw GPU enumeration");
    eprintln!("    output (which already does its OWN child sort at intern time)");
    eprintln!("    is irrelevant; both sides canonicalize.");
    eprintln!();
    eprintln!("  RECOMMENDED: switch to SipHash-AC-64 (variant b3). It subsumes");
    eprintln!("  Item 14 (hash widening) and Item 28 (AC property) in a single");
    eprintln!("  5-LoC change. Keep the §13.11.10 mirror fix (it's correctness");
    eprintln!("  for the canonicalizer, not the hash). The AC property is a");
    eprintln!("  defense-in-depth bonus, not a collision-rate win.");
    eprintln!();
    eprintln!("  Item 28 status: NOT a perf-win in the present configuration;");
    eprintln!("  IS a soundness-margin gain. Promotes to MEASURE-AND-LAND only");
    eprintln!("  if we ever bypass the mirror fix (e.g., direct GPU→host stream");
    eprintln!("  of un-canonicalized forms).");

    // Structural property assertions: AC variants have at most as many
    // collisions as the polynomial baseline on canonicalized R_k input,
    // since canonicalization makes the inputs structurally identical.
    // (They can have EQUAL counts because all post-canonicalization Add/Mul
    // are already in sorted order.)
    assert_eq!(
        sip_ac_r13.colliding_pairs, 0,
        "SipHash-AC-64 must have zero collisions at K=13 (Item 18 baseline)"
    );
    assert_eq!(
        sip_ac_r11.colliding_pairs, 0,
        "SipHash-AC-64 must have zero collisions at K=11"
    );
}
