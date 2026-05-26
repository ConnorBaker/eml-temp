#!/usr/bin/env python3
"""
D-finite recurrence guessing for a historical |R_K| sequence. The embedded
prefix predates the 2026-05-25 F4 audit, which verified that the current
`sat-explore` exact-with-Undef low-K prefix is 4,13,85,722,7010,... rather
than 6,18,70,671,6400,... . Keep this script as a replay of the old NL3
rigid-test artifact until its input sequence is regenerated from the current
count context. Pure-Python implementation of
the algorithm Yurkevich (arXiv:2209.03059, "The art of algorithmic
guessing in gfun") describes for Maple's `gfun` package: for each
candidate pair (order r, polynomial-coefficient degree d), assemble
the homogeneous linear system in the unknown coefficients of the
operator

    L = sum_{i=0..r} P_i(K) * S^i,        L . |R_K| = 0

where S is the stride-2 shift operator (|R_K| is indexed by odd K, so
the recurrence relates |R_K|, |R_{K-2}|, ..., |R_{K-2r}|) and each
P_i is a polynomial in K of degree ≤ d.

Yurkevich's *rigid test* (eq. 4 of the paper): with N terms in hand,
an (r, d) operator with (r+1)(d+1) unknown coefficients (one of which
is fixed by normalization) needs

    (r+1)*(d+1) - 1  ≤  N - r

independent equations to be *honestly* identifiable. Any solution
found with fewer equations is a curve-fit, not a guess.

We solve the homogeneous system exactly via SymPy rationals (the
nullspace of an integer matrix). Any one-dimensional nullspace
indicates a unique candidate recurrence; we then *re-verify* by
substituting back. The script is self-contained: no SageMath /
ore_algebra dependency. SymPy is the only requirement.

Run from the project devshell:

    nix develop .#cuda --command python3 crates/eqsat-synth-spike/tools/dfinite_guess.py

The sequence values are pinned from
`crates/sat-explore/tests/r_k_inventory.rs` and the §13.11 anchors in
`docs/research/k_minimal_synthesis_strategies.md`.
"""

from __future__ import annotations

import sys
from fractions import Fraction
from typing import Optional

try:
    import sympy as sp
except ImportError:  # pragma: no cover - guidance for the operator
    sys.stderr.write(
        "sympy is required. Run through the project devshell:\n"
        "  nix develop .#cuda --command python3 "
        "crates/eqsat-synth-spike/tools/dfinite_guess.py\n"
    )
    raise


# Historical |R_K| anchors used by the NL3 recurrence replay.
# WARNING: the low-K prefix is stale relative to the 2026-05-25 F4 audit.
# Current `sat-explore` exact-with-Undef counts are
# 4,13,85,722,7010,72946,795592 for K=1..13. Do not promote this script's
# output as evidence for the current count context until the input sequence is
# regenerated and the rigid-test sweep rerun.
R_K_MEASURED: dict[int, int] = {
    1: 6,
    3: 18,
    5: 70,
    7: 671,
    9: 6400,
    11: 72946,
    13: 795592,
    15: 9777461,
    17: 103_019_380,
    # K=19: Grace Blackwell GPU frontier/Scheme A context. Same-host 128-bit
    # baseline also gives 1,065,066,195; the RTX 4090 anchor differs by 2
    # forms (1,065,066,193).
    19: 1_065_066_195,
}
# Historical anchor retained for the prediction-vs-anchor printout in the
# curve-fit detection logic.
R_K17_ANCHOR_APPROX = 91_400_000  # frontier-DP, faithful+approximate


def stride2_index(k: int) -> int:
    """Map odd K -> 0-based dense index."""
    assert k % 2 == 1 and k >= 1
    return (k - 1) // 2


def build_homogeneous_system(
    values: list[int],
    r: int,
    d: int,
    k_offset: int = 1,
    k_stride: int = 2,
) -> tuple[sp.Matrix, list[int], list[tuple[int, int]]]:
    """Assemble the linear system enforcing

        sum_{i=0..r} P_i(K) * a[K - 2i] = 0      for K_min ≤ K ≤ K_max

    where values[n] = a[k_offset + n*k_stride] and each P_i(K) =
    sum_{j=0..d} c_{i,j} * K^j.

    Returns (matrix, k_used, var_index) where:
      - rows of matrix correspond to K values where the recurrence
        applies (i.e. K - 2*r >= k_offset),
      - columns correspond to flattened coefficients (i, j),
      - var_index lists (i, j) per column.
    """
    n = len(values)
    # Largest k in the sample.
    k_max = k_offset + (n - 1) * k_stride
    # Smallest k for which a[K - 2r] is in-sample.
    k_min = k_offset + 2 * r  # since stride is 2 and r shifts of 2
    k_used = list(range(k_min, k_max + 1, k_stride))

    var_index: list[tuple[int, int]] = [
        (i, j) for i in range(r + 1) for j in range(d + 1)
    ]
    col_of = {ij: c for c, ij in enumerate(var_index)}

    rows: list[list[sp.Rational]] = []
    for k in k_used:
        row = [sp.Integer(0)] * len(var_index)
        for i in range(r + 1):
            shifted_k = k - 2 * i
            assert shifted_k >= k_offset
            idx = (shifted_k - k_offset) // k_stride
            a = values[idx]
            for j in range(d + 1):
                row[col_of[(i, j)]] += sp.Integer(a) * sp.Integer(k) ** j
        rows.append(row)
    return sp.Matrix(rows), k_used, var_index


def rigid_test_capacity(n_terms: int, r: int, d: int) -> tuple[int, int, bool]:
    """Yurkevich rigid bound: unknowns ≤ equations available."""
    unknowns = (r + 1) * (d + 1) - 1   # normalize one coefficient
    equations = n_terms - r            # rows of the system
    return unknowns, equations, unknowns <= equations


def fmt_poly(coeffs_in_K: list[sp.Rational]) -> str:
    """Pretty-print a polynomial in K from low-degree to high-degree
    coefficient list."""
    K = sp.symbols("K")
    poly = sum(c * K ** j for j, c in enumerate(coeffs_in_K))
    return sp.sstr(sp.simplify(poly))


def try_recurrence(
    values: list[int],
    r: int,
    d: int,
    k_offset: int = 1,
    k_stride: int = 2,
) -> Optional[dict]:
    """Return a dict describing the unique non-trivial solution, or
    None if the nullspace is empty / multi-dimensional / spurious."""
    M, k_used, var_index = build_homogeneous_system(
        values, r, d, k_offset=k_offset, k_stride=k_stride
    )
    null = M.nullspace()
    if not null:
        return None
    if len(null) > 1:
        # Multi-dimensional nullspace = under-determined system; not a
        # unique recurrence. Treat as a "no guess" outcome.
        return {
            "status": "underdetermined",
            "nullspace_dim": len(null),
            "rows": M.rows,
            "cols": M.cols,
            "k_used": k_used,
        }
    vec = null[0]
    # Normalize so leading non-zero entry == 1, then reconstruct
    # polynomials P_0..P_r.
    coeffs_per_op: list[list[sp.Rational]] = [
        [sp.Rational(0)] * (d + 1) for _ in range(r + 1)
    ]
    for col, (i, j) in enumerate(var_index):
        coeffs_per_op[i][j] = vec[col, 0]

    # Drop a trivial all-zero solution (shouldn't happen for nullspace).
    if all(all(c == 0 for c in cs) for cs in coeffs_per_op):
        return None
    # The leading-shift polynomial P_r should be non-zero for a genuine
    # order-r recurrence. If P_r is identically zero, the operator
    # reduces to a smaller order — flag as degenerate.
    if all(c == 0 for c in coeffs_per_op[r]):
        return {
            "status": "degenerate_order",
            "polys": coeffs_per_op,
            "nullspace_vec": vec,
            "rows": M.rows,
            "cols": M.cols,
            "k_used": k_used,
        }
    # Normalize: divide by content of P_r so the leading polynomial is
    # primitive integer.
    K = sp.symbols("K")
    Pr = sum(coeffs_per_op[r][j] * K ** j for j in range(d + 1))
    common = sp.gcd_list([c for cs in coeffs_per_op for c in cs if c != 0])
    if common != 0:
        for i in range(r + 1):
            for j in range(d + 1):
                coeffs_per_op[i][j] = sp.Rational(coeffs_per_op[i][j], common)

    return {
        "status": "ok",
        "polys": coeffs_per_op,
        "rows": M.rows,
        "cols": M.cols,
        "k_used": k_used,
    }


def verify(
    polys: list[list[sp.Rational]],
    values: list[int],
    k_offset: int,
    k_stride: int,
) -> list[tuple[int, sp.Rational]]:
    """Plug each available K into the recurrence and report residuals."""
    r = len(polys) - 1
    d = len(polys[0]) - 1
    residuals: list[tuple[int, sp.Rational]] = []
    n = len(values)
    k_max = k_offset + (n - 1) * k_stride
    k_min = k_offset + 2 * r
    for k in range(k_min, k_max + 1, k_stride):
        acc = sp.Integer(0)
        for i in range(r + 1):
            shifted_k = k - 2 * i
            idx = (shifted_k - k_offset) // k_stride
            a = values[idx]
            poly_val = sum(polys[i][j] * sp.Integer(k) ** j for j in range(d + 1))
            acc += poly_val * a
        residuals.append((k, sp.simplify(acc)))
    return residuals


def predict_forward(
    polys: list[list[sp.Rational]],
    values: list[int],
    k_offset: int,
    k_stride: int,
    extend_to_k: int,
) -> list[tuple[int, sp.Rational]]:
    """Apply the recurrence forward to predict |R_K| for K > max measured."""
    r = len(polys) - 1
    d = len(polys[0]) - 1
    seq: list[sp.Rational] = [sp.Integer(v) for v in values]
    k_max_have = k_offset + (len(seq) - 1) * k_stride
    out: list[tuple[int, sp.Rational]] = []
    k = k_max_have + k_stride
    K = sp.symbols("K")
    while k <= extend_to_k:
        # Solve P_0(k) * a[k] + sum_{i>=1} P_i(k) * a[k - 2i] = 0
        lead_poly = sum(polys[0][j] * sp.Integer(k) ** j for j in range(d + 1))
        if lead_poly == 0:
            out.append((k, sp.nan))
            return out
        rhs = sp.Integer(0)
        for i in range(1, r + 1):
            shifted_k = k - 2 * i
            idx = (shifted_k - k_offset) // k_stride
            if idx < 0 or idx >= len(seq):
                rhs = sp.nan
                break
            poly_val = sum(polys[i][j] * sp.Integer(k) ** j for j in range(d + 1))
            rhs += poly_val * seq[idx]
        if rhs is sp.nan:
            out.append((k, sp.nan))
            return out
        a_k = sp.simplify(-rhs / lead_poly)
        seq.append(a_k)
        out.append((k, a_k))
        k += k_stride
    return out


def main() -> int:
    ks_sorted = sorted(R_K_MEASURED)
    assert ks_sorted == [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]
    values = [R_K_MEASURED[k] for k in ks_sorted]
    n = len(values)

    print("=" * 72)
    print(" D-FINITE GUESSING for |R_K|  (Yurkevich rigid-test methodology) ")
    print("=" * 72)
    print(" WARNING: replaying historical stale count prefix; see file header.")
    print(f" Sequence (historical NL3 replay input, not current F4 counts):")
    for k in ks_sorted:
        print(f"   |R_{k:>2}| = {R_K_MEASURED[k]:>12,}")
    print(f"   |R_17| historical anchor (faithful+approximate): "
          f"{R_K17_ANCHOR_APPROX:,}")
    print(f" N = {n} terms.")
    print()

    # Sweep (r, d) up to (3, 3). Mark each pair HONEST or
    # UNDERDETERMINED per Yurkevich's rigid bound, regardless of
    # whether the linear solver finds a solution.
    candidates = [(r, d) for r in range(1, 4) for d in range(0, 4)]
    rows_summary: list[dict] = []
    successes: list[dict] = []

    for (r, d) in candidates:
        unknowns, equations, honest = rigid_test_capacity(n, r, d)
        tag = "HONEST" if honest else "UNDERDETERMINED"
        print(f"--- (r={r}, d={d}) :: unknowns={unknowns} equations={equations}  [{tag}]")
        result = try_recurrence(values, r, d, k_offset=1, k_stride=2)
        if result is None:
            print("    No non-trivial recurrence found (system has full rank).")
            rows_summary.append({
                "r": r, "d": d, "unknowns": unknowns, "equations": equations,
                "honest": honest, "outcome": "no_solution",
            })
            continue
        if result["status"] == "underdetermined":
            print(f"    Nullspace dim = {result['nullspace_dim']}; "
                  "multi-parameter family, not a unique guess.")
            rows_summary.append({
                "r": r, "d": d, "unknowns": unknowns, "equations": equations,
                "honest": honest, "outcome": "multidim_nullspace",
                "nullspace_dim": result["nullspace_dim"],
            })
            continue
        if result["status"] == "degenerate_order":
            print(f"    P_{r}(K) ≡ 0; degenerate (order < {r}).")
            rows_summary.append({
                "r": r, "d": d, "unknowns": unknowns, "equations": equations,
                "honest": honest, "outcome": "degenerate",
            })
            continue
        # status == ok
        polys = result["polys"]
        print("    Candidate recurrence found:")
        for i, cs in enumerate(polys):
            print(f"      P_{i}(K) = {fmt_poly(cs)}")
        residuals = verify(polys, values, k_offset=1, k_stride=2)
        nonzero = [(k, res) for k, res in residuals if res != 0]
        print(f"    Verification residuals across K∈"
              f"[{residuals[0][0]}, {residuals[-1][0]}]: "
              f"{'ALL ZERO' if not nonzero else f'{len(nonzero)} nonzero'}")
        if nonzero:
            print("    Spurious / curve-fit (non-zero residual). Discarding.")
            rows_summary.append({
                "r": r, "d": d, "unknowns": unknowns, "equations": equations,
                "honest": honest, "outcome": "residual_nonzero",
            })
            continue
        preds = predict_forward(polys, values, 1, 2, 23)
        pred_dict = {k: v for k, v in preds}
        # K=17 and K=19 are now fit inputs; forward predictions start at K=21.
        k21 = pred_dict.get(21)
        k23 = pred_dict.get(23)
        # Integer-output sanity: a genuine D-finite recurrence with
        # integer-polynomial coefficients applied to an integer
        # sequence must yield integer values forward. Non-integer
        # forward values are the smoking gun for an exact-fit / curve-
        # fit artifact.
        integer_forward = all(
            v is not None and v is not sp.nan and sp.simplify(v).is_integer
            for v in (k21, k23)
        )
        if not integer_forward:
            print("    !!! Forward prediction is NON-INTEGER for K∈{21,23}.")
            print("    !!! Curve-fit artifact, not a genuine recurrence.")
            rows_summary.append({
                "r": r, "d": d, "unknowns": unknowns, "equations": equations,
                "honest": honest, "outcome": "non_integer_forward",
                "k21": k21, "k23": k23,
            })
            continue
        # K=17 and K=19 are now fit inputs; the next forward prediction is K=21.
        if k21 is not None and k21 is not sp.nan:
            try:
                print(f"    Predicted |R_21| = {float(k21):.6e}")
            except (TypeError, ValueError):
                print(f"    Predicted |R_21| = {k21}")
        if k23 is not None and k23 is not sp.nan:
            try:
                print(f"    Predicted |R_23| = {float(k23):.6e}")
            except (TypeError, ValueError):
                print(f"    Predicted |R_23| = {k23}")
        successes.append({
            "r": r, "d": d, "polys": polys,
            "k21": k21, "k23": k23,
        })
        rows_summary.append({
            "r": r, "d": d, "unknowns": unknowns, "equations": equations,
            "honest": honest, "outcome": "fit",
            "k21": k21, "k23": k23,
        })
        print()

    print()
    print("=" * 72)
    print(" SUMMARY")
    print("=" * 72)
    print(f"{'r':>2} {'d':>2} {'unk':>4} {'eq':>4} {'honest':>7}  outcome")
    for row in rows_summary:
        print(
            f"{row['r']:>2} {row['d']:>2} {row['unknowns']:>4} "
            f"{row['equations']:>4} {('Y' if row['honest'] else 'N'):>7}  "
            f"{row['outcome']}"
        )
    print()
    if successes:
        honest_hits = [s for s in successes
                       if rigid_test_capacity(n, s["r"], s["d"])[2]]
        if honest_hits:
            print(f"HONEST FITS: {len(honest_hits)} candidate recurrence(s).")
            for s in honest_hits:
                print(f"  (r={s['r']}, d={s['d']})  |R_21| = {s['k21']}  "
                      f"|R_23| = {s['k23']}")
            print("VERDICT: SEQUENCE IS D-FINITE OF LOW ORDER (provisional, "
                  "needs |R_21| precise measurement to confirm).")
        else:
            print("Only UNDERDETERMINED fits found (curve-fits, not honest).")
            print(f"VERDICT: INCONCLUSIVE at N={n} — need K=21/23 to test "
                  "honestly at (r,d) requiring more equations.")
    else:
        print("No fits at any (r, d) up to (3, 3).")
        print("VERDICT: SEQUENCE IS D-ALGEBRAIC OR HIGHER-ORDER D-FINITE "
              "(or D-finite with order/degree beyond (3,3)).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
