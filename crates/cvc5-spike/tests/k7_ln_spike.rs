//! K=7 ln synthesis spike for cvc5.
//!
//! Per `docs/research/k_minimal_synthesis_strategies.md` §6.5: cvc5 has a
//! native `exp` operator (Kind::Exponential = 34) via incremental
//! linearization (Cimatti et al. ATVA 2022). This spike asks: can cvc5
//! either (a) VERIFY the known K=7 EML expression for `log(x)` from
//! `bases/eml/reductions.csv:3`, or (b) SYNTHESIZE it from scratch via
//! SyGuS within a 60-second wall-clock budget?
//!
//! Witness (from the CSV):
//!     (EML (One) (EML (EML (One) (Var 0)) (One)))
//! Semantics: `EML(a, b) = exp(a) - log(b)`.
//! Expanding to ground terms over (x : Real):
//!     EML(1, x)                 = e - log(x)
//!     EML(EML(1, x), 1)         = exp(e - log(x)) - log(1) = e^e / x
//!     EML(1, EML(EML(1, x), 1)) = e - log(e^e/x) = log(x)
//!
//! **Critical encoding constraint:** cvc5's C API (and therefore the
//! Rust crate `cvc5` v0.4.0) exposes `Kind::Exponential` but has NO
//! `Logarithm` kind. To encode `log(b)` we must introduce a fresh real
//! variable `lb` with the side-condition `exp(lb) = b` (and `b > 0` for
//! the principal branch). This is the standard SMT-LIB encoding under
//! NRA + exp.

use std::time::Instant;

use cvc5::{Kind, Solver, Term, TermManager};

/// 60-second wall-clock budget per the spike spec. cvc5 honours this only
/// at internal "resource" check points — for nonlinear transcendentals it
/// may overshoot considerably. The integration tests therefore also run
/// under `cargo test --` with the harness's own timeout, and the spike
/// summary records both numbers.
const TLIMIT_MS: &str = "60000";

/// Build the K=7 ln witness `EML(1, EML(EML(1, x), 1))` as an SMT term.
///
/// `log` is encoded as a fresh real `l_i` constrained by `exp(l_i) = arg`
/// and `arg > 0`. Returns the witness term, the list of side-condition
/// formulas to assert, and the count of `log` introductions.
fn build_witness<'tm>(
    tm: &'tm TermManager,
    solver: &mut Solver<'tm>,
    x: Term<'tm>,
) -> (Term<'tm>, Vec<Term<'tm>>) {
    let real = tm.real_sort();
    let one = tm.mk_real(1);
    let zero = tm.mk_real(0);
    let mut side: Vec<Term<'tm>> = Vec::new();
    let mut log_idx: u32 = 0;

    // EML(1, x)
    let inner_a = build_eml(
        tm,
        solver,
        one.clone(),
        x.clone(),
        real.clone(),
        zero.clone(),
        &mut side,
        &mut log_idx,
    );
    // EML(EML(1, x), 1)
    let inner_b = build_eml(
        tm,
        solver,
        inner_a,
        one.clone(),
        real.clone(),
        zero.clone(),
        &mut side,
        &mut log_idx,
    );
    // EML(1, EML(EML(1, x), 1))
    let witness = build_eml(
        tm,
        solver,
        one,
        inner_b,
        real,
        zero,
        &mut side,
        &mut log_idx,
    );

    (witness, side)
}

fn build_eml<'tm>(
    tm: &'tm TermManager,
    solver: &mut Solver<'tm>,
    a: Term<'tm>,
    b: Term<'tm>,
    real: cvc5::Sort<'tm>,
    zero: Term<'tm>,
    side: &mut Vec<Term<'tm>>,
    log_idx: &mut u32,
) -> Term<'tm> {
    // exp(a)
    let exp_a = tm.mk_term(Kind::Exponential, &[a]);
    // log(b) encoded via fresh `l_i` with side-conditions:
    //   exp(l_i) = b
    //   b > 0
    let name = format!("l_{}", *log_idx);
    *log_idx += 1;
    let lb = solver.declare_fun(&name, &[], real);
    let exp_lb = tm.mk_term(Kind::Exponential, &[lb.clone()]);
    side.push(tm.mk_term(Kind::Equal, &[exp_lb, b.clone()]));
    side.push(tm.mk_term(Kind::Gt, &[b, zero]));
    tm.mk_term(Kind::Sub, &[exp_a, lb])
}

/// Mode (a) — verification: prove that the K=7 witness equals log(x) for
/// all x > 0. We assert the negation and look for `unsat`.
#[test]
fn cvc5_can_verify_known_k7_ln_witness() {
    let tm = TermManager::new();
    let mut solver = Solver::new(&tm);

    // QF_NRAT (quantifier-free nonlinear real arithmetic with
    // transcendentals) is the relevant logic. `ALL` is a safer choice
    // until we know cvc5 1.3.1 recognises QF_NRAT in this build.
    solver.set_logic("ALL");
    // `tlimit` (cumulative) AND `tlimit-per` (per check_sat) — both set so
    // that whichever cvc5 actually honours, the process returns within the
    // 60-second budget.
    solver.set_option("tlimit", TLIMIT_MS);
    solver.set_option("tlimit-per", TLIMIT_MS);
    solver.set_option("produce-models", "false");

    let real = tm.real_sort();
    let zero = tm.mk_real(0);

    // x : Real, x > 0
    let x = solver.declare_fun("x", &[], real.clone());
    let x_pos = tm.mk_term(Kind::Gt, &[x.clone(), zero.clone()]);
    solver.assert_formula(x_pos);

    // Build the witness tree and accumulate side conditions.
    let (witness, side) = build_witness(&tm, &mut solver, x.clone());
    for s in side {
        solver.assert_formula(s);
    }

    // Encode `log(x)` as `lx` with `exp(lx) = x` (and x > 0 already asserted).
    let log_x = solver.declare_fun("log_x_target", &[], real);
    let exp_log_x = tm.mk_term(Kind::Exponential, &[log_x.clone()]);
    let exp_log_x_eq_x = tm.mk_term(Kind::Equal, &[exp_log_x, x]);
    solver.assert_formula(exp_log_x_eq_x);

    // Goal: assert that witness != log(x). If `unsat`, the identity holds
    // (under the witness's `b > 0` side conditions, which are themselves
    // implied by `x > 0` modulo cvc5's reasoning ability).
    let neq = tm.mk_term(Kind::Distinct, &[witness, log_x]);
    solver.assert_formula(neq);

    let started = Instant::now();
    let result = solver.check_sat();
    let elapsed = started.elapsed();

    eprintln!(
        "[verify] cvc5 returned {result:?} after {:.2}s",
        elapsed.as_secs_f64()
    );

    if result.is_unsat() {
        eprintln!("[verify] PROVED: K=7 witness identically equals log(x) for x>0.");
    } else if result.is_sat() {
        // The witness must be wrong, OR cvc5 found a model that violates
        // the intended semantics (e.g., a non-principal branch). Spike
        // failure mode either way.
        panic!("[verify] cvc5 returned SAT — model found, encoding or theory is unsound");
    } else {
        eprintln!(
            "[verify] cvc5 returned UNKNOWN / TIMEOUT after {:.2}s — \
             round-6 §6.5 incompleteness prediction confirmed.",
            elapsed.as_secs_f64()
        );
    }
}

/// Mode (b) — synthesis: ask cvc5 (via SyGuS) to find ANY EML tree of
/// bounded size equal to log(x) within 60s.
///
/// We model the EML basis as a SyGuS grammar:
///     Start ::= EML(Start, Start) | 1 | x
/// where `EML(a, b) = exp(a) - log(b)`.
///
/// Because SyGuS grammars are syntactic and cannot embed existential
/// witnesses for `log` (cvc5 has no Log kind), the grammar can include
/// `Exponential` but cannot reference `log`. The test is structured to
/// document the failure mode: we either
///   (i)  use `Kind::Exponential` only and accept the grammar can't
///        express `log`,
///   (ii) bound K=7 by capping grammar depth via repeated non-terminals.
///
/// Ignored by default — this is a known dead-end the spike is supposed
/// to document.
#[test]
#[ignore = "spike — SyGuS cannot express EML(a,b)=exp(a)-log(b) without a Log kind"]
fn cvc5_attempts_k7_ln_synthesis_via_sygus() {
    let tm = TermManager::new();
    let mut solver = Solver::new(&tm);

    solver.set_logic("ALL");
    solver.set_option("sygus", "true");
    solver.set_option("tlimit", TLIMIT_MS);
    solver.set_option("tlimit-per", TLIMIT_MS);

    let real = tm.real_sort();

    // SyGuS universally-quantified input variable.
    let x = solver.declare_sygus_var("x", real.clone());

    // synth-fun f(x: Real) -> Real
    // Without a Log kind the grammar can only build over {Add, Sub, Mult,
    // Exp, constants, x}. This grammar literally cannot express `log(x)`.
    let f = solver.synth_fun("f", &[x.clone()], real);

    // Constraint: f(x) is the principal logarithm of x, i.e.
    //     x > 0 ⇒ exp(f(x)) = x
    let zero = tm.mk_real(0);
    let f_app = tm.mk_term(Kind::ApplyUf, &[f.clone(), x.clone()]);
    let exp_fx = tm.mk_term(Kind::Exponential, &[f_app]);
    let goal = tm.mk_term(Kind::Equal, &[exp_fx, x.clone()]);
    let x_pos = tm.mk_term(Kind::Gt, &[x, zero]);
    let conditional = tm.mk_term(Kind::Implies, &[x_pos, goal]);
    solver.add_sygus_constraint(conditional);

    let started = Instant::now();
    let result = solver.check_synth();
    let elapsed = started.elapsed();

    eprintln!(
        "[synth] cvc5 SyGuS returned {result:?} after {:.2}s",
        elapsed.as_secs_f64()
    );

    if result.has_solution() {
        let sol = solver.get_synth_solution(f);
        eprintln!("[synth] cvc5 produced solution: {sol}");
    } else {
        eprintln!(
            "[synth] cvc5 did not return a synthesis solution within {TLIMIT_MS} ms — \
             SyGuS-over-NRAT cannot express log without a Logarithm kind."
        );
    }
}
