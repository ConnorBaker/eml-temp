//! Trace-metrics harness for the target-directed narrowing goal graph.
//!
//! Ignored by default because it is an audit/measurement harness, not a
//! semantic regression test. Run with:
//!
//! ```text
//! cargo test -p sat-explore --test narrowing_trace_metrics -- --ignored --nocapture
//! ```

use sat_explore::k5::Canon;
use sat_explore::k15::canon_size_class;
use sat_explore::narrowing::{NarrowCtx, NarrowEvent};

#[derive(Debug, Default)]
struct TraceMetrics {
    events: usize,
    enters: usize,
    memo_hits: usize,
    enum_calls: usize,
    splits: usize,
    budget_prunes: usize,
    child_results: usize,
    child_successes: usize,
    assembles: usize,
    fast_fails: usize,
}

fn summarize(trace: &[NarrowEvent]) -> TraceMetrics {
    let mut metrics = TraceMetrics {
        events: trace.len(),
        ..TraceMetrics::default()
    };

    for event in trace {
        match event {
            NarrowEvent::Enter { .. } => metrics.enters += 1,
            NarrowEvent::MemoHit { .. } => metrics.memo_hits += 1,
            NarrowEvent::EnumerateStart { .. } => metrics.enum_calls += 1,
            NarrowEvent::SplitGenerated { .. } => metrics.splits += 1,
            NarrowEvent::BudgetPruned { .. } => metrics.budget_prunes += 1,
            NarrowEvent::ChildResult { success, .. } => {
                metrics.child_results += 1;
                metrics.child_successes += usize::from(*success);
            }
            NarrowEvent::Assemble { success, .. } => {
                metrics.assembles += usize::from(*success);
            }
            NarrowEvent::SizeClassFastFail { .. } => metrics.fast_fails += 1,
            NarrowEvent::BaseLeaf { .. }
            | NarrowEvent::RejectEvenK { .. }
            | NarrowEvent::EnumerateDone { .. } => {}
            _ => {}
        }
    }

    metrics
}

fn run_case(label: &str, target: Canon, k: usize, expect_success: bool) {
    let size_class = canon_size_class();
    let mut ctx = NarrowCtx::new(size_class);
    ctx.enable_trace();

    let tree = ctx.narrow(&target, k);
    assert_eq!(
        tree.is_some(),
        expect_success,
        "unexpected success state for {label}"
    );
    if let Some(tree) = &tree {
        assert_eq!(tree.size(), k);
        assert_eq!(tree.canonicalize(), target);
    }

    let metrics = summarize(ctx.trace());
    eprintln!(
        "{label}\t{k}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        expect_success,
        ctx.memo.len(),
        metrics.events,
        metrics.enters,
        metrics.memo_hits,
        metrics.enum_calls,
        metrics.splits,
        metrics.budget_prunes,
        metrics.child_results,
        metrics.child_successes,
        metrics.assembles,
        metrics.fast_fails
    );
}

#[test]
#[ignore = "audit harness; emits trace metric table"]
fn narrowing_trace_metrics_fast_targets() {
    eprintln!(
        "target\tk\texpect_success\tmemo\tevents\tenters\tmemo_hits\tenum_calls\tsplits\tbudget_prunes\tchild_results\tchild_successes\tassembles\tfast_fails"
    );

    run_case(
        "K15_Add_Var0_Var1",
        Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1)),
        15,
        true,
    );
    run_case(
        "K11_Sub_Var0_Var1",
        Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1)),
        11,
        true,
    );
    run_case("K11_Ln_Var0", Canon::Ln(Box::new(Canon::Var0)), 11, true);
}
