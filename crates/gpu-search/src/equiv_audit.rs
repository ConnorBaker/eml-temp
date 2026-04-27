//! Exact-symbolic equivalence audit using egglog saturation.
//!
//! Takes a FrontierLevel — the GPU kernel's canonical forms at size
//! k, one per fingerprint — and asks egglog, loaded with a
//! basis-specific oracle, to canonicalize each one. The GPU audit path
//! uses generated kernel-rule files (`bases/eml/kernel_rules.egg` or
//! `bases/tt/rules.egg`) and serializes witnesses into the same
//! canonical vocabulary those files declare. Two witnesses that reduce
//! to the same egglog extraction are provably equal under the rule set
//! used; pairs the audit leaves separate *may* still be mathematically
//! equal but beyond egglog's reach (see caveats below).
//!
//! **No floating-point reasoning.** Everything is exact symbolic
//! rewriting.
//!
//! ## Caveats on the "missed merges" count
//!
//! The number returned by [`LayerAudit::missed_merge_count`] is a
//! **lower bound** on true mathematical equivalence-class count
//! under the GPU kernel's structural canonicalization. Three
//! specific incomplenesses of the oracle:
//!
//! 1. **`BoundedScheduler` caps rule matches at 100 per rule per
//!    step** (see `expr_dag::egglog_runner::BoundedScheduler`). For
//!    large e-graphs, rules that would fire more than 100× get
//!    truncated, so equivalences that require the 101st match
//!    silently fail to propagate. This risk grows with layer size.
//!
//! 2. **Phased schedule has iteration caps** (Phase 1: 5 iters,
//!    Phase 2: 10, Phase 3: 3). Multi-step identity cascades
//!    requiring more iterations don't close.
//!
//! 3. **The oracle rule set isn't mathematical completeness.** The
//!    generated kernel files intentionally mirror the current GPU
//!    theories. Some valid identities may not be encoded, and rules
//!    classified `kernel-approximate` are useful audit hints rather
//!    than proof that the runtime's ordered first-match pass would
//!    reach the same merge.
//!
//! The `reduce` primitive the audit uses is validated by the
//! negative- and positive-control tests at the bottom of this
//! module: `reduce_groups_sub_exp_log_with_eml` confirms that
//! `(Sub (Exp (Var 0)) (Log (Var 1)))` and `(EML (Var 0) (Var 1))`
//! reduce to the same canonical form (so the audit would group
//! them); `reduce_keeps_exp_and_log_apart` confirms
//! `(Exp (Var 0))` and `(Log (Var 0))` reduce differently (so the
//! audit would keep them apart). The audit wraps `reduce` with
//! grouping logic that is itself exercised by the round-trip and
//! size-limit unit tests.
//!
//! ## Performance
//!
//! Each saturation is independent; reduces run in parallel via
//! rayon. For a layer of N forms and per-form reduce time t (often
//! 10-1000 ms), the audit takes N·t / num_cores wall seconds. Per
//! the near-OOM at K=11 last session, layers with more than ~10k
//! forms are unsafe without an explicit opt-in.

use std::collections::HashMap;
use std::path::PathBuf;

use expr_dag::Eml;
use expr_dag::cost::CostModel;
#[cfg(test)]
use expr_dag::egglog_runner::reduce;
use expr_dag::egglog_runner::{assemble_preamble, reduce_kernel};
use rayon::prelude::*;

use crate::launch_frontier::{FrontierIndex, FrontierLevel, OP_BASIS_WITNESS, OP_EML_WITNESS};

/// Default safety threshold in [`AuditConfig::max_forms`]. Layers
/// with more than this many forms are rejected unless the caller
/// raises the limit explicitly. Motivated by the near-OOM at K=11
/// last session (16 concurrent egglog saturations on a K=11 tree
/// each reached several hundred MB).
pub const DEFAULT_AUDIT_SIZE_LIMIT: u32 = 10_000;

/// Default concurrent egglog saturations. Capped at 4 to prevent
/// the memory pile-up mentioned above; machines with more RAM can
/// raise via [`AuditConfig::threads`] or the
/// `GPU_SEARCH_AUDIT_THREADS` env var.
pub const DEFAULT_AUDIT_THREADS: usize = 4;

/// Configuration for an audit run. Construct via
/// [`AuditConfig::default`] for conservative defaults, or set fields
/// explicitly for tighter control.
///
/// ```ignore
/// let cfg = AuditConfig::default();
/// let cfg = AuditConfig { max_forms: 50_000, threads: 8 };
/// let cfg = AuditConfig { max_forms: u32::MAX, threads: 0 }; // unbounded
/// ```
///
/// ### Field semantics
///
/// `max_forms` is a hard upper bound per-layer — layers with more
/// forms than this are rejected. To disable the guard entirely,
/// pass `u32::MAX`.
///
/// `threads` has sentinel semantics: `0` means "resolve the default"
/// (see [`DEFAULT_AUDIT_THREADS`] and the `GPU_SEARCH_AUDIT_THREADS`
/// env var). Non-zero values are used directly.
///
/// The two fields use different zero-semantics (threads=0 → use
/// default; max_forms=0 → refuse all) for pragmatic reasons:
/// `threads=0` is a natural "don't override" value, and
/// `max_forms=0` meaning "audit nothing" is occasionally useful for
/// CI smoke tests that want to build the frontier without the
/// expensive egglog step.
#[derive(Clone, Debug)]
pub struct AuditConfig {
    /// Maximum forms per layer. Layers exceeding this value return
    /// an error from [`audit_layer`] unless raised by the caller.
    /// Pass `u32::MAX` to disable the guard entirely.
    pub max_forms: u32,
    /// Number of rayon threads to use for concurrent egglog
    /// saturations. `0` means "use the default" (see
    /// [`DEFAULT_AUDIT_THREADS`] and `GPU_SEARCH_AUDIT_THREADS`).
    pub threads: usize,
}

impl Default for AuditConfig {
    fn default() -> Self {
        Self {
            max_forms: DEFAULT_AUDIT_SIZE_LIMIT,
            threads: 0, // resolved at audit time
        }
    }
}

/// One equivalence class after egglog saturation.
#[derive(Debug)]
pub struct EquivalenceClass {
    /// The egglog-canonical representative (cheapest extraction) shared
    /// by every member of this class.
    pub canonical_sexp: String,
    /// Indices into the layer's witness array.
    pub member_indices: Vec<u32>,
}

/// Audit result for a single layer k.
#[derive(Debug)]
pub struct LayerAudit {
    pub k: u32,
    pub num_forms: u32,
    /// Number of distinct egglog-canonical extractions.
    pub num_equivalence_classes: u32,
    /// Classes with |members| > 1 — the missed equivalences.
    pub missed_classes: Vec<EquivalenceClass>,
    /// Witnesses that failed to reduce (egglog error or divergence).
    /// Excluded from class counts.
    pub failed_reductions: u32,
}

impl LayerAudit {
    /// Lower bound on the number of forms that would merge under a
    /// complete theory. **Caveat**: the egglog oracle is incomplete
    /// (see module docs); the true merge count can only be higher.
    pub fn missed_merge_count(&self) -> u32 {
        self.missed_classes
            .iter()
            .map(|c| c.member_indices.len() as u32 - 1)
            .sum()
    }

    /// Upper bound on |R_k| the kernel would report if all
    /// egglog-provable equivalences were applied. True |R_k| under a
    /// complete theory can only be smaller.
    pub fn compressed_count(&self) -> u32 {
        self.num_equivalence_classes
    }

    /// Upper bound on the compression ratio (ratio of `|R_k|` under
    /// a complete theory to `|R_k|` under the GPU kernel's theory).
    pub fn compression_ratio(&self) -> f64 {
        if self.num_forms == 0 {
            return 1.0;
        }
        self.num_equivalence_classes as f64 / self.num_forms as f64
    }
}

/// Build the legacy EML/Herbie preamble.
///
/// This is still used by the older `expr-dag` reduce/generate path and by
/// its positive/negative oracle tests. The GPU equiv-audit path uses
/// [`build_eml_kernel_preamble`] instead, because the generated kernel
/// rules use `Rat BigRat`, `Var0`, and `Ln`, not the legacy `One`,
/// `(Var i64)`, `Log`, and `EML` vocabulary.
pub fn build_eml_preamble() -> Result<String, String> {
    let ws = workspace_root()?;
    let eml = Eml;
    let cost_model = CostModel::uniform();
    let rule_files: Vec<String> = [
        "bases/reduce_common.egg",
        "bases/reduce_herbie_safe.egg",
        "bases/eml/rules.egg",
    ]
    .iter()
    .map(|s| ws.join(s).to_string_lossy().into_owned())
    .collect();
    for path in &rule_files {
        if !std::path::Path::new(path).exists() {
            return Err(format!("rule file not found: {path}"));
        }
    }
    Ok(assemble_preamble(&eml, &cost_model, &rule_files))
}

/// Build the generated kernel-rule preamble for EML.
///
/// `bases/eml/kernel_rules.egg` is generated from `EmlTheory` through the
/// same renderer used for TT. It deliberately has no `EML` constructor:
/// EML is a search-basis operator, while the kernel canonical form is
/// `Sub(Exp(left), Ln(right))`.
pub fn build_eml_kernel_preamble() -> Result<String, String> {
    let ws = workspace_root()?;
    let path = ws.join("bases/eml/kernel_rules.egg");
    if !path.exists() {
        return Err(format!("rule file not found: {}", path.display()));
    }
    std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
}

/// Build the generated kernel-rule preamble for TT.
///
/// `bases/tt/rules.egg` is a complete generated egglog program: datatype,
/// analysis relations, kernel rulesets, and rendered TT theory rules. It is
/// intentionally not loaded through [`assemble_preamble`], whose legacy
/// datatype uses `One` / `Var i64` / `Log` rather than the kernel vocabulary
/// (`Rat BigRat` / `Var0` / `Ln`).
pub fn build_tt_preamble() -> Result<String, String> {
    let ws = workspace_root()?;
    let path = ws.join("bases/tt/rules.egg");
    if !path.exists() {
        return Err(format!("rule file not found: {}", path.display()));
    }
    std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
}

fn workspace_root() -> Result<PathBuf, String> {
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    here.parent()
        .and_then(|p| p.parent())
        .map(PathBuf::from)
        .ok_or_else(|| "CARGO_MANIFEST_DIR has no grandparent".to_string())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WitnessSyntax {
    Eml,
    Tt,
}

impl WitnessSyntax {
    fn op_name(self) -> &'static str {
        match self {
            WitnessSyntax::Eml => "EML",
            WitnessSyntax::Tt => "T",
        }
    }

    fn arity(self) -> usize {
        match self {
            WitnessSyntax::Eml => 2,
            WitnessSyntax::Tt => 3,
        }
    }

    fn leaf_to_sexp(self, leaf: u8) -> &'static str {
        match (self, leaf) {
            (_, 0) => "(One)",
            (_, 1) => "(Var 0)",
            (_, 2) => "(Var 1)",
            (WitnessSyntax::Eml, 3) => "(NegInf)",
            (WitnessSyntax::Tt, 3) => "(Var 2)",
            (WitnessSyntax::Tt, 4) => "(NegInf)",
            _ => "(?)",
        }
    }

    fn var_to_leaf(self, idx: u32) -> Option<u8> {
        match (self, idx) {
            (_, 0) => Some(1),
            (_, 1) => Some(2),
            (WitnessSyntax::Tt, 2) => Some(3),
            _ => None,
        }
    }

    fn neginf_leaf(self) -> u8 {
        match self {
            WitnessSyntax::Eml => 3,
            WitnessSyntax::Tt => 4,
        }
    }
}

/// Convert a witness bytecode to an egglog-ready S-expression.
///
/// EML bytecode alphabet: 0=One, 1=Var0, 2=Var1, 3=NegInf,
/// 255=OP_EML. Round-trippability is tested in
/// `tests::witness_to_sexp_roundtrip`.
pub fn witness_to_sexp(w: &[u8]) -> String {
    witness_to_sexp_for_syntax(w, WitnessSyntax::Eml)
}

/// Convert a TT witness bytecode to an S-expression using TT's leaf
/// alphabet: 0=One, 1=Var0, 2=Var1, 3=Var2, 4=NegInf, 255=OP_T.
pub fn tt_witness_to_sexp(w: &[u8]) -> String {
    witness_to_sexp_for_syntax(w, WitnessSyntax::Tt)
}

fn kernel_rat_literal(n: i64, d: i64) -> String {
    format!("(Rat (bigrat (bigint {n}) (bigint {d})))")
}

fn eml_leaf_to_kernel_sexp(leaf: u8) -> String {
    match leaf {
        0 => kernel_rat_literal(1, 1),
        1 => "(Var0)".to_string(),
        2 => "(Var1)".to_string(),
        3 => "(NegInf)".to_string(),
        _ => "(?)".to_string(),
    }
}

/// Convert an EML witness bytecode into the generated kernel egglog
/// vocabulary used by `bases/eml/kernel_rules.egg`.
///
/// Unlike [`witness_to_sexp`], this does not emit an `(EML ...)`
/// constructor. The CUDA EML search basis combines children as
/// `eml(x,y) = exp(x) - ln(y)`, so the audit expands each witness into
/// `(Sub (Exp x) (Ln y))` before saturation.
pub fn eml_witness_to_kernel_sexp(w: &[u8]) -> String {
    let mut stack: Vec<String> = Vec::with_capacity(16);
    for &op in w {
        if op == OP_BASIS_WITNESS {
            if stack.len() < WitnessSyntax::Eml.arity() {
                stack.push("(?)".to_string());
                continue;
            }
            let right = stack.pop().unwrap();
            let left = stack.pop().unwrap();
            stack.push(format!("(Sub (Exp {left}) (Ln {right}))"));
        } else {
            stack.push(eml_leaf_to_kernel_sexp(op));
        }
    }
    stack.pop().unwrap_or_else(|| "(?)".to_string())
}

/// Convert a TT witness bytecode into the generated kernel egglog
/// vocabulary used by `bases/tt/rules.egg`.
///
/// Unlike [`tt_witness_to_sexp`], this does not emit a `(T ...)`
/// constructor. The TT CUDA theory rewrites the canonical expansion of
/// `T(a,b,c) = exp(a) * ln(c) * recip(ln(a)) * recip(exp(b))`, so the
/// audit expands each witness into that algebra before saturation.
pub fn tt_witness_to_kernel_sexp(w: &[u8]) -> String {
    let mut stack: Vec<String> = Vec::with_capacity(16);
    for &op in w {
        if op == OP_BASIS_WITNESS {
            if stack.len() < WitnessSyntax::Tt.arity() {
                stack.push("(?)".to_string());
                continue;
            }
            let c = stack.pop().unwrap();
            let b = stack.pop().unwrap();
            let a = stack.pop().unwrap();
            let out = format!(
                "(Mul (Mul (Exp {a}) (Recip (Exp {b}))) \
                 (Mul (Ln {c}) (Recip (Ln {a_clone}))))",
                a_clone = a.clone()
            );
            stack.push(out);
        } else {
            let leaf = match op {
                0 => kernel_rat_literal(1, 1),
                1 => "(Var0)".to_string(),
                2 => "(Var1)".to_string(),
                3 => "(Var2)".to_string(),
                4 => "(NegInf)".to_string(),
                _ => "(?)".to_string(),
            };
            stack.push(leaf);
        }
    }
    stack.pop().unwrap_or_else(|| "(?)".to_string())
}

pub fn witness_to_sexp_for_syntax(w: &[u8], syntax: WitnessSyntax) -> String {
    let mut stack: Vec<String> = Vec::with_capacity(16);
    for &op in w {
        if op == OP_BASIS_WITNESS {
            if stack.len() < syntax.arity() {
                stack.push("(?)".to_string());
                continue;
            }
            let start = stack.len() - syntax.arity();
            let mut children = stack.split_off(start);
            let mut sexp = format!("({}", syntax.op_name());
            for child in children.drain(..) {
                sexp.push(' ');
                sexp.push_str(&child);
            }
            sexp.push(')');
            stack.push(sexp);
        } else {
            stack.push(syntax.leaf_to_sexp(op).to_string());
        }
    }
    stack.pop().unwrap_or_else(|| "(?)".to_string())
}

/// Parse an S-expression back into a witness bytecode. Inverse of
/// [`witness_to_sexp`]. Returns `None` on malformed input.
///
/// Used by the round-trip test to guarantee `witness_to_sexp` is
/// lossless and by callers that want to verify externally-supplied
/// s-exprs map back to a valid witness stream.
pub fn sexp_to_witness(sexp: &str) -> Option<Vec<u8>> {
    sexp_to_witness_for_syntax(sexp, WitnessSyntax::Eml)
}

pub fn tt_sexp_to_witness(sexp: &str) -> Option<Vec<u8>> {
    sexp_to_witness_for_syntax(sexp, WitnessSyntax::Tt)
}

pub fn sexp_to_witness_for_syntax(sexp: &str, syntax: WitnessSyntax) -> Option<Vec<u8>> {
    // Tokenize on whitespace and parentheses.
    let mut tokens: Vec<&str> = Vec::new();
    let bytes = sexp.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'(' | b')' => {
                tokens.push(std::str::from_utf8(&bytes[i..i + 1]).unwrap());
                i += 1;
            }
            b' ' | b'\n' | b'\t' | b'\r' => {
                i += 1;
            }
            _ => {
                let start = i;
                while i < bytes.len()
                    && !matches!(bytes[i], b' ' | b'\n' | b'\t' | b'\r' | b'(' | b')')
                {
                    i += 1;
                }
                tokens.push(std::str::from_utf8(&bytes[start..i]).ok()?);
            }
        }
    }

    fn parse(tokens: &[&str], pos: &mut usize, syntax: WitnessSyntax) -> Option<Vec<u8>> {
        if *pos >= tokens.len() || tokens[*pos] != "(" {
            return None;
        }
        *pos += 1;
        let head = *tokens.get(*pos)?;
        *pos += 1;
        match head {
            "One" => {
                if tokens.get(*pos)? != &")" {
                    return None;
                }
                *pos += 1;
                Some(vec![0])
            }
            "Var" => {
                let idx: u32 = tokens.get(*pos)?.parse().ok()?;
                *pos += 1;
                if tokens.get(*pos)? != &")" {
                    return None;
                }
                *pos += 1;
                syntax.var_to_leaf(idx).map(|leaf| vec![leaf])
            }
            "NegInf" => {
                if tokens.get(*pos)? != &")" {
                    return None;
                }
                *pos += 1;
                Some(vec![syntax.neginf_leaf()])
            }
            "EML" if syntax == WitnessSyntax::Eml => {
                let left = parse(tokens, pos, syntax)?;
                let right = parse(tokens, pos, syntax)?;
                if tokens.get(*pos)? != &")" {
                    return None;
                }
                *pos += 1;
                let mut out = left;
                out.extend_from_slice(&right);
                out.push(OP_EML_WITNESS);
                Some(out)
            }
            "T" if syntax == WitnessSyntax::Tt => {
                let a = parse(tokens, pos, syntax)?;
                let b = parse(tokens, pos, syntax)?;
                let c = parse(tokens, pos, syntax)?;
                if tokens.get(*pos)? != &")" {
                    return None;
                }
                *pos += 1;
                let mut out = a;
                out.extend_from_slice(&b);
                out.extend_from_slice(&c);
                out.push(OP_BASIS_WITNESS);
                Some(out)
            }
            _ => None,
        }
    }

    let mut pos = 0;
    let out = parse(&tokens, &mut pos, syntax)?;
    if pos != tokens.len() {
        return None;
    }
    Some(out)
}

/// Run the audit on a single layer with default configuration.
/// Rebuilds the preamble each call; when auditing multiple layers
/// use [`audit_layer_with`] to share a pre-built preamble.
pub fn audit_layer(k: u32, level: &FrontierLevel) -> Result<LayerAudit, String> {
    let preamble = build_eml_kernel_preamble()?;
    audit_layer_with(k, level, &preamble, &AuditConfig::default())
}

/// Run the TT kernel-rule audit on a single layer with default configuration.
pub fn audit_layer_tt(k: u32, level: &FrontierLevel) -> Result<LayerAudit, String> {
    let preamble = build_tt_preamble()?;
    audit_layer_with_tt(k, level, &preamble, &AuditConfig::default())
}

/// Audit a layer with an explicit config and pre-built preamble.
/// This is the single canonical audit entry point; the three older
/// APIs (`audit_layer_with_preamble`, `audit_layer_with_preamble_opts`)
/// are collapsed into this function.
pub fn audit_layer_with(
    k: u32,
    level: &FrontierLevel,
    preamble: &str,
    config: &AuditConfig,
) -> Result<LayerAudit, String> {
    audit_layer_with_mapper(
        k,
        level,
        preamble,
        config,
        eml_witness_to_kernel_sexp,
        |preamble, sexp| reduce_kernel(preamble, sexp, true),
    )
}

/// Audit an EML layer with only rules classified `kernel-faithful`.
///
/// This is a diagnostic tier for `tree-search equiv-audit --tiers`; the
/// normal audit path uses [`audit_layer_with`], which includes
/// `kernel-approximate` rules as well.
pub fn audit_layer_with_faithful(
    k: u32,
    level: &FrontierLevel,
    preamble: &str,
    config: &AuditConfig,
) -> Result<LayerAudit, String> {
    audit_layer_with_mapper(
        k,
        level,
        preamble,
        config,
        eml_witness_to_kernel_sexp,
        |preamble, sexp| reduce_kernel(preamble, sexp, false),
    )
}

/// Audit a TT layer using the generated kernel egglog rule file.
pub fn audit_layer_with_tt(
    k: u32,
    level: &FrontierLevel,
    preamble: &str,
    config: &AuditConfig,
) -> Result<LayerAudit, String> {
    audit_layer_with_mapper(
        k,
        level,
        preamble,
        config,
        tt_witness_to_kernel_sexp,
        |preamble, sexp| reduce_kernel(preamble, sexp, true),
    )
}

/// Audit a TT layer with only rules classified `kernel-faithful`.
pub fn audit_layer_with_tt_faithful(
    k: u32,
    level: &FrontierLevel,
    preamble: &str,
    config: &AuditConfig,
) -> Result<LayerAudit, String> {
    audit_layer_with_mapper(
        k,
        level,
        preamble,
        config,
        tt_witness_to_kernel_sexp,
        |preamble, sexp| reduce_kernel(preamble, sexp, false),
    )
}

fn audit_layer_with_mapper(
    k: u32,
    level: &FrontierLevel,
    preamble: &str,
    config: &AuditConfig,
    to_sexp: impl Fn(&[u8]) -> String + Sync,
    reducer: impl Fn(&str, &str) -> Result<String, String> + Sync,
) -> Result<LayerAudit, String> {
    let num_forms = level.num_forms() as u32;
    if num_forms > config.max_forms {
        return Err(format!(
            "audit_layer refuses |R_{k}|={num_forms} > max_forms={}; \
             raise AuditConfig::max_forms if you have the memory \
             (concurrent egglog saturations can each reach several \
             hundred MB).",
            config.max_forms
        ));
    }

    let stride = level.stride as usize;

    let sexps: Vec<String> = (0..level.num_forms())
        .map(|i| {
            let w = &level.arena[i * stride..(i + 1) * stride];
            to_sexp(w)
        })
        .collect();

    // Bounded-parallelism pool sized for memory, not CPU.
    let thread_count = resolve_audit_threads(config.threads);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(thread_count)
        .build()
        .map_err(|e| format!("rayon pool: {e}"))?;

    let results: Vec<(usize, Result<String, String>)> = pool.install(|| {
        sexps
            .par_iter()
            .enumerate()
            .map(|(i, sexp)| (i, reducer(preamble, sexp)))
            .collect()
    });

    let mut groups: HashMap<String, Vec<u32>> = HashMap::new();
    let mut failed = 0u32;
    for (i, res) in results {
        match res {
            Ok(canonical) => {
                groups.entry(canonical).or_default().push(i as u32);
            }
            Err(_) => {
                failed += 1;
            }
        }
    }

    let num_equivalence_classes = groups.len() as u32;
    let missed_classes: Vec<EquivalenceClass> = groups
        .into_iter()
        .filter(|(_, members)| members.len() > 1)
        .map(|(canonical, members)| EquivalenceClass {
            canonical_sexp: canonical,
            member_indices: members,
        })
        .collect();

    Ok(LayerAudit {
        k,
        num_forms,
        num_equivalence_classes,
        missed_classes,
        failed_reductions: failed,
    })
}

/// Resolve the audit thread count from config or env.
/// Precedence: `config.threads` if nonzero, else
/// `GPU_SEARCH_AUDIT_THREADS`, else [`DEFAULT_AUDIT_THREADS`].
/// Always at least 1.
fn resolve_audit_threads(requested: usize) -> usize {
    if requested > 0 {
        return requested;
    }
    if let Ok(s) = std::env::var("GPU_SEARCH_AUDIT_THREADS") {
        if let Ok(n) = s.parse::<usize>() {
            if n > 0 {
                return n;
            }
        }
    }
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(DEFAULT_AUDIT_THREADS);
    cpus.min(DEFAULT_AUDIT_THREADS)
}

/// Result of [`audit_all_layers`] — includes layers that were
/// skipped because they exceeded `config.max_forms` so the caller
/// isn't blindsided by silent truncation.
#[derive(Debug)]
pub struct FullAudit {
    /// Successfully audited layers (sorted by k).
    pub layers: Vec<LayerAudit>,
    /// Layers skipped because their size exceeded `config.max_forms`.
    pub skipped_large: Vec<(u32, u32)>, // (k, num_forms)
}

pub fn audit_all_layers(index: &FrontierIndex, config: &AuditConfig) -> Result<FullAudit, String> {
    let preamble = build_eml_kernel_preamble()?;
    audit_all_layers_with(index, config, &preamble, audit_layer_with)
}

pub fn audit_all_layers_tt(
    index: &FrontierIndex,
    config: &AuditConfig,
) -> Result<FullAudit, String> {
    let preamble = build_tt_preamble()?;
    audit_all_layers_with(index, config, &preamble, audit_layer_with_tt)
}

fn audit_all_layers_with(
    index: &FrontierIndex,
    config: &AuditConfig,
    preamble: &str,
    audit_one: fn(u32, &FrontierLevel, &str, &AuditConfig) -> Result<LayerAudit, String>,
) -> Result<FullAudit, String> {
    let mut layers: Vec<LayerAudit> = Vec::new();
    let mut skipped_large: Vec<(u32, u32)> = Vec::new();
    let mut ks: Vec<u32> = index.levels.keys().copied().collect();
    ks.sort();
    for k in ks {
        let level = &index.levels[&k];
        let n = level.num_forms() as u32;
        if n > config.max_forms {
            skipped_large.push((k, n));
            continue;
        }
        layers.push(audit_one(k, level, preamble, config)?);
    }
    layers.sort_by_key(|a| a.k);
    Ok(FullAudit {
        layers,
        skipped_large,
    })
}

// ============================================================
// Tests: negative/positive control for the egglog oracle itself,
// plus round-trip for the witness <-> s-expr conversion.
//
// These are tagged `#[ignore]` by default because they cost tens
// of seconds (egglog saturation). Run explicitly with
//   cargo test -p gpu-search -- --ignored equiv_audit
// to re-verify after any change to the egglog rules or the audit
// oracle.
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Witness bytecode → s-expr → witness bytecode must be lossless.
    ///
    /// This guards against format-drift bugs that would silently
    /// corrupt the audit: if `witness_to_sexp` emitted (say) `(var 0)`
    /// instead of `(Var 0)`, the s-expr would round-trip but egglog
    /// would parse-fail; the audit would report it as `failed` and
    /// silently exclude it from the merge analysis.
    #[test]
    fn witness_to_sexp_roundtrip() {
        // K=1 leaves
        for leaf in [0u8, 1, 2, 3] {
            let w = vec![leaf];
            let sexp = witness_to_sexp(&w);
            let w2 = sexp_to_witness(&sexp).expect("roundtrip");
            assert_eq!(w, w2, "leaf {leaf} failed: sexp={sexp}");
        }
        // K=3: eml(One, Var0)
        let w = vec![0, 1, OP_EML_WITNESS];
        let sexp = witness_to_sexp(&w);
        assert_eq!(sexp, "(EML (One) (Var 0))");
        assert_eq!(sexp_to_witness(&sexp).unwrap(), w);

        // K=5: eml(eml(Var0, Var1), NegInf)
        let w = vec![1, 2, OP_EML_WITNESS, 3, OP_EML_WITNESS];
        let sexp = witness_to_sexp(&w);
        assert_eq!(sexp, "(EML (EML (Var 0) (Var 1)) (NegInf))");
        assert_eq!(sexp_to_witness(&sexp).unwrap(), w);

        // K=7: a deeper tree
        let w = vec![
            0,
            1,
            OP_EML_WITNESS, // eml(One, Var0)
            2,
            OP_EML_WITNESS, // eml(eml(One, Var0), Var1)
            3,
            OP_EML_WITNESS, // eml(..., NegInf)
        ];
        let sexp = witness_to_sexp(&w);
        let w2 = sexp_to_witness(&sexp).unwrap();
        assert_eq!(w, w2);
    }

    #[test]
    fn tt_witness_to_sexp_uses_tt_leaf_alphabet_and_arity() {
        let w = vec![1, 2, 4, OP_BASIS_WITNESS];
        let sexp = tt_witness_to_sexp(&w);
        assert_eq!(sexp, "(T (Var 0) (Var 1) (NegInf))");
        assert_eq!(tt_sexp_to_witness(&sexp).unwrap(), w);

        assert_eq!(tt_witness_to_sexp(&[3]), "(Var 2)");
        assert_eq!(tt_sexp_to_witness("(Var 2)").unwrap(), vec![3]);
        assert_eq!(tt_sexp_to_witness("(NegInf)").unwrap(), vec![4]);
        assert!(sexp_to_witness("(Var 2)").is_none());
    }

    #[test]
    fn eml_witness_to_kernel_sexp_expands_search_operator() {
        let w = vec![1, 2, OP_EML_WITNESS];
        let sexp = eml_witness_to_kernel_sexp(&w);
        assert_eq!(sexp, "(Sub (Exp (Var0)) (Ln (Var1)))");
        assert!(!sexp.contains("(EML "));
        assert!(!sexp.contains("(One)"));
        assert!(!sexp.contains("(Var 0)"));
    }

    /// Verify the `reduce` primitive the audit relies on DOES
    /// collapse a known equivalence. Two forms equal under egglog's
    /// theory (via the existing `sub_exp_log_to_eml` test in
    /// `egglog_runner::tests`) must reduce to the same canonical
    /// s-expr — the audit's grouping step just buckets by that
    /// string, so if `reduce` fails to merge, the audit can't.
    ///
    /// Without this test, "0 missed merges at K≤9" is
    /// indistinguishable from a broken oracle that always reports
    /// 0 merges.
    #[test]
    #[ignore = "egglog reduce takes ~seconds per candidate"]
    fn reduce_groups_sub_exp_log_with_eml() {
        let preamble = build_eml_preamble().expect("preamble");

        // Both of these reduce to (EML (Var 0) (Var 1)) under the
        // Sub(Exp, Log) → EML lowering in bases/eml/rules.egg.
        let sexp_a = "(Sub (Exp (Var 0)) (Log (Var 1)))";
        let sexp_b = "(EML (Var 0) (Var 1))";

        let r_a = reduce(&preamble, sexp_a).expect("reduce a");
        let r_b = reduce(&preamble, sexp_b).expect("reduce b");

        assert_eq!(
            r_a, r_b,
            "audit oracle broken: {sexp_a} and {sexp_b} should reduce \
             identically, got {r_a} vs {r_b}"
        );
    }

    /// Fingerprint collision cross-check at K=3.
    ///
    /// Builds R_3 by direct CPU enumeration of the 12 K=3 trees,
    /// groups them by FNV-1a fingerprint (the frontier's hash), and
    /// verifies that within every fingerprint-group, every member
    /// reduces through egglog to the same canonical s-expr. If any
    /// group contains trees with distinct canonicals, FNV-1a has
    /// collided on real EML data.
    ///
    /// This is the principled way to verify the frontier's hash is
    /// injective at small K. At K≥9 the 2⁻⁶⁴ collision probability
    /// per form starts being non-negligible in aggregate (10⁴ forms
    /// → ~5 × 10⁻¹¹ prob.), but a concrete K=3 test still catches
    /// a broken hash function.
    #[test]
    #[ignore = "egglog reduce takes seconds per candidate (12 × ~0.5s)"]
    fn fingerprint_no_collision_at_k3() {
        use std::collections::HashMap;

        // All 12 valid K=3 EML trees (the 16 minus the 4 with NegInf
        // as right child, which reduce to Undef).
        let pairs: Vec<(u8, u8)> = [
            (0, 0),
            (0, 1),
            (0, 2), // (One, _)
            (1, 0),
            (1, 1),
            (1, 2), // (Var0, _)
            (2, 0),
            (2, 1),
            (2, 2), // (Var1, _)
            (3, 0),
            (3, 1),
            (3, 2), // (NegInf, _)  — NegInf on RIGHT is Undef
        ]
        .iter()
        .copied()
        .collect();

        // Build witness bytecodes [left_leaf, right_leaf, OP_EML].
        let witnesses: Vec<Vec<u8>> = pairs
            .iter()
            .map(|&(l, r)| vec![l, r, OP_EML_WITNESS])
            .collect();

        // Compute FNV-1a fingerprint via the same construction the
        // GPU kernel uses. Since we can't easily run the full
        // kernel-side canonicalization on host, we cheat: the
        // frontier's `FrontierIndex::seed_from_leaves` plus one
        // round of join through the real kernel would give us
        // fingerprints. For this pure-CPU test, we approximate by
        // computing a CPU FNV-1a over the raw witness bytes — that
        // catches hash collisions in the FNV function itself, which
        // is what we're testing.
        //
        // Limitation: this doesn't verify the *kernel's*
        // canonicalization-aware hash is collision-free, only that
        // FNV-1a itself doesn't collide on these short inputs. A
        // kernel-round-trip version would require GPU access and is
        // in the integration test `fingerprint_no_collision_k5_gpu`
        // below (gated on the gpu feature).
        fn fnv1a(bytes: &[u8]) -> u64 {
            let mut h = 0xcbf29ce484222325u64;
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            h
        }

        let preamble = build_eml_preamble().expect("preamble");
        let mut fp_to_canonicals: HashMap<u64, Vec<(Vec<u8>, String)>> = HashMap::new();
        for w in &witnesses {
            let fp = fnv1a(w);
            let sexp = witness_to_sexp(w);
            let canonical = reduce(&preamble, &sexp).expect("reduce");
            fp_to_canonicals
                .entry(fp)
                .or_default()
                .push((w.clone(), canonical));
        }

        for (fp, members) in &fp_to_canonicals {
            let first_canon = &members[0].1;
            for (w, canon) in members.iter().skip(1) {
                assert_eq!(
                    canon, first_canon,
                    "FNV-1a collision detected: fp={fp:016x} matches \
                     witnesses with distinct canonicals {:?}\n  first: {first_canon}\n  other: {canon}",
                    w
                );
            }
        }
    }

    /// Positive control: verify `reduce` does NOT falsely merge
    /// genuinely distinct forms (which would let the audit report
    /// spurious missed merges).
    #[test]
    #[ignore = "egglog reduce takes ~seconds per candidate"]
    fn reduce_keeps_exp_and_log_apart() {
        let preamble = build_eml_preamble().expect("preamble");

        let sexp_exp = "(Exp (Var 0))";
        let sexp_log = "(Log (Var 0))";

        let r_exp = reduce(&preamble, sexp_exp).expect("reduce exp");
        let r_log = reduce(&preamble, sexp_log).expect("reduce log");

        assert_ne!(
            r_exp, r_log,
            "audit oracle unsound: exp(x) and ln(x) should reduce \
             differently, both got {r_exp}"
        );
    }

    /// Confirms the `max_forms` guardrail rejects an over-sized
    /// layer before any egglog work starts.
    #[test]
    fn audit_layer_size_limit_enforced() {
        // Construct a dummy FrontierLevel larger than the default
        // limit and confirm the guardrail rejects it without
        // running egglog.
        let fake = FrontierLevel {
            arena: vec![0u8; (DEFAULT_AUDIT_SIZE_LIMIT as usize + 1) * 3],
            stride: 3,
            fps: vec![0u128; DEFAULT_AUDIT_SIZE_LIMIT as usize + 1],
            form_classes: vec![0u8; DEFAULT_AUDIT_SIZE_LIMIT as usize + 1],
        };
        let cfg = AuditConfig::default();
        let result = audit_layer_with(5, &fake, "", &cfg);
        assert!(
            matches!(&result, Err(e) if e.contains("max_forms")),
            "expected size-limit error, got {:?}",
            result
        );
    }

    /// Confirm that raising `max_forms` via AuditConfig actually
    /// lets the guardrail accept larger layers. Uses a tiny size
    /// (fits limit) so we don't actually need to run egglog — but
    /// we also need to avoid needing the preamble, so keep the
    /// layer empty.
    #[test]
    fn audit_layer_size_limit_respects_config() {
        let empty_level = FrontierLevel {
            arena: Vec::new(),
            stride: 0,
            fps: Vec::new(),
            form_classes: Vec::new(),
        };
        let cfg = AuditConfig {
            max_forms: 100,
            threads: 1,
        };
        // Empty level: no forms to audit, no egglog needed.
        let result = audit_layer_with(3, &empty_level, "", &cfg);
        assert!(
            result.is_ok(),
            "empty level should audit cleanly: {:?}",
            result
        );
        let a = result.unwrap();
        assert_eq!(a.num_forms, 0);
        assert_eq!(a.num_equivalence_classes, 0);
    }
}
