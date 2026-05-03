# Programmatic Basis Exploration Plan

Updated: 2026-05-01.

## Goal

Support hardware-informed search-basis exploration without weakening the hot
paths. A candidate basis should be declared once, then compiled ahead of time
into the same kind of lean Rust and CUDA specializations EML and TT use today.

This is not a runtime-interpreter project. Runtime dynamic basis dispatch would
fight the current performance model. The target is programmatic input to AOT
code generation.

## Scope Boundary

First support arbitrary search bases expressible over the existing canonical
kernel vocabulary:

```text
Rat, VarN, Undef, NegInf, PosInf, Exp, Ln, Recip, Add, Sub, Mul
```

Adding new canonical primitive operators is a separate project. It requires new
syntax kinds, rewrite semantics, egglog rendering, CPU DAG operations, GPU pool
interning/evaluation, and target-catalog semantics.

Search-basis arity and target-variable count are independent. TT is the current
example: the search operator is ternary, while workloads still choose their own
target-variable specializations.

## Current Duplication

The active EML/TT implementation is generated from the shared basis registry
through the CPU search, CUDA search/pilot/frontier manifests, basis-to-kernel
conversion, generated standard theory programs, supported-shape derivation,
module routing, and benchmark command surfaces.

The remaining duplication is mostly test/example naming and benchmark labels:

- tests still name EML/TT explicitly when asserting the checked-in
  registry behavior;
- `search/src/bench.rs` prints stable EML/TT kernel names for the current
  checked-in profiles;
- documentation uses EML and TT as concrete examples of the generated path.

These are not extra implementation paths for new bases. Candidate bases are
added programmatically by emitting registry source for AOT compilation.

## BasisSpec

Introduce a single Rust basis specification model. Programmatic exploration emits
Rust registry source through the same model; runtime TOML/JSON ingestion is
intentionally not part of the design.

Required fields:

```text
rust_ident
name
sexp_tag
arity
max_vars
search_kernel_target_vars
pilot_kernel_target_vars
operator
undef_propagates_left
profile_k
```

Exploration code constructs the operator as owned `OwnedBasisExpr` values (or
static `BasisExpr` values for checked-in registries). The emitted AOT registry
source uses the compact operator DSL, for example
`operator: (Sub (Exp (Arg 0)) (Ln (Arg 1)))`. The same AST renders generated
CPU DAG evaluation, CUDA `combine`, C headers/templates for the standalone
benchmark harness, and kernel-vocabulary S-expressions.

Short-circuit properties are opt-in theorems. In particular,
`undef_propagates_left` must default to false unless a generated/audited proof
or explicit checked declaration enables it.

Leaf policies are first-class at the search boundary. Leaf order is witness
encoding and must generate consistently into CPU search, GPU search, witness
rendering, and tests.

## Implementation Plan

1. **Rust `BasisSpec` + generated registry**

   Generate basis metadata, parse/name/arity/tag/template/rule-path accessors,
   and target-variable specialization lists from `BasisSpec`. Existing EML/TT
   behavior should be byte-for-byte or assertion-equivalent after generation.

2. **Generated Rust CPU evaluators**

   Emit monomorphized `DagOps` code from the operator AST. Do not introduce a
   hot-loop expression interpreter. Generated `StaticBasisOps`
   implementations replace hand-written EML/TT `Base` and `FixedSearchBase`
   application bodies.

3. **Generated CUDA search-basis headers**

   Generate the basis tag, runtime alias, arity, max vars, leaf enum/order,
   `Targets` alias, and `combine(state*, children)` from `BasisSpec`. This
   replaces hand-authored per-basis search-basis implementation headers.

4. **Generated AOT kernel manifests**

   Generate search/pilot/frontier entrypoint wrappers, kernel-name constants,
   `build.rs` kernel source lists, module routing, and bench/NCU routing from
   the basis/workload manifest. Runtime continues to load exact-arch CUBINs by
   default; PTX remains for inspection and tests.

5. **Standard syntax by variable count**

   Replace manually duplicated EML/TT syntax namespaces with a standard syntax
   family parameterized by basis tag and `NumVars`. Kind types must remain
   distinct per basis so discriminator layout and pool contracts stay separate,
   but the source should be generated or templated from one definition.

6. **Generated seeds and traits**

   Generate canonical seeds, `EXPR_*` constants, `BasisTraits<Tag>`, variable
   accessors, witness-leaf mapping, and commutative priority tables from the
   syntax/basis spec.

7. **Shared standard elementary theory**

   Replace duplicated `EmlTheory::ProgramFor` and `TtTheory::ProgramFor` rule
   lists with `StandardElementaryPrograms<TheoryTraits>`. Basis-specific theory
   files should only declare traits, domains, seeds, and optional extra rules.

8. **Derived supported shapes**

   Replace per-basis hand-maintained supported-shape registries with a
   metaprogram-derived `SupportedShapesFor<Theory>` that collects unique
   `ShapeOf_t` outputs from the theory programs. Keep an explicit escape hatch
   for genuinely unsupported shapes, guarded by static audits.

9. **Candidate-basis tooling**

   Add a workflow:

   ```text
   define basis -> generate AOT code -> build -> benchmark -> compare
   ```

   Measurements should include numeric operator instruction count/latency,
   CPU gungraun hot-path cost, GPU NCU duration/registers/local memory/occupancy,
   search success, K-minimal witnesses, and end-to-end wall time. The checked-in
   operator instruction-count artifact excludes return/padding overhead. CPU
   entries count native compiler/libm assembly; GPU entries count SASS for the
   configured `sm_*` target. PTX counts are intentionally not stored in the
   artifact because PTX is an intermediate representation, not the executed
   instruction stream. SASS histograms are generation internals, not persisted
   artifact fields. Code size and compile time are diagnostic only.

## Landing Order

1. Rust `BasisSpec` + generated registry/evaluator for EML and TT.
2. Generated CUDA search-basis headers for EML and TT.
3. Generated AOT kernel/build/module/bench manifests.
4. Standard syntax family by variable count.
5. Generated seeds and `BasisTraits`.
6. Shared standard elementary theory programs.
7. Derived supported-shape registry.
8. Candidate-basis benchmarking tooling.

Each step must preserve AOT specialization and be benchmarked against the
current EML/TT baselines before continuing.

## Implementation Status

The landing-order items are implemented for the current checked-in EML and TT
bases:

- Rust basis metadata and operator expansion are centralized in
  `expr_dag::kernel_syntax::BasisSpec`.
- CPU `Base` and `FixedSearchBase` application paths call generated
  `StaticBasisOps` implementations, so concrete generated bases do not walk
  `BasisExpr` in the hot path.
- CUDA basis-facing headers for syntax kinds, arity, expression handles,
  dispatch, seeds, domains, theory traits, compute properties, plan properties,
  audits, pool policies, backend traits, alg registries, handlers, rewrite
  logic, supported shapes, and search-basis `combine` functions are generated
  by `crates/gpu-search/build.rs`.
- AOT kernel names, target manifests, search/pilot/frontier entrypoint TUs, and
  module routing are generated from the same registry; runtime still loads
  exact-arch CUBINs.
- Search and pilot kernels are AOT-specialized by leaf policy as well as
  basis/workload/target-variable count. Minimal and FullExtendedReal launch
  separate CUBINs, so full-leaf searches do not add runtime policy dispatch to
  minimal-leaf kernels.
- EML and TT share the standard elementary `ProgramFor` rule sequences through
  `theory/common/standard_rules.cuh`.
- EML and TT share the standard compile-time audit contract through
  `theory/common/standard_audits.cuh`; per-basis audit headers are generated
  from the active registry.
- Supported-shape registries are derived from each theory's normalized
  `ProgramFor<Op>` rule actions via `rewrite::SupportedShapesFor_t`; there is
  no parallel hand-maintained EML/TT shape list.
- CUDA leaf mapping no longer hard-codes unary/binary/ternary basis cases; it
  derives leaf enum positions from `Basis::MAX_TARGET_VARS`. Tests consume
  generated kind priority/pool tables rather than mirroring discriminator
  order by hand.
- `tree-search basis` prints the active generated basis registry, and
  `tree-search basis --commands` emits the reproducible AOT build, NCU, and
  gungraun command workflow for candidate-basis benchmarking.

The deliberate boundary is still AOT specialization. New bases are generated as
Rust `basis_registry!` entries, pointed at the build with
`KERNEL_BASIS_REGISTRY_RS`, and compiled before benchmarking; runtime-loaded
TOML/JSON basis interpretation remains out of scope because it would put dynamic
dispatch into hot search paths.

Current generalization status:

- `expr-dag`'s build script emits the checked-in registry and can instead
  consume a generated Rust registry file through `KERNEL_BASIS_REGISTRY_RS`.
- `expr_dag::kernel_syntax::render_basis_registry` is the supported
  programmatic emission API for exploration code. Candidate generators construct
  `BasisSpecDraft` values with owned or static operator trees and emit the
  exact Rust source consumed by the AOT build; the declared `rust_ident` is also
  used by generated Rust/CUDA/search code so identifiers do not drift from
  display names.
- `expr-dag` now uses the same build-time registry pattern for search targets.
  The checked-in target registry can be overridden with
  `KERNEL_TARGET_REGISTRY_RS`; `render_target_registry` and
  `OwnedKernelTargetExpr` provide the programmatic emission API. CPU target
  evaluation remains monomorphized through generated static target plans, and
  CUDA target builders are still emitted at build time from the kernel target
  AST.
- `KernelBasis` is an indexed registry handle rather than a closed enum. Its
  associated constants (`KernelBasis::Eml`, `KernelBasis::Tt`, and any generated
  experiment constants) are emitted from the active registry.
- `expr_dag::StaticKernelBase<IDX, ARITY, UNDEF_LEFT>` replaces dedicated CPU
  evaluator structs. The `tree-search` build script generates `SearchBasis`
  dispatch and concrete marker aliases from the active registry.
- Frontier, witness, fingerprint, audit, Candidate-Ext, and Scheme A fp64
  frontier host APIs now have basis-generic entry points. Scheme A fp64 CUDA
  entry points are generated per active basis from the same registry metadata.
- `rewrite-tools basis-explore` is the AOT exploration harness. It constructs
  candidate bases as Rust `OwnedBasisExpr` values, emits a registry file,
  builds with an isolated `CARGO_TARGET_DIR` plus `KERNEL_BASIS_REGISTRY_RS`,
  and can run the existing `tree-search bench` NCU workflow for the generated
  search and pilot kernels.
- The harness ships cost-model-informed candidates over the current canonical
  kernel vocabulary: `exp-log-sum`, `exp-log-product`, `exp-log-ratio`,
  `pow-bridge`, `log-sum-exp`, `pow-ratio`, `expm1-log1p-sum`,
  `expm1-log1p-product`, `sinh-atanh-product`, `tanh-log1p-product`,
  `softplus-log-ratio`, and `pow-log1p-bridge`, plus the checked-in `eml` and
  `tt` baselines. `--candidate all` emits these non-control candidates into one
  generated registry and prints static CPU/GPU-cost estimates from
  `survey/cost_models.json`. `cheap-ratio`, `exp-delta`, and `log-ratio` are
  available only as explicit controls; they are not promising expressive bases
  because they lack both an exp-generator and a log-generator.
