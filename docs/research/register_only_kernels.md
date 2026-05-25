# Register-Only Kernels — Architectural Roadmap

Created: 2026-05-22.

This brief records a four-move plan to remove the per-thread local-memory
footprint that currently dominates kernel wall-clock on every NVIDIA
architecture we ship to. The motivation is platform-independent: L1TEX
scoreboard stalls on the per-thread pool / fingerprint scratch are the
top-1 stall reason on Ada (RTX 4090), Blackwell (GB10), and every chip
in between by the same mechanism. Reducing the per-thread state to
something that fits in registers eliminates the stall class entirely.

This is *not* a GB10-specific tuning effort. The architectural moves
described here help every supported GPU; the GB10 numbers happen to make
the ceiling more visible because of its 273 GB/s LPDDR5X vs the 4090's
1 TB/s GDDR6X (a ~3.7× DRAM-bandwidth deficit that the current kernels
hit on every local-memory load).

## 0. The measured starting point

Captured against `crates/gpu-search/src/...` as of 2026-05-22 on a
DGX Spark / GB10 (`sm_121a`, CUDA 13.2) with the no-lineinfo +
fatbin-compression build that landed earlier this session. Wall-clock
runs under `nixglhost --` from the `cuda` devShell.

### Per-thread state, by kernel

| Source | Structure | Size | Where it lives | Why |
|---|---|---|---|---|
| `backend/gpu/pool_machine.cuh::FlatPool` | `Node pool[128]` + flags | ~516 B | local memory | Dynamic indexing `s->pool[i]` |
| `backend/gpu/hylo.cuh::hylo_run` | `Frame conts[HYLO_STACK_SIZE=36]` | ~144 B | local memory | Dynamic `conts[sp]` push/pop |
| `kernel_pilot_fingerprint.cuh::pool_subtree_hash` | `Fp128 h[POOL_SIZE=128]` | **2 KiB** | local memory (the source comment literally says "Spills to local memory.") | Dynamic `h[n.c1()]`/`h[n.c2()]` lookups |
| `rewrite_search_kernel.cuh` locals | `leaf_types[16]`, `type_nodes[4]`, `stack[16]` | ~50 B | registers (small enough) | All static-shape |

Search per-thread total: ~710 B (all but ~50 B in local memory).
Pilot per-thread total: ~2.7 KiB (the `h[POOL_SIZE]` table is the
dominant component).

### Per-kernel NCU profile (GB10, K = 17 / K = 13 as noted)

| Kernel | Duration | IPC | WCPI | Long-Scoreboard stall | Active threads / warp | Occupancy |
|---|---|---|---|---|---|---|
| `search_kernel_eml_minimal_vars2_batched` (K=17 mul) | 217.83 ms | 2.88 | 13.63 cyc | **5.92 cyc (43 %)** | 18.19 / 32 (57 %) | 82.55 % |
| `search_kernel_eml_minimal_vars2_batched` (K=15 mul, isolation) | 15.48 ms | 2.85 | 14.19 cyc | similar | 17.10 / 32 (53 %) | 78.89 % |
| `frontier_join_kernel_eml_arity2` (K=17 mul) | 146.18 ms | 1.62 | 23.05 cyc | **16.20 cyc (70 %)** | 8.69 / 32 (27 %) | 78.19 % |
| `pilot_fingerprint_kernel_eml_minimal_vars2_batched` (K=13 mul) | 4.77 ms | 0.75 | 51.40 cyc | **38.68 cyc (75 %)** | 14.67 / 32 (46 %) | 71.79 % |

Reports archived at `/tmp/gb10_k17_mul.ncu-rep`,
`/tmp/gb10_k15_search.ncu-rep`, `/tmp/gb10_k17_frontier.ncu-rep`,
`/tmp/gb10_k13_pilot.ncu-rep`. Copy to a tracked location before
disposing the host.

### Ada Lovelace reference (from CLAUDE.md historical anchor)

`search_kernel_eml_minimal_vars2_batched` K=17 mul on RTX 4090 /
sm_89: Duration 80.20 ms, IPC 2.75, registers/thread 40, occupancy
82.06 %, L1/TEX hit rate 74 %, L2 hit rate 100 %, top stall L1TEX
scoreboard 4.9 cyc.

The Ada profile and the GB10 profile **are the same shape** — same
stall class, same occupancy, same hit rates. The 2.72× duration
ratio is the hardware-bandwidth ratio, not a regression. Every per-
thread local-memory load on GB10 takes more cycles because the
backing DRAM is slower. Eliminating the local-memory loads
eliminates the sensitivity.

### Why fingerprint-only is the right abstraction

`pool_machine.cuh::intern()` does `s->pool[i]` with runtime `i`. This
one site forces the entire `Node pool[128]` array to spill from
registers to local memory. The reason the loop is dynamic is that
the algorithm *uses pool identity as the canonical form*: two
subtrees are "structurally equal" iff `intern` returned them the
same pool index. That couples canonicalization to a dynamic
data structure.

The way out: **represent each subtree by its 128-bit fingerprint
instead of its pool index**. Equality becomes a u128 compare; rules
that match on outer-Op + child-discriminator become bit tests on a
fixed-size slot record; the pool disappears, and with it the
L1TEX scoreboard stall.

Risk: the existing pool-machine path is exact-symbolic
(`DESIGN.md` Part I — "Exact symbolic reasoning. No floating-point
arithmetic, no approximations."). Fp-equality is exact up to hash
collision, which for a 128-bit FNV-1a-dual-channel at K ≤ 21
contributes ~10⁻²² expected pairs. The `scheme_a::recheck`
infrastructure (built for the 64-bit Scheme A path and validated by
`scheme_a_set_identity_k17`) is the existing pattern for an exact
recheck on suspected collisions; if the project's exact-symbolic
charter requires it, fingerprint-only kernels can adopt the same
post-hoc verification.

---

## 1. The four moves

The moves are ordered by dependency, not by priority. **Move 1 gates
everything else** because it's where the slot AST and the rule-
reification machinery are defined; Moves 2-4 reuse that
infrastructure mechanically.

### Move 1 — Pilot fingerprint-only

**Goal.** Eliminate the `Fp128 h[POOL_SIZE]` 2 KB scratch in
`kernel_pilot_fingerprint.cuh::pool_subtree_hash`. Replace it with
an inline fingerprint accumulator that walks the bytecode, applies
canonicalization rules at the fingerprint level, and emits the
root fp without ever materializing a pool.

**Design.** A per-thread typed-fingerprint stack:

```c++
struct FpSlot {
    uint8_t  disc;            // root discriminator
    uint8_t  left_disc;       // child[0] disc (peek-1)
    uint8_t  right_disc;      // child[1] disc (peek-1), 0xff for non-binary
    int8_t   rat_value;       // for Rat slots; else don't-care
    uint64_t fp_lo, fp_hi;    // own structural fingerprint
    uint64_t left_fp_lo, left_fp_hi;    // child[0] fp (for peek-2 rewrites)
    uint64_t right_fp_lo, right_fp_hi;  // child[1] fp (for peek-2 rewrites)
};
FpSlot stack[MAX_LEAVES];  // depth ≤ 16
uint8_t sp;
```

Each `FpSlot` is 56 B; the stack is 16 × 56 = 896 B. The target is
register-resident; if NVCC won't promote the `stack[16]` array, the
fallback is manual expansion to 16 named locals `s0..s15` with a
`switch (sp)` dispatcher.

Bytecode walk replaces `Basis::combine(state*, children)`:
- **Leaf**: hash `(disc, rat_value)` into `(fp_lo, fp_hi)`; push slot
  with `left_disc = right_disc = 0xff` sentinel.
- **Combine of binary Op**: peek `stack[sp-2..sp]`; pattern-match on
  `(outer_disc, top0.disc, top1.disc, top0.left_disc, top0.right_disc,
   top1.left_disc, top1.right_disc, rat_value where relevant)`;
  emit the result slot per the canonicalization rule that matched
  (or the default "fold via FNV-1a" if no rule fires); replace
  `stack[sp-2..sp]` with the result.

**Rule-reification.** Every template in `theory/common/standard_rules.cuh`
gets a fingerprint-level twin. The reification framework:

- `rewrite::fp_action::*` AST mirrors `rewrite::action::*`. A
  `Rule<Match, Action, Tag>` becomes a `FpRule<Match, FpAction, Tag>`
  where `FpAction` operates on `FpSlot` values instead of pool indices.
- The `BasisCodegen` pipeline (`basis_codegen_plan.md` §3) is extended
  to emit a `fp_combine(FpSlot* stack, uint8_t* sp)` function per
  basis, structurally analogous to the current `combine()`.

**Audit of the existing rule set** (`standard_rules.cuh`, ~60 templates
in total):

- Most rules are peek-1 patterns: `Shape<Op, Var<i>, Exactly<Const>>`
  or `Shape<Op, Var<i>, Satisfies<j, Pred>>`. The
  `(disc, left_disc, right_disc)` triple in `FpSlot` covers these.
- A handful are peek-2 with var-binding (`SubXSubXY`, `SubSubXYSubXZ`,
  `SubSubXYX`, `MulInverseCancel`). These check that the *same*
  subtree appears in two positions; with fingerprints, `l.fp == r.fp`
  is the test. Exact-symbolic up to the 128-bit collision rate.
- `SubXSubZeroY` rewrites to a brand-new subtree containing a
  grandchild (`Sub(x, Sub(0, y)) → Add(x, y)`). The grandchild fp is
  needed; that's why `FpSlot` tracks `left_fp_*` / `right_fp_*`.
- `SubZeroSubZeroX: Sub(0, Sub(0, x)) → x` is the deepest peek; tested
  via `r.disc == Sub` + `r.left_disc == Zero` + `r.right_disc == ?`
  with the rewrite returning `r.right_*` (a slot we already track).

**Open audit**: every rule's `act::Return<act::Ref<N>>` returns one of
the operands. The returned operand's `(left_disc, right_disc)` are
*not* tracked in the current slot schema — they would be the
grandchildren of the original combine site. If any rule fires on the
*output* of a `Ref<N>`-returning rule and requires peek-1 of the
inner operand, the schema needs a third tier. **A static audit of
the rule chain compositions in `theory/common/standard_rules.cuh`
must precede Move 1 implementation.** Conjecture: no such chain
exists, because the rule set is engineered to terminate at depth ≤ 2.
If the audit confirms, the slot schema is sufficient.

**What needs building.**
- `rewrite::fp_action::*` AST adjacent to `rewrite::action::*`.
- A code generator that walks `BasisSpec`'s canonical-program AST
  and emits a `fp_combine` function per basis. Lives alongside the
  existing CUDA-search-basis header generator.
- `kernel_pilot_fingerprint.cuh::pool_subtree_hash` deleted; the
  pilot kernel reads its fingerprint directly from `stack[0].fp`.
- A new Cargo feature `pilot-fingerprint-only` that swaps in the
  new path; the original pool-based path stays compiled for A/B
  comparison until the equivalence harness is green.
- An equivalence harness: for every basis × `--leaf-policy` ×
  K-list, the fingerprint-only path must produce the *same set of
  fingerprints* as the pool-based path. The
  `scheme_a_set_identity_k17` test is the pattern to copy.

**Risks.**
- *NVCC may not register-promote `FpSlot stack[16]`* even with all
  indices statically bounded. Need PTX inspection. Fallback: manual
  expansion to `s0..s15` named locals.
- *Var-binding rules loosen exact-symbolic to fp-equality* (10⁻³⁸
  collision probability at K = 19). If the project's charter requires
  exact, layer the `scheme_a::recheck` machinery on top.
- *Multi-stage CPS plans* (`PlanSubLnLn` etc.) currently chain through
  `hylo_run`. At the fp level each stage is a straight-line `FpSlot`
  transform; the codegen must emit the flattened form. Per-plan
  engineering chore; ~5-10 plans in EML, audited by
  `plan_stack_audit.cuh`.

**Acceptance.**
- Equivalence harness passes on EML and TT at K = 3, 5, 7, 9, 11, 13.
  Fingerprint sets must be bit-identical to the pool-based path.
- NCU on pilot K = 13: per-thread local memory drops to 0; WCPI drops
  from 51.4 to ≤ 10; Long-Scoreboard stall drops from 38.7 cyc / 75 %
  to ≤ 5 cyc / ≤ 30 %.
- Wall-clock K = 13 pilot drops by some measured factor X under NCU
  with `--features pilot-fingerprint-only`.
- Feature flag retired once the harness is green for all 14 registered
  bases (`crates/dag/src/basis_registry.rs`).

### Move 2 — Search fingerprint-only

**Goal.** Apply the slot machinery from Move 1 to
`rewrite_search_kernel.cuh`. The search kernel's hit condition
`stack[0] == target_root` (pool-index equality) becomes
`stack[0].fp == target_fp` (u128 compare).

**Dependencies.** Move 1's `FpSlot`, `fp_action`, `fp_combine` codegen.
No new infrastructure.

**What changes.**
- `Basis::build_target(state*, target_id) → Expr` becomes
  `Basis::target_fp(target_id) → Fp128`, computed at codegen time
  by running the same `fp_combine` chain on the target's symbolic
  form.
- The search kernel's bytecode walk uses `fp_combine` instead of
  `combine`.
- Hit comparison: `if (stack[0].fp_lo == target_fp.lo &&
  stack[0].fp_hi == target_fp.hi)`.

**Risks.**
- *Hash collisions cause false positives.* 374 M K = 17 candidates ×
  128-bit fp = 10⁻²² expected collision pairs. Safe in practice. If
  `DESIGN.md` Part I's exact-symbolic charter requires absolute
  certainty, append a `scheme_a::recheck`-style host post-pass.
- *Target reachability.* `target_fp` is computed by running the
  fp-combine chain on the target's symbolic form. If the target
  involves an operator the basis can't produce, the canonical form
  is unreachable — same constraint as today.

**Acceptance.**
- `crates/search/tests/paper_k_minimums.rs` passes with
  `--features search-fingerprint-only`.
- NCU on search K = 17 mul / GB10: Duration drops from 217.83 ms;
  WCPI drops to ≤ 7; Long-Scoreboard stall drops to ≤ 3 cyc / ≤ 25 %.
- The 8 K = 17 mul hits enumerated in `bases/eml/reductions.csv`
  are all found; no extras.

### Move 3 — Frontier with cooperative join

**Goal.** Address frontier's 27 % active-threads-per-warp via warp-
level work distribution. Frontier's per-thread state is already
small (it reads from R_i, R_j global arrays); the dominant issue
is divergence, not local memory.

**Dependencies.** Move 1 (so the bytecode walk inside the warp is
register-only — otherwise warp-cooperative on a memory-bound
inner loop doesn't help). Move 2 is independent.

**Design.** Currently each thread handles one `(a_idx, b_idx)` pair.
Restructure as warp-per-`a_idx`:
- A warp pins to one `R_i[a_idx]` (broadcast via
  `__shfl_sync(0xFFFFFFFF, R_i[a_idx], 0)` after lane 0's load).
- 32 lanes each read a different `R_j[b_idx + t]`, t ∈ [0, 32).
- The bytecode walk runs in lockstep — the joined witness's shape
  is identical across lanes, only the right operand differs. The
  predicated-off lanes get tracked correctly in
  `Avg Not Predicated Off Threads / Warp` but the warp scheduler
  sees them as one block.
- Output writes naturally coalesce: 32 contiguous u8/u64 slots
  per warp per iteration.

**Risks.**
- *The divergence may already be compute-divergence-bound* (per-pair
  early-termination on `is_undef`) rather than load-divergence-bound.
  In that case warp-cooperative doesn't help. Needs NCU measurement
  *after* Move 1 lands to recheck the active-threads metric.
- *Pair iteration order matters for R_j locality.* If the current
  kernel already iterates row-major, the change is neutral. If it's
  column-major or random-order, this is a free locality win.

**Acceptance.**
- Set-identity at K = 11, 13, 15, 17: frontier output (the |R_k|
  series 4 / 12 / 80 / 671 / 6464 / 66560 / 717650 / 7997537 /
  91390504) is unchanged. Existing `frontier_filter_invariance`
  test guards.
- NCU on frontier K = 17 mul: Active-threads / warp improves from
  8.69 to ≥ 14; WCPI drops from 23.05 to ≤ 12.
- Wall-clock K ≤ 17 mul frontier on GB10: drops from current
  7.2-8.1 s baseline (measure, don't predict).

### Move 4 — Persistent kernel + work-stealing queue

**Goal.** Replace the per-K-launch model (9 launches for K = 1, 3,
5, …, 17) with a single persistent kernel that pulls work units
from a global atomic counter. Amortizes launch overhead and
preserves L2 warmth across K boundaries.

**Why this matters only after Moves 1-3.** Today, K = 17 launch
dominates wall-clock (~200 ms kernel + host enum); launch
overhead (~5-10 µs × 9 launches = ~50-100 µs) is rounding error.
After Moves 1-3 cut individual K launches by ~5-10×, launch
overhead becomes a noticeable percentage.

**Design.**
```cuda
__device__ uint64_t global_work_counter = 0;

__global__ void persistent_search_kernel(/* flat work descriptor */) {
    while (true) {
        // Per-warp atomicAdd via lane 0 + __shfl_sync broadcast:
        uint64_t my_work;
        if (threadIdx.x % 32 == 0) {
            my_work = atomicAdd(&global_work_counter, 32);
        }
        my_work = __shfl_sync(0xFFFFFFFF, my_work, 0) + (threadIdx.x % 32);
        if (my_work >= TOTAL_WORK) break;

        // Decode my_work → (K, shape_idx, assign_id) via prefix-sum table
        // Dispatch to Move-1-style fp-combine body
        // Write hit on match
    }
}
```

**What needs building.**
- A flat work descriptor: one descriptor per (K, shape_idx, assign_id)
  triple, or a prefix-sum table indexed by K (9 entries).
- Lane-0-atomicAdd + warp-shuffle broadcast for low-contention work
  pulling.
- Per-K bodies kept as `__device__` functions; one switch on K per
  work unit (negligible cost).
- A `persistent: bool` parameter on `tree-search bench` and the
  launch path.

**Risks.**
- *Atomic contention* at high SM count. Mitigation: per-warp
  atomicAdd (above), keeping contenders to 1 per warp × ~384 warps
  resident = 384 atomics in flight. Well within hardware throughput.
- *Per-thread register pressure* if all 9 K-bodies are unrolled. With
  Move 1's register-only state the per-body cost is small; the
  switch-on-K path adds a few instructions per unit, acceptable.
- *L2 reuse benefit is speculative.* The bytecode tables are tiny
  and likely L1-resident after first access; the L2 win may be in
  the noise. Worth measuring before claiming it.

**Acceptance.**
- End-to-end wall-clock for K ≤ 17 mul search drops by the launch-
  overhead fraction (target ~5-10 % after Moves 1-2).
- Hit counts identical to non-persistent path on all
  `paper_k_minimums.rs` targets.
- NCU shows fewer kernel-launch events; SM occupancy stays ≥ 80 %.

---

## 2. Dependency graph

```
                    ┌──────── Move 2: search fp-only ────────┐
                    │                                        │
                    │                                        ▼
   Move 1: pilot fp-only ──┐                            ┌── Move 4: persistent
   (slot AST + rule        │                            │
    reification + codegen) │                            │
                           └── Move 3: frontier cooperative ──┘
```

Move 1 is the gating piece. Moves 2 and 3 are independent of each
other; either can ship after Move 1 without the other. Move 4 lands
last because its benefit is only visible after Moves 1-2 have made
individual kernels fast enough that launch overhead matters.

## 3. Cross-architectural relevance

The per-thread local-memory footprint is the chosen design's main
contact point with each GPU's memory subsystem:

| Architecture | L1 hit latency | L2 hit latency | DRAM latency |
|---|---|---|---|
| Ampere (sm_8x) | ~28 cyc | ~190 cyc | ~470 cyc |
| Ada Lovelace (sm_89) | ~30 cyc | ~200 cyc | ~470 cyc |
| Hopper (sm_90) | ~32 cyc | ~210 cyc | ~480 cyc |
| Blackwell GB202/GB10 (sm_120/121) | ~32 cyc | ~220 cyc | ~700-900 cyc (LPDDR5X) |

Numbers from NVIDIA whitepapers and ad-hoc microbenchmarks; not
authoritative across all SKUs but representative. The L1 hit cost
is ~30 cycles across all consumer/datacenter NVIDIA chips of the
last three generations. **A kernel that hits L1 on every intern is
paying 30-cycle stalls per pool access regardless of which chip
you run on.** Register access is 1 cycle on all of them.

Eliminating the L1 path raises the floor on every architecture in
the lineup. The improvement is largest on chips with the worst
DRAM (GB10) but is real on all of them.

## 4. K-scaling — the moves must hold at K ≥ 19

The streaming/storage briefs already document the K-scaling envelope for
the inter-layer registry (`streaming_frontier.md §0` —
|R_19| = 1.07×10⁹ measured on the 94 GB host; K = 21 hardware-blocked).
This section documents how each Move in this brief behaves under the
same K ladder, so we don't re-discover scaling cliffs after the moves
land.

### 4.1 Slot-stack depth scales with leaf count, not K

For arity-`a` Catalan trees, leaves and internal nodes obey
`leaves = (K + a - 1) / a` for `K ≡ 1 (mod a)`. The `FpSlot stack` only
needs to hold one slot per leaf simultaneously (post-order traversal
pops `a-1` slots per combine), so stack depth = leaves at max.

| K | EML arity-2 leaves | TT arity-3 leaves | Slot stack depth |
|---|---|---|---|
| 11 | 6 | 4 | 6 |
| 13 | 7 | 5 | 7 |
| 15 | 8 | — | 8 |
| 17 | 9 | 6 | 9 |
| 19 | 10 | — | 10 |
| 21 | 11 | 8 | 11 |
| 23 | 12 | — | 12 |
| 25 | 13 | 9 | 13 |
| 27 | 14 | — | 14 |
| 29 | 15 | 10 | 15 |
| 31 | 16 | — | **16 (current MAX_LEAVES)** |
| 33 | 17 | — | EXCEEDS — bump MAX_LEAVES |

Current `MAX_LEAVES = 16` (in `rewrite_kernel_config.cuh`) covers all
K ≤ 31 for EML and all K ≤ 47 for TT. If we plan to push past K = 31
on arity-2 bases, `MAX_LEAVES` becomes a tuning knob — each +1 adds
~56 B per thread (one `FpSlot`). At MAX_LEAVES = 32 the per-thread
stack is 1792 B, well over the register-only target. The honest answer
at K = 33+ is to revisit the stack representation entirely; the slot-
based design is K ≤ 31 by construction.

**Acceptance gate**: don't accept Move 1 if it can't run at K = 21 EML
(stack depth 11, within `MAX_LEAVES = 16`). The §5 audits and slot
schema do not change at K = 19/21; only the wall-clock numbers do.

### 4.2 Host-side dedup is the K = 21 bottleneck, not the kernel

The 11.7-min pilot K = 17 run on GB10 was dominated by *host-side
fingerprint dedup* (FxHashMap of 91M unique `Fp128` entries, ~7.8 GB
resident). Move 1 cuts the *kernel* time by ~10×; it does **nothing**
for host dedup. At K = 21 with |R_21| ~10¹⁰, the host dedup would
materialize ~160 GB of fingerprints — more than the 94 GB envelope.

This is the same problem `smaller_fingerprints.md §2A` already solved
for the *frontier* kernel (64-bit fp + recheck cuts memory in half +
sorts faster than HashMap inserts). Pilot is currently using a
HashMap, not a sorted-Vec + recheck. **Move 1 needs to ship the
Scheme A treatment for pilot as well**, otherwise the GPU-side win
is invisible past K = 17.

Specifically: pilot's host wrapper (`launch_pilot.rs`) should adopt
the same `par_sort + unique-after-recheck` pattern that
`launch_frontier::scheme_a_impl` uses. The recheck infrastructure
already exists (`scheme_a::recheck::CanonPool`); it just needs to
be invokable from the pilot path.

**Acceptance gate addendum to Move 1**: pilot K = 19 must produce
|R_19| within available host memory using the sorted-Vec + recheck
pattern. If it OOMs at K = 19 we haven't actually unblocked anything.

### 4.3 Output-buffer sizing

Pilot output today: `fingerprints_lo_out`, `fingerprints_hi_out`,
`valid_out` — one entry per *thread* (= one entry per *candidate
tree*). At K = 21 EML, candidate-tree count is `1430 × 4^11 = ~6 × 10⁹`
for `target_vars = 2` (Catalan × leaf assignments). 25 GB just for
the fingerprint output.

Move 1 doesn't change this — it changes how each fingerprint is
*computed*, not how they're *emitted*. The kernel still needs to
write one slot per thread, and the host still has to consume them.

If we want pilot K = 21 to run on the 94 GB host:
- **Stream output**: cap per-launch output at, say, 256 M slots = 6 GB.
  Loop the kernel across chunks of the (shape × assignment) grid.
  Host dedups each chunk into a running registry.
- **Filter at kernel boundary**: emit only the `(fp_lo, fp_hi, valid)`
  triples that pass an in-kernel cheap pre-filter — e.g., drop slots
  marked Undef without writing. Reduces output volume by ~30-40 %
  for typical K = 17 mul (where ~half the trees produce Undef).

Both are independent of the slot-schema work and can land as a
follow-on to Move 1.

### 4.4 Search at K ≥ 19 is bottlenecked elsewhere

Search emits hits only on match (8 hits out of 374M K = 17 mul
candidates → 0.000002 % output rate). Output volume is negligible at
any K. The K-scaling cost is on the kernel side: 374 M candidates
at K = 17 → ~5 × 10⁹ at K = 19 → ~6 × 10¹⁰ at K = 21. The kernel
time scales linearly with candidates.

Move 2's win compounds at high K because each candidate is cheaper.
At K = 21 with Move 2: ~6 × 10¹⁰ candidates × ~50 ns/candidate
(post-Move-1+2 estimate) = ~50 minutes wall-clock on GB10. Not
trivial, but tractable.

**No new acceptance gate** — Move 2's existing `paper_k_minimums.rs`
gate covers K ≤ 17. Add a K = 19 row to the test once K = 19 EML
search has a known hit set (none exists today; the test file's
expectations stop at K = 17). This is a follow-on item, not a Move
2 blocker.

### 4.5 Frontier K = 21 — Move 3 is necessary, not optional

Frontier work at K = 21 = pairs = |R_19| × |R_2| + |R_17| × |R_4| +
… ≈ 10¹¹ ordered pairs across the partition. Each pair runs the
bytecode walk. At GB10's current 146 ms / K = 17 frontier kernel,
naive scaling predicts ~16 hours for K = 21 — and that's before
the divergence problem makes it worse.

Move 3's warp-cooperative redesign:
- Reduces per-pair time by the divergence factor (1/0.27 → 1/0.50,
  roughly 1.8× per pair).
- Doesn't directly change pair count, but the coalesced output
  writes also halve the global-memory traffic from kernel output.

Move 3 is the difference between "K = 21 frontier is feasible on
GB10" and "K = 21 frontier requires a 4090-class chip." Take this
seriously: the slot schema audit and codegen work in Move 1 don't
matter at K = 21 if the frontier kernel can't keep up. Move 3
ships *with* Move 1, not after a long delay.

### 4.6 Fingerprint collision rate at high K

For the 128-bit dual-channel FNV-1a:

| K | |R_K| | Expected fp collision pairs (128-bit) | Recheck calls (if all-pairs) |
|---|------|----------------------------------------|------------------------------|
| 17 | 9.14×10⁷ | ~2.5 × 10⁻²² | ~0 |
| 19 | 1.07×10⁹ | ~3.4 × 10⁻²⁰ | ~0 |
| 21 | ~10¹⁰ (UNMEASURED) | ~3 × 10⁻¹⁸ | ~0 |
| 23 | ~10¹¹ (UNMEASURED) | ~3 × 10⁻¹⁶ | ~0 |
| 25 | ~10¹² | ~3 × 10⁻¹⁴ | ~0 |
| 30 | ~10¹⁴ | ~3 × 10⁻¹⁰ | ~0 |

At every K we plan to reach, the 128-bit fp's collision rate is
sub-femto. The fingerprint-only approach in Moves 1-2 stays
exact-symbolic up to a probability that's below cosmic-ray bit-flip
rates for any reasonable run length.

If the project ever moves to Scheme A's single 64-bit fp (per
`smaller_fingerprints.md`), the collision rate jumps and the recheck
infrastructure becomes load-bearing. The slot schema is fp-width-
agnostic: the same `FpSlot` design works at 64-bit by zeroing out
`fp_hi`/`left_fp_hi`/`right_fp_hi` and shipping the same recheck
path that already exists.

### 4.7 Witness reconstruction for hit reporting

When `tree_fp == target_fp` in the search kernel, the host needs to
report the *canonical S-expression* of the matched tree (this is
what `reductions.csv` stores, what `tree-search reduce` displays,
what audits compare against).

With Move 2 the kernel emits only `(global_id)` per hit — the
bytecode is recoverable from `global_id` and the shape table, but
the *canonical form* is not (the kernel no longer materializes the
pool). Reconstruction options:

1. **Host re-canonicalize**: run the existing pool-based combine
   on the host (CPU) for each hit. Hit count is tiny (8 at K = 17,
   small at K ≥ 19), so host work is negligible.
2. **Optional pool fallback**: a `tree-search bench mul --max-k 17
   --verify-hits` flag that re-runs hits through the pool-based
   kernel for verification. Useful for regression testing during
   Move 2's rollout.

Option 1 is the obvious default. Add `tree_search::kernel_rules`
reuse — that module already canonicalizes via the CPU egglog
runner.

### 4.8 Persistent kernel (Move 4) scales with K

At K = 19 a single search invocation has 5 × 10⁹ candidate trees.
Per-launch work at K = 19 is ~100× K = 17 work, so launch overhead
goes from "few percent of K = 17 wall-clock" to "fraction of a
percent of K = 19 wall-clock" — Move 4's relative win shrinks at
higher K. **Move 4's priority drops as we scale K upward**; it's
most valuable when individual K launches are sub-millisecond, which
only happens at K ≤ 9.

Conversely, if we want low-K iterative work (e.g., a tight loop
over many small targets at K ≤ 9 for an `equiv-audit`-style
workload), Move 4 becomes more valuable. The two regimes are
orthogonal; Move 4 stays in the roadmap but its acceptance gate
should be flexible — "either ≥ 5 % wall-clock win at small K, or
no measurable regression at K ≥ 19."

## 4.9 K → 100 changes the question

The K-scaling analysis above (§4.1-4.8) treats K = 19, 21, 23 as the
near-term ceiling. **The project's actual ambition is K ~ 100** (the
paper's compiler reaches K = 41 for `mul`, K = 83 for `sub`, K = 105
for `div`). At that scale the enumeration strategy itself collapses,
not just the storage.

### Why enumeration breaks at K ≥ ~25

For arity-2 trees, candidate count = `Catalan(n) × |leaves|^(n+1)`
where `n = (K-1) / 2`. Even ignoring leaf assignments:

| K | Catalan shapes | Approx |
|---|---|---|
| 17 | C_8 = 1,430 | ~10³ |
| 21 | C_10 = 16,796 | ~10⁴ |
| 25 | C_12 = 208,012 | ~10⁵ |
| 31 | C_15 = 9,694,845 | ~10⁷ |
| 41 | C_20 ≈ 6.6 × 10⁹ | ~10¹⁰ |
| 51 | C_25 ≈ 4.9 × 10¹² | ~10¹³ |
| 75 | C_37 ≈ 5.7 × 10¹⁹ | ~10²⁰ |
| 99 | C_49 ≈ 7.4 × 10²⁶ | ~10²⁷ |

Multiply by `|leaves|^(n+1)` (which is `4^(n+1)` for the minimal
alphabet) and the K = 99 candidate count is ~10⁵⁷. At any GPU
throughput we can imagine, brute enumeration is unbounded —
**this is a combinatorial wall, not a hardware wall, and no
amount of kernel-level optimization moves it.**

`|R_K|` (the distinct canonical-form cardinality) grows much slower
than the raw candidate count, but still empirically ~10× per 2 K
levels. Extrapolating from `|R_19| = 1.07 × 10⁹` at the same growth
rate: `|R_99| ≳ 10⁴⁹`. We will never enumerate every canonical
form at K = 99 either.

### What the moves in §1 still buy at high K

- **Move 1 (pilot fp-only)**: pilot's reason for existence is to
  count `|R_K|`. At K ≥ 25 we can't count it; we must *estimate*
  it. Move 1's register-only fingerprint accumulator is still the
  right primitive — but we'd run it on a *sample* of the candidate
  population, not the full set, and produce a statistical estimate
  rather than an exact count. The fp-slot pipeline is sample-rate
  agnostic.
- **Move 2 (search fp-only)**: still the per-candidate engine.
  We just need many fewer candidates evaluated.
- **Move 3 (frontier cooperative)**: frontier is the layered DP
  that builds `R_K` from `R_<K`. At K ≥ 25 we can't materialize
  R_K at all, so the frontier kernel's current shape doesn't apply.
  The cooperative-join machinery is reusable for *bidirectional*
  search (below).
- **Move 4 (persistent kernel)**: as before, more valuable when
  individual launches are small. For a guided search where each
  iteration evaluates a small batch of candidates, persistent
  execution is the natural launch model.

### What's needed beyond the slot-based moves to reach K ~ 100

This brief commits to Moves 1-4 because they are *prerequisites* —
necessary but not sufficient. A separate research workstream
(`k_minimal_synthesis_strategies.md`) carries the design of what
*does* break the enumeration wall. After five rounds of literature
investigation and verification, the candidate strategies are
(round-5 order, 2026-05-22):

1. **SAT-based exact synthesis for K ≤ ~25** using `rustsat-cadical`.
   The Soeken/Haaswijk/De Micheli encoding for AIG/MIG exact
   synthesis transfers directly to EML by replacing the truth-
   table-row constraint with a numerical-evaluation constraint over
   a discretized test grid. Promoted to #1 in round 5 because:
   (a) round-5 §5.3 falsified the bounded-branching case for pure
   MITM-by-narrowing, (b) Rust SAT tooling is concrete and ready,
   (c) K ≤ 25 is genuinely tractable per the exact-Boolean-
   synthesis literature.
2. **MITM with a corrected backward operator.** Demoted from #1
   pending re-formulation. Pure narrowing on the kernel-faithful
   rules has unbounded branching on canonical forms whose outer
   Sub collapsed (rules like `SubXZero`, `SubLnLn`, `LnExp` fire
   frequently). Salvage paths: bounded local rewrites
   (sacrifice completeness), or learned predecessor operator.
3. **Neural-guided e-graph extraction** (SmoothE ASPLOS 2025,
   MCTS-GEB PACT 2024, LGuess EGRAPHS 2025). Directly maps onto
   the existing egglog audit oracle.
4. **Searchformer-style search-trace distillation** (Lehnert et al.,
   arXiv:2402.14083). Train transformer on GPU-pipeline-emitted
   K≤17 enumeration traces.
5. **Distributed MITM meeting-set storage** for K = 50-70.
   Engineering work, depends on slot #2.
6. **AlphaEvolve as meta-search over basis candidates.** Useful
   only at the `rewrite-tools basis-explore` axis, not over
   expression trees themselves.
7. **AlphaTensor-style RL with exact-match rewards.** Long-horizon
   hedge.

~~**Tower-depth lower bounds.**~~ REFUTED 2026-05-22 and extended
in round 5 to ALL ten surveyed lower-bound directions — Boolean/AC
circuit complexity, Kolmogorov, DAG size, Sheffer-NAND, Strassen,
Khovanskii, Cayley-geodesic, communication complexity, monomial-
cone, and approximation-theory exact bounds all give vacuous bounds
for the EML basis because they assume the gate set matches the
target's native structure, and EML's transcendental basis is
adversarially mis-aligned with the (mostly algebraic) targets.

The full reasoning, primary-source citations, and round-by-round
corrections are in `k_minimal_synthesis_strategies.md`.

The present brief gates the K → 100 workstream on Moves 1-4
landing first, because the per-candidate cost has to be in the
register-only regime before any of (1)-(5) above is tractable. Both
MITM (which evaluates many candidates at the meeting point) and
SAT (which calls the symbolic verifier on each candidate solution)
amortize per-candidate cost — savings compound across rounds.

### Per-Move adjustments for K → 100

| Move | K ≤ 21 regime | K ~ 50 regime | K ~ 100 regime |
|---|---|---|---|
| Move 1 | Exact `|R_K|` count | Statistical estimate from sampling | Sampling + learned-heuristic prior |
| Move 2 | Exhaustive enumeration | Heuristic-pruned enumeration | Bidirectional meet-in-the-middle |
| Move 3 | Layered frontier DP | Partial frontier with bounded retention | Frontier becomes a backward-pre-image generator |
| Move 4 | Launch-overhead amortization | Persistent execution per search request | Long-running persistent worker pool |
| Slot schema | `MAX_LEAVES = 16` (K ≤ 31) | `MAX_LEAVES = 32` (K ≤ 63), schema unchanged | `MAX_LEAVES = 64` (K ≤ 127), or revisit |

The slot schema and rule-reification machinery from Move 1 are
**stable across all three regimes**. The enumeration strategy is
what changes. This is the architectural payoff for getting Move 1
right: the per-candidate kernel work becomes a primitive that
arbitrary upper-layer search strategies consume.

### Acceptance gate amendment

Don't accept Moves 1-4 if they break the *primitive* the high-K
strategies will need. Specifically:

- **The fp-slot accumulator must be amortizable per work unit, not
  per shape × assignment.** Move 1's current sketch instantiates a
  bytecode-walking kernel per K; a high-K guided search will run
  many small bytecode walks with different bytecodes. The per-walk
  setup cost (loading `leaf_types`, broadcasting target_fp, etc.)
  must be amortizable across batches of walks within one launch.
  This is what Move 4 enables.
- **`fp_combine` must be invocable as a standalone function**, not
  only inline in the search kernel. The backward-search and
  bidirectional-search strategies invoke it on arbitrary subtree
  pairs computed at runtime. Designing `fp_combine` as a free
  function from the outset (rather than inlining it into the search
  kernel) preserves this option. Move 1's codegen specification
  already does this.

## 4.10 Cross-cutting K-scaling concerns owned by other briefs

For completeness, the K-scaling concerns owned by *other* briefs
(not this one):

- **K = 21 |R_k| materialization** — `streaming_frontier.md` /
  `radix_partitioning.md`. Required for any K = 21 work; the moves
  here are blocked on this only insofar as they need K = 21 input
  to validate against, which they can derive from K = 19 + one
  frontier layer.
- **K ≥ 21 host registry storage** — `smaller_fingerprints.md`
  (Scheme A) is the path. Independent of the kernel-side work
  here.
- **Witness arena scaling at K = 23+** — `witness_arena_streaming.md`.
  Affects host memory for the registry, not the kernel.

The moves here address *per-tree kernel time*. The interaction with
the other briefs is at the host boundary (kernel emits fp; host
ingests fp into the chosen registry representation). Cleanly
separable.

## 5. What this brief does NOT commit to

- *Per-kernel time estimates.* Removed by design. We've been wrong
  too many times about how much NVCC will inline; the only honest
  numbers are measured ones.
- *Engineering effort estimates.* Each move's `What needs building`
  section enumerates concrete deliverables; size is what it is.
- *Performance projections at K ≥ 19.* The K = 19 bounded-retention
  run on the 94 GB host succeeded
  (`streaming_frontier.md §0`, |R_19| = 1.07×10⁹); the present
  brief addresses the per-thread architecture, not the K-scaling
  story which is `streaming_frontier.md`'s domain.
- *Replacement of the existing pool-machine path.* Each Move ships
  behind a feature flag (`pilot-fingerprint-only`,
  `search-fingerprint-only`, `frontier-cooperative`, `persistent-kernel`).
  The pool-based path stays compiled for regression and A/B
  comparison until each feature's equivalence harness is green.

## 5. Open audits required before implementation

These are the conjectures that need to be confirmed against the
actual rule set before locking the slot schema:

1. **No rule chain in `theory/common/standard_rules.cuh` requires
   peek-3.** If any composition of two rules requires the slot
   schema to track grandchild-of-grandchild, the `FpSlot` design
   needs a third tier. Audit by manual review of every
   `act::Return<act::Ref<N>>` and `act::Normalize<exp::Build<...>>`
   in the rule set.
2. **Multi-stage CPS plans** (`PlanSubLnLn`, etc.) can be flattened
   into straight-line `FpSlot` transforms. Verify by enumerating
   every plan in `theory::eml::EmlTheory::ProgramFor<Op>` and
   confirming no plan branches on runtime state outside its
   `Decision::CALL` chain. Audited by review of
   `plan_stack_audit.cuh`'s coverage.
3. **The 14 exploratory bases in `dag/src/basis_registry.rs`** all
   use only operators from the canonical kernel vocabulary
   (`Rat, VarN, Undef, NegInf, PosInf, Exp, Ln, Recip, Add, Sub, Mul`)
   per `basis_codegen_plan.md`. If any base introduces a primitive
   not covered by the standard rule reifications, the codegen has
   a gap. Audit by grepping for `BasisExpr::*` constructors used
   across `crates/tools/src/basis_explore.rs`.

#### MEASURED — 2026-05-24, static audits against checked-in sources

All three §5 audits were performed by manual classification of every rule
template in `crates/gpu-search/src/theory/common/standard_rules.cuh` plus
inspection of `crates/gpu-search/src/rewrite/plan_derive.cuh` and the basis
registry.

**Audit 1 — peek-3 chains.** PASS. Every rule in `standard_rules.cuh` is
either peek-1 (the LHS matches `Shape<Op, child0, child1>` where each child
is a `Var`, `Exactly<seed>`, `RatLit`, or `Satisfies<_, Pred>`) or peek-2
(the LHS matches `Shape<Op, X, Shape<Op2, ...>>` where the inner shape's
children are flat). Concretely:

- *peek-1 rules*: all Rat-arith folds (`MulRatRat`, `SubRatRat`, `AddRatRat`),
  every `*UndefPropagation`, every `Mul{NegInf,PosInf}{NegInf,PosInf,Zero,X}`,
  every `Ln*`/`Exp*`/`Recip*` singleton rule, `MulIdentity`, `MulAbsorber`,
  `AddIdentity`, `AddNegInfPosInf`, `SubSelf`, `SubXZero`, `SubXNegInf`,
  `SubXPosInf`, `SubPosInfX`, `SubNegInfX`, `MulNegInfRat*`,
  `MulPosInfRat*`, `LnRatNegative`, `RecipNegOne`. All covered by
  `(disc, left_disc, right_disc, rat_value)`.
- *peek-2 rules*: `MulInverseCancel`, `SubZeroSubZeroX`, `SubZeroLn`,
  `SubXSubZeroY`, `SubXSubXY`, `SubSubXYSubXZ`, `SubSubXYX`,
  `SubSubZeroYC`, `SubLnLn`, `MulNegOneBridge`, `AddInverse`,
  `AddNegLeft`, `AddNegRight`, `AddLnLn`, `LnExp`, `ExpLn`, `RecipRecip`,
  `RecipMul`. Each requires only `(this.disc, this.left_disc,
  this.right_disc, this.{left,right}.{left_disc, right_disc},
  rat_value)` plus the child fingerprints — exactly what the current
  `FpSlot` schema records, because each slot's own `left_disc` /
  `right_disc` are filled at construction time and carry over when the
  slot becomes a child of a later combine.
- No rule reads a grandchild's `left_disc` or `right_disc` (peek-3).
  The deepest nested LHS in the corpus is two `Shape` levels.
- Var-binding rules with `SameId<_, _>` (`SubXSubXY`, `SubSubXYSubXZ`,
  `SubSubXYX`, `MulInverseCancel`, `AddInverse`) demand only `fp` equality
  of two captured slots — covered by the existing `left_fp_*`/`right_fp_*`
  fields.

The `act::Normalize<exp::Build<Op, ...>>` re-entry case was checked
separately: every RHS `Build` builds a new outer Op whose own match
program subsequently runs over the freshly synthesized slot, but only
the new slot's `(disc, left_disc, right_disc, rat_value)` plus child fps
are needed — the grandchild discs come from the captured operand
slots' own peek-1 layer. The "third tier" the brief flagged is provided
by *carrying the captured operand slots forward* into the synthesized
slot's `left_*` / `right_*` fields, not by extending the slot schema.

**Audit 2 — plan flattening.** PASS. Every per-basis plan is derived
mechanically by `rewrite::plan::derive::build_to_plan<>` in
`crates/gpu-search/src/rewrite/plan_derive.cuh` from the `Build` AST in
`Normalize<Build<Op, ...>>` actions. The derivation is structural
recursion over `Build` nodes substituting `Slot`/`SavedRef`/`Result`
placeholders; there is no conditional or runtime branch inside a plan
stage's continuation. The "two-non-flat" sub-dispatch (`build_to_plan`
case where both Build args are non-flat) terminates at depth ≤ 2 by
construction — any deeper nesting maps to `UnsupportedPlanShape<Build>`
at compile time. Plans therefore flatten to straight-line FpSlot
transforms: each stage maps to one combine-of-built-slots.

`PlanSubLnLn`, `PlanRecipMul`, and every other plan currently in
`SupportedShapes` is a finite linear sequence of intern operations
without runtime branching.

**Audit 3 — basis vocabulary.** PASS. `crates/dag/src/basis_registry.rs`
plus `crates/tools/src/basis_explore.rs` together register exactly the
generated set: eml, tt, exp_log_sum, exp_log_product, exp_log_ratio,
pow_bridge, log_sum_exp, pow_ratio, expm1_log1p_sum,
expm1_log1p_product, sinh_atanh_product, tanh_log1p_product,
softplus_log_ratio, pow_log1p_bridge. Every operator AST uses only
`Arg/Rat/NegInf/PosInf/Undef/Exp/Ln/Recip/Add/Sub/Mul` (the canonical
kernel vocabulary). The `cheap-ratio`/`exp-delta`/`log-ratio`
candidates noted in CLAUDE.md as benchmark-only also use the same
vocabulary. No basis introduces a primitive that the standard rule
set does not cover.

**Verdict.** The slot schema in `crates/gpu-search/src/rewrite/fp_action.cuh`
is sufficient for the current rule set on every registered basis. The
schema as defined (16 × 56 B = 896 B per thread, post-order pop pattern)
covers all 60+ rules without a third tier.

Implications for upstream sections:

- §1 Move 1 *Open audit* paragraph is now closed. The "third tier"
  worry was a misreading — peek-2 of a peek-1 slot is already peek-2
  total (since the captured-operand slot carries forward the
  grandchild-disc bits in its own `left_disc`/`right_disc`).
- §4.1 acceptance gate (Move 1 at K=21 within `MAX_LEAVES = 16`) is
  unaffected.

## 6. Status

| Move | Status | Blocking on |
|---|---|---|
| Move 1: pilot fp-only | SCAFFOLD + AUDITS DONE; implementation pending | FpRule reification + codegen + new kernel + equivalence harness (multi-week) |
| Move 2: search fp-only | NOT STARTED | Move 1 |
| Move 3: frontier cooperative | NOT STARTED | Move 1 |
| Move 4: persistent kernel | NOT STARTED | Move 1, Move 2 |

Next concrete deliverable: the §5 audits are now closed (2026-05-24).
The remaining Move 1 work decomposes into a 3-phase plan; each phase
is its own commit-sized landing:

**Phase A — FpRule reification (~1 week, pure C++ template work,
no codegen yet).** Build `theory/common/standard_fp_rules.cuh` as a
type-by-type twin of `standard_rules.cuh`. Each
`Mul{Undef,NegInf...}` template gains an `FpMul{Undef,NegInf...}`
template producing an `FpRule<Match, FpAction, Meta>`. Match types
stay identical (the `Shape`/`Exactly`/`Var`/`Satisfies` AST is
fingerprint-agnostic); only the action interpreter changes.
Add `fp_interpret_runtime.cuh` mirroring `interpret_runtime.cuh`
but operating on `FpSlot` (read `disc`/`left_disc`/`right_disc`/
`rat_value`/`left_fp_*`/`right_fp_*` from the captured slots,
emit a new `FpSlot` from the action). Compile-only — no kernel
includes the new headers yet.

**Phase B — `fp_combine` codegen + fp-only pilot kernel (~1 week).**
Extend `build.rs` to emit `generated_search_basis_<basis>_fp.cuh`
containing `fp_combine(FpSlot* stack, uint8_t* sp, const FpSlot*
children)` for each basis. The codegen pattern mirrors the
existing `combine()`: render the basis's operator AST through
the FpAction interpreter instead of the pool interpreter. Add
`kernel_pilot_fingerprint_fp_only.cuh` with a new
`pilot_fingerprint_kernel_fp_only_impl<Basis, TargetVars, Policy>`
that:
- Allocates only `FpSlot stack[MAX_LEAVES]` (no `State`, no
  `pool[POOL_SIZE]`).
- Walks bytecode like the existing pilot, but for each combine
  instruction calls `Basis::fp_combine(stack, &sp, children)`
  instead of `Basis::combine(state, children)`.
- Emits `stack[0].fp_lo` / `stack[0].fp_hi` directly.
Behind a new `pilot-fingerprint-only` Cargo feature in
`crates/gpu-search/Cargo.toml`. Existing pool path stays the default.

**Phase C — equivalence harness + ncu measurement (~3 days).** New
integration test `tests/pilot_fp_only_equivalence.rs` that runs both
paths on EML+TT at K=3,5,7,9,11,13 and asserts bit-identical fingerprint
sets. The harness mirrors `scheme_a_set_identity_k17`'s pattern:
binary-fp-compare per global_id, then a sorted-set comparison.
Capture NCU on pilot K=13 mul with `--features pilot-fingerprint-only`,
record `launch__registers_per_thread`, `launch__local_memory_per_thread_bytes`,
WCPI, and Long-Scoreboard stall. The acceptance bar from §1 (local mem
0; WCPI ≤ 10; Long-Scoreboard ≤ 5 cyc / ≤ 30 %) gates retiring the
feature flag.

The current commit advances Phase 0 (scaffold + audits) only. Phases
A-C remain.
