# Elementary Function Implementation Survey

Surveyed on: 2026-04-14
CPU: x86-64, glibc 2.42, GCC 15.2.0
GPU: NVIDIA CUDA 12.9, PTX for sm_89 (Ada Lovelace / RTX 4090)

## Methodology and Reproduction

All measurements taken inside `nix develop` shells from this project's flake.
No system-level dependencies beyond Nix.

### CPU: glibc libm disassembly

**Step 1: Locate libm.**
```bash
nix develop --command -- bash -c 'gcc -print-file-name=libm.so'
# Output is a linker script; extract the real .so:
cat $(gcc -print-file-name=libm.so)
# Look for: GROUP ( /nix/store/...-glibc-2.42-51/lib/libm.so.6 ... )
```
On this machine: `/nix/store/jms7zxzm7w1whczwny5m3gkgdjghmi2r-glibc-2.42-51/lib/libm.so.6`

**Step 2: Count instructions per function.**
glibc uses several naming conventions. Search in priority order:
`__ieee754_<func>_fma`, `__<func>_fma`, `__ieee754_<func>`, `__<func>`, `<func>`

```bash
LIBM=/nix/store/...-glibc-2.42-51/lib/libm.so.6
SYMBOL=__ieee754_exp_fma
objdump -d "$LIBM" | sed -n "/<${SYMBOL}>:/,/^$/p" | grep -c "^\s*[0-9a-f]*:"
```

The `sed` extracts from the symbol label to the next blank line (end of function).
The `grep -c` counts lines matching the instruction pattern (hex address at start).
This counts ALL instructions including branches, nops, and multiple return paths.

Suffix conventions: no suffix = f64 (double), `f` = f32 (float), `l` = f80 (long double).

**Step 3: Check for hardware instructions.**
Compile a trivial wrapper and inspect the assembly:
```bash
echo 'double f(double x) { return __builtin_sqrt(x); }' | \
  gcc -O2 -S -x c - -o /dev/stdout 2>/dev/null | grep -E "vsqrt|call|ret"
```
If the output contains `vsqrtsd` → hardware instruction.
If it contains `call sqrt@PLT` → library call (software).

Functions confirmed as hardware on x86-64:
- `sqrt` → `vsqrtsd` / `vsqrtss` (SSE/AVX, IEEE-compliant)
- `fma` → `vfmadd*` (requires `-mfma` or AVX2 target; GCC at -O2 emits `call fma@PLT` by default)
- `fabs` → compiled away (bit mask on sign bit, or just `ret` if unused)
- `copysign` → compiled to blend/bit operations

### GPU: CUDA PTX analysis

**Step 1: Enter the CUDA dev shell.**
```bash
nix develop .#cuda
```
This provides `nvcc` (CUDA 12.9), `ptxas`, `nvdisasm`, `cuobjdump`.

**Step 2: Create a source file with all functions.**
Write a `.cu` file with `extern "C" __device__` wrappers for each function.
Three variants per function where applicable:
- `d_<func>` — f64 (double)
- `f_<func>f` — f32 standard (float, IEEE-compliant)
- `f___<func>f` — f32 fast (SFU approximate, e.g., `__expf`)

Source file used: `/tmp/gpu_math.cu` (see conversation log for full listing)

**Step 3: Compile to PTX.**
```bash
nvcc -ptx --device-c -arch=sm_89 -o /tmp/gpu_math.ptx /tmp/gpu_math.cu
```
Flags:
- `-ptx` — emit PTX (virtual ISA), not SASS (machine code)
- `--device-c` — compile device code as relocatable (prevents dead-code elimination)
- `-arch=sm_89` — target Ada Lovelace (RTX 4090). Change for other GPUs.

**Step 4: Count PTX instructions per function.**
```bash
FUNC=d_exp
sed -n "/.visible .func.*${FUNC}/,/.visible .func\|^}/p" /tmp/gpu_math.ptx | \
  grep -cE "^\s+(add|sub|mul|div|fma|mov|ld\.|st\.|setp|selp|cvt|ex2|lg2|sin|cos|rcp|rsqrt|sqrt|abs|neg|and|or|xor|shl|shr|bra|call|ret)"
```
This counts computational PTX instructions, excluding labels, directives, and
register declarations. The count is an approximation — PTX is a virtual ISA
and `ptxas` may expand or contract instructions when compiling to SASS.

For exact SASS instruction counts, compile further and disassemble:
```bash
ptxas -arch=sm_89 -o /tmp/gpu_math.cubin /tmp/gpu_math.ptx
nvdisasm /tmp/gpu_math.cubin
```

**Step 5: Identify hardware operations.**
In the PTX output, these instructions map to hardware units:
- `sqrt.rn.f64` / `sqrt.rn.f32` → ALU (hardware square root)
- `fma.rn.f64` / `fma.rn.f32` → ALU (fused multiply-add)
- `abs.f64` / `abs.f32` → ALU (absolute value)
- `ex2.approx.f32` → SFU (approximate 2^x, f32 only, ~22-bit precision)
- `lg2.approx.f32` → SFU (approximate log₂(x), f32 only, ~22-bit precision)
- `sin.approx.f32` → SFU (approximate sin, f32 only, |error| ≤ 2⁻²¹·⁴¹)
- `cos.approx.f32` → SFU (approximate cos, f32 only, |error| ≤ 2⁻²¹·⁴¹)
- `rcp.approx.f32` → SFU (approximate 1/x, f32 only)
- `rsqrt.approx.f32` → SFU (approximate 1/√x, f32 only)

No `.f64` variants exist for SFU operations. All f64 transcendentals are
pure software (libdevice, compiled from `libdevice.10.bc` LLVM bitcode).

### Caveats

- **PTX ≠ SASS.** PTX is a virtual ISA. The actual machine instruction count
  (SASS) may differ after `ptxas` optimization. PTX counts are directional,
  not exact cycle counts.
- **Instruction count ≠ latency.** Pipeline depth, memory access patterns,
  and instruction-level parallelism affect actual throughput.
- **glibc version matters.** Different glibc versions (especially the FMA
  vs non-FMA variants) have different instruction counts. The `_fma` suffix
  indicates FMA-optimized codepaths (used when `-mfma` or AVX2 is available).
- **Compiler flags matter for CPU.** GCC at `-O2` does NOT inline most math
  functions. At `-O2 -ffast-math`, GCC may optimize compositions like
  `exp(log(x))` → `x`. At `-O3 -ffast-math -funsafe-math-optimizations`,
  more aggressive rewrites apply.

## Instruction Count vs Latency vs Throughput

### Why instruction count is insufficient

Instruction count is a rough proxy for cost but NOT a direct measure.
Different instructions have vastly different latencies and throughputs.

### CPU latency data (NOT MEASURED — references only)

The following latency/throughput data is from published references, NOT
measured on this machine. It should be validated via microbenchmarks
before being used for optimization decisions.

**Sources:**
- Agner Fog, "Instruction tables" (https://agner.org/optimize/) — the
  canonical reference for x86 instruction latency/throughput per µarch
- Intel Intrinsics Guide (https://www.intel.com/content/www/us/en/docs/intrinsics-guide/)
- Intel 64 and IA-32 Architectures Optimization Reference Manual

**Representative values (Zen 4 / Raptor Lake class, approximate):**

| Instruction | Latency (cycles) | Throughput (ops/cycle) | Source |
|---|---|---|---|
| addsd/subsd (f64 add/sub) | 3 | 2 | Agner Fog |
| mulsd (f64 multiply) | 3-4 | 1-2 | Agner Fog |
| vfmadd*sd (f64 FMA) | 4 | 2 | Agner Fog |
| vsqrtsd (f64 sqrt) | 12-18 | 1/6 to 1/12 | Agner Fog |
| divsd (f64 divide) | 13-22 | 1/6 to 1/14 | Agner Fog |
| Memory load (L1 hit) | 4-5 | 2 | Agner Fog |
| Memory load (L2 hit) | ~12 | ~1 | Agner Fog |
| Branch (predicted) | ~1 | 1 | Agner Fog |
| Branch (mispredicted) | ~15-20 | — | Intel manual |

**How to measure on this machine:**
```bash
# Option 1: Use perf stat for overall cycle counts
echo '#include <math.h>
volatile double x = 1.5, r;
int main() { for(int i=0;i<100000000;i++) r=exp(x); }' > /tmp/bench.c
gcc -O2 -o /tmp/bench /tmp/bench.c -lm
perf stat /tmp/bench

# Option 2: Use nanobench (https://github.com/andreas-abel/nanoBench)
# for per-instruction latency measurement

# Option 3: Use Agner Fog's test programs
# (https://agner.org/optimize/#testp)
```

**TODO:** Measure actual per-function latency on this machine using perf
or nanobench. The instruction counts from our survey give upper bounds,
but the actual cycle cost depends on:
- Pipeline depth and out-of-order execution (independent instructions overlap)
- Dependent FMA chain length (the critical path through polynomial evaluation)
- Table lookup cache behavior (128-entry tables fit in L1)
- Branch prediction accuracy (range reduction branches are predictable)

### GPU latency data (NOT MEASURED — references only)

NVIDIA does not publish per-instruction latency numbers. GPU latency data
is reverse-engineered via microbenchmarks.

**Sources:**
- Jia et al., "Dissecting the NVIDIA Volta GPU Architecture via
  Microbenchmarking" (2018) — foundational GPU µarch characterization
- Lopes et al., "Exploring GPU microarchitectural pipelining" (2019)
- NVIDIA PTX ISA specification — precision bounds but not latencies
- NVIDIA CUDA C++ Programming Guide, Appendix E — ULP error bounds

**Representative values (Ampere/Ada class, approximate):**

| Operation | Latency (cycles) | Throughput | Notes |
|---|---|---|---|
| f32 FMA | ~4 | 1 per core per cycle | 128 FP32 cores per SM |
| f64 FMA | ~8 | 1/32 or 1/64 of f32 | Consumer GPUs deprioritize f64 |
| SFU (ex2, lg2, sin, cos) | ~8 | 1 per SM per cycle | 4 SFU units per SM |
| sqrt.f32 | ~8 | ~1/4 per SM per cycle | Approximate |
| sqrt.f64 | ~16 | varies | Software on some arches |
| Shared memory load | ~20-30 | varies by bank conflicts | |
| Global memory load (cached) | ~200-400 | coalesced: high bandwidth | |

**How to measure:**
```bash
# Use NVIDIA's cuda-samples or write microbenchmark kernels
# that time individual operations in isolation.
# See: https://github.com/NVIDIA/cuda-samples
```

**TODO:** Measure actual SFU and ALU latencies on target GPU.

### Impact on EML optimization

Instruction count and latency give different optimization targets:

**K-optimal (minimize instruction count):** Good when all operations have
similar cost, or when total work matters (throughput-bound GPU workloads).

**Depth-optimal (minimize critical-path latency):** Minimize the longest
path from leaf to root in the EML tree. A balanced K=19 tree has depth ~4;
a chain K=19 tree has depth ~9. Same K, but:
- Balanced: latency ≈ 4 × (exp_lat + log_lat + sub_lat)
- Chain: latency ≈ 9 × (exp_lat + log_lat + sub_lat)

This matters for latency-sensitive single-threaded code.

**Throughput-optimal (minimize fused cost):** When operations share
structure (e.g., exp and log both do range reduction against powers of 2),
fused implementations cost less than the sum of parts. The optimal tree
under a fused cost model may differ from K-optimal.

**Precision-tier-optimal:** The cost ratio between operations changes
dramatically across precision tiers:

| Tier | exp cost | log cost | sub cost | exp:sub ratio |
|------|---------|---------|---------|--------------|
| CPU f64 | ~30 cycles | ~35 cycles | ~3 cycles | 10:1 |
| GPU f64 | ~40 cycles | ~60 cycles | ~4 cycles | 10:1 |
| GPU f32 (IEEE) | ~10 cycles | ~15 cycles | ~4 cycles | 3:1 |
| GPU f32 (SFU) | ~8 cycles | ~8 cycles | ~4 cycles | 2:1 |
| GPU BF16 | ~15 cycles (via f32) | ~20 cycles (via f32) | ~4 cycles | 4:1 |

When exp is 10x more expensive than sub, K-optimal trees that minimize
total exp/log count are good. When exp is only 2x sub (SFU tier), the
tree structure matters less — depth becomes the dominant factor.

## Beyond EML: Choice of Base Function(s)

The paper proves eml(a,b) = exp(a) - ln(b) is Sheffer-complete for
continuous functions (any continuous function can be expressed as an
EML tree). But EML is one specific choice. The choice of base should
depend on the optimization target:

**Key insight:** The cost of the base operation determines the
cost landscape for all derived functions. Different hardware targets
have different relative costs for exp, log, sin, cos, sqrt, fma.
The optimal Sheffer base for a given target minimizes the WEIGHTED
cost of computing the functions you care about.

**Examples of how hardware changes the optimal base:**

1. **CPU f64 (exp≈30cy, log≈35cy, sqrt≈15cy, fma≈4cy):**
   EML = exp+log+sub ≈ 68 cycles per node. A base using sqrt+fma
   would be ~19 cycles per node — 3.5x cheaper if such a base is
   Sheffer-complete.

2. **GPU SFU (exp≈8cy, log≈8cy, sin≈8cy, cos≈8cy):**
   All SFU operations cost the same. The choice of base doesn't
   matter for per-node cost — only K (node count) matters.

3. **GPU f64 (exp≈40cy, log≈60cy, sqrt≈16cy, fma≈8cy):**
   log is 50% more expensive than exp. A log-heavy base is worse
   than an exp-heavy one. EML uses one exp and one log per node —
   a base using two exps (e.g., exp(a) - exp(b)) might be cheaper
   if it's Sheffer-complete.

**Open questions:**
- Which combinations of elementary functions are Sheffer-complete?
- For each Sheffer-complete base, what are the K-optimal trees for
  the standard functions (add, mul, sin, cos, etc.)?
- How does the choice of base interact with fusion opportunities?
- Can we automatically SEARCH for the optimal base given a cost model?

These questions define the broader research program.

## Summary Table

### Legend
- **HW**: Single hardware instruction (ALU or SFU)
- **SW-N**: Software implementation, N instructions
- **SFU**: Special Function Unit (approximate, ~22-bit precision)
- **—**: Not available / not applicable

### CPU (x86-64 / glibc 2.42)

| Function | f64 (double) | f32 (float) | Hardware? |
|----------|-------------|-------------|-----------|
| **Arithmetic** | | | |
| add (+) | HW (addsd) | HW (addss) | **Yes** |
| sub (-) | HW (subsd) | HW (subss) | **Yes** |
| mul (*) | HW (mulsd) | HW (mulss) | **Yes** |
| div (/) | HW (divsd) | HW (divss) | **Yes** |
| neg (-x) | HW (xorpd sign bit) | HW (xorps) | **Yes** |
| fma | HW (vfmadd*) | HW (vfmadd*) | **Yes** (with -mfma) |
| fabs | HW (andpd mask) | HW (andps mask) | **Yes** (bit op) |
| copysign | HW (blend) | HW (blend) | **Yes** (bit op) |
| fmin | SW (call) | SW (call) | No (NaN handling) |
| fmax | SW (call) | SW (call) | No (NaN handling) |
| remainder | SW-25 | — | No |
| fmod | SW-25 | — | No |
| fdim | SW (call) | — | No |
| **Rounding** | | | |
| ceil | SW (call) | — | No (HW exists as roundsd but GCC won't inline) |
| floor | SW (call) | — | No (same) |
| round | SW (call) | — | No |
| trunc | SW (call) | — | No |
| rint | SW-12 (inline) | — | Partially (inlined but multi-instruction) |
| nearbyint | SW (call) | — | No |
| **Square Root** | | | |
| sqrt | HW (sqrtsd) | HW (sqrtss) | **Yes** (IEEE exact) |
| **Exponential** | | | |
| exp | SW-136 | SW-80 | No |
| exp2 | SW-~130 | SW-77 | No |
| expm1 | SW-278 | SW-224 | No |
| **Logarithmic** | | | |
| log | SW-157 | SW-75 | No |
| log2 | SW-161 | SW-74 | No |
| log10 | SW-33 | SW-34 | No |
| log1p | SW-219 | SW-245 | No |
| **Trigonometric** | | | |
| sin | SW-462 | SW-170 | No |
| cos | SW-467 | SW-165 | No |
| tan | SW-487 | SW-170 | No |
| **Inverse Trig** | | | |
| asin | SW-468 | SW-23 | No |
| acos | SW-469 | SW-23 | No |
| atan | SW-236 | SW-139 | No |
| atan2 | SW-647 | SW-65 | No |
| **Hyperbolic** | | | |
| sinh | SW-127 | SW-36 | No |
| cosh | SW-36 | SW-36 | No |
| tanh | SW-110 | SW-128 | No |
| **Inverse Hyperbolic** | | | |
| asinh | SW-102 | SW-186 | No |
| acosh | SW-15 | SW-15 | No |
| atanh | SW-76 | SW-18 | No |
| **Power / Root** | | | |
| pow | SW-454 | SW-268 | No |
| cbrt | SW-102 | SW-145 | No |
| hypot | SW-~100 | SW-~100 | No |
| **Special** | | | |
| erf | SW-372 | SW-127 | No |
| erfc | SW-407 | SW-224 | No |
| tgamma | SW-141 | SW-129 | No |
| lgamma | SW-~200 | SW-~200 | No |

**Hardware on CPU:** add, sub, mul, div, neg, fma, fabs, copysign, sqrt.
SSE4.1 roundsd exists for ceil/floor/trunc/rint but GCC does not inline
them due to NaN/exception-flag conformance requirements. fmin/fmax are
library calls (not minsd/maxsd) for the same reason.

**Everything else** is a glibc library call of 15-647 x86-64 instructions.

### GPU (NVIDIA CUDA 12.9 / sm_89)

| Function | f64 PTX insns | f32 PTX insns | f32 fast (__func) | Hardware? |
|----------|--------------|--------------|-------------------|-----------|
| **Exponential** | | | | |
| exp | 190 | 21 | 5 (mul + ex2.approx) | SFU (f32 fast only) |
| exp2 | 62 | 4 (ex2.approx) | — | **SFU (f32)** |
| expm1 | 68 | — | — | No |
| **Logarithmic** | | | | |
| log | 358 | 42 | 5 (lg2.approx + mul) | SFU (f32 fast only) |
| log2 | 83 | 45 | — | No (f32 SW despite lg2 existing) |
| log10 | 83 | — | — | No |
| log1p | 112 | — | — | No |
| **Trigonometric** | | | | |
| sin | 148 | 106 | 4 (sin.approx) | **SFU (f32 fast)** |
| cos | 116 | 107 | 4 (cos.approx) | **SFU (f32 fast)** |
| tan | 165 | 109 | 6 | SFU-derived |
| **Inverse Trig** | | | | |
| asin | 320 | — | — | No |
| acos | 325 | — | — | No |
| atan | 281 | — | — | No |
| atan2 | 93 | — | — | No |
| **Hyperbolic** | | | | |
| sinh | 92 | — | — | No |
| cosh | 59 | — | — | No |
| tanh | 86 | — | — | No |
| **Inverse Hyperbolic** | | | | |
| asinh | 222 | — | — | No |
| acosh | 213 | — | — | No |
| atanh | 124 | — | — | No |
| **Power / Root** | | | | |
| pow | 87 | 125 | 7 (lg2 + mul + ex2) | SFU-derived (f32 fast) |
| sqrt | 4 (sqrt.rn.f64) | 4 (sqrt.rn.f32) | — | **Yes (ALU)** |
| cbrt | 58 | — | — | No |
| hypot | 42 | — | — | No |
| **Special** | | | | |
| erf | 245 | — | — | No |
| erfc | 146 | — | — | No |
| tgamma | 487 | — | — | No |
| lgamma | 141 | — | — | No |
| **Arithmetic** | | | | |
| fma | 6 (fma.rn.f64) | 6 (fma.rn.f32) | — | **Yes (ALU)** |
| fabs | 4 (abs.f64) | — | — | **Yes (ALU)** |

### GPU SFU Details

The SFU (Special Function Unit) provides approximate f32-only operations:
- `ex2.approx.f32` — 2^x, ~22-bit mantissa precision
- `lg2.approx.f32` — log₂(x), ~22-bit precision
- `sin.approx.f32` — sin(x), absolute error ≤ 2⁻²¹·⁴¹
- `cos.approx.f32` — cos(x), absolute error ≤ 2⁻²¹·⁴¹
- `rcp.approx.f32` — 1/x
- `rsqrt.approx.f32` — 1/√x

Base conversion overhead for natural exp/log:
- `__expf(x)` = `ex2(x * log₂(e))` — one multiply + one SFU op
- `__logf(x)` = `lg2(x) * ln(2)` — one SFU op + one multiply

Constants observed in PTX:
- `0f3FB8AA3B` = log₂(e) ≈ 1.4427 (for exp → exp2 conversion)
- `0f3F317218` = ln(2) ≈ 0.6931 (for log2 → ln conversion)

## Key Observations

### 1. Only sqrt and fma are true hardware on both CPU and GPU
Everything else — exp, log, sin, cos, pow, and all transcendentals — is
SOFTWARE on both platforms. The instruction counts range from 15 to 650+.

### 2. GPU SFU is f32-approximate only
No f64 SFU operations exist. Double-precision transcendentals on GPU are
pure software (62-487 PTX instructions). The SFU gives ~22-bit precision,
not IEEE-compliant.

### 3. Massive fusion opportunities
| Pattern | Current cost | Fused cost | Savings |
|---------|-------------|------------|---------|
| exp(ln(x)) = x | 136+157=293 (CPU f64) | 0 | 293 insns |
| exp(ln(x)) = x | 190+358=548 (GPU f64) | 0 | 548 insns |
| exp(a)*exp(b)=exp(a+b) | 2×136=272 (CPU f64) | 136+1=137 | 135 insns |
| ln(a*b)=ln(a)+ln(b) | 1+2×157=315 (CPU f64) | 157+1=158 | 157 insns |
| eml(a,b)=exp(a)-ln(b) | 136+157+1=294 (CPU f64) | ~200 (fused) | ~94 insns |

### 4. Precision tiers create different optimization landscapes
| Tier | exp cost | log cost | Available hardware |
|------|---------|---------|-------------------|
| f64 IEEE | 136 (CPU) / 190 (GPU) | 157 (CPU) / 358 (GPU) | None |
| f32 IEEE | 80 (CPU) / 21 (GPU) | 75 (CPU) / 42 (GPU) | None |
| f32 SFU (~22 bit) | 5 (GPU) | 5 (GPU) | SFU ex2/lg2 |
| BF16 | promote→f32→round | promote→f32→round | Via f32 path |
| FP8 | lookup table? | lookup table? | TBD |

At the SFU tier, exp and log are nearly free (5 PTX instructions each).
The K-optimal EML tree at this tier is different from the f64 tier because
the COST MODEL for exp/log changes dramatically.
