#!/usr/bin/env bash
# survey/gpu/measure.sh — Measure PTX instruction counts for CUDA elementary math functions.
#
# Usage:
#   nix develop .#cuda --command -- bash survey/gpu/measure.sh
#
# Output: writes survey/gpu/results.csv
#
# Methodology:
#   1. Generate a .cu file with extern "C" __device__ wrappers for all functions.
#   2. Compile to PTX with nvcc --device-c -arch=sm_89.
#   3. For each function, extract its PTX body and count instruction lines.
#   4. Identify hardware ops (SFU, ALU, rounding) vs software implementations.
#
# Precision is inferred from the function name prefix:
#   d_     → f64 (double)
#   f_     → f32 (float, IEEE)
#   f___   → f32 fast (SFU approximate)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMPDIR=$(mktemp -d)
trap 'rm -rf "$TMPDIR"' EXIT

CU_SRC="$TMPDIR/gpu_math.cu"
PTX="$TMPDIR/gpu_math.ptx"

# ── Prerequisites ────────────────────────────────────────────────────────────

if ! command -v nvcc &>/dev/null; then
    echo "ERROR: nvcc not found." >&2
    echo "Run: nix develop .#cuda --command -- bash survey/gpu/measure.sh" >&2
    exit 1
fi

NVCC_VER=$(nvcc --version | grep -oP 'release \K[0-9.]+')
echo "# nvcc: $NVCC_VER, arch: sm_89" >&2

# ── Generate CUDA source ────────────────────────────────────────────────────

cat > "$CU_SRC" << 'CUDA'
#include <math.h>

// Arithmetic
extern "C" __device__ double d_add(double a, double b) { return a + b; }
extern "C" __device__ float  f_addf(float a, float b)  { return a + b; }
extern "C" __device__ double d_sub(double a, double b) { return a - b; }
extern "C" __device__ float  f_subf(float a, float b)  { return a - b; }
extern "C" __device__ double d_mul(double a, double b) { return a * b; }
extern "C" __device__ float  f_mulf(float a, float b)  { return a * b; }
extern "C" __device__ double d_div(double a, double b) { return a / b; }
extern "C" __device__ float  f_divf(float a, float b)  { return a / b; }
extern "C" __device__ float  f___divf(float a, float b) { return __fdividef(a, b); }
extern "C" __device__ double d_neg(double a) { return -a; }
extern "C" __device__ float  f_negf(float a) { return -a; }
extern "C" __device__ double d_fma(double a, double b, double c) { return fma(a, b, c); }
extern "C" __device__ float  f_fmaf(float a, float b, float c)   { return fmaf(a, b, c); }
extern "C" __device__ double d_fabs(double a) { return fabs(a); }
extern "C" __device__ float  f_fabsf(float a) { return fabsf(a); }
extern "C" __device__ double d_fmin(double a, double b) { return fmin(a, b); }
extern "C" __device__ float  f_fminf(float a, float b)  { return fminf(a, b); }
extern "C" __device__ double d_fmax(double a, double b) { return fmax(a, b); }
extern "C" __device__ float  f_fmaxf(float a, float b)  { return fmaxf(a, b); }

// Rounding
extern "C" __device__ double d_ceil(double a)  { return ceil(a); }
extern "C" __device__ float  f_ceilf(float a)  { return ceilf(a); }
extern "C" __device__ double d_floor(double a) { return floor(a); }
extern "C" __device__ float  f_floorf(float a) { return floorf(a); }
extern "C" __device__ double d_round(double a) { return round(a); }
extern "C" __device__ float  f_roundf(float a) { return roundf(a); }
extern "C" __device__ double d_trunc(double a) { return trunc(a); }
extern "C" __device__ float  f_truncf(float a) { return truncf(a); }
extern "C" __device__ double d_rint(double a)  { return rint(a); }
extern "C" __device__ float  f_rintf(float a)  { return rintf(a); }

// Square root
extern "C" __device__ double d_sqrt(double a)  { return sqrt(a); }
extern "C" __device__ float  f_sqrtf(float a)  { return sqrtf(a); }
extern "C" __device__ double d_rsqrt(double a) { return rsqrt(a); }
extern "C" __device__ float  f_rsqrtf(float a) { return rsqrtf(a); }

// Exponential
extern "C" __device__ double d_exp(double a)   { return exp(a); }
extern "C" __device__ float  f_expf(float a)   { return expf(a); }
extern "C" __device__ float  f___expf(float a) { return __expf(a); }
extern "C" __device__ double d_exp2(double a)   { return exp2(a); }
extern "C" __device__ float  f_exp2f(float a)   { return exp2f(a); }
extern "C" __device__ double d_expm1(double a)   { return expm1(a); }
extern "C" __device__ float  f_expm1f(float a)   { return expm1f(a); }

// Logarithmic
extern "C" __device__ double d_log(double a)   { return log(a); }
extern "C" __device__ float  f_logf(float a)   { return logf(a); }
extern "C" __device__ float  f___logf(float a) { return __logf(a); }
extern "C" __device__ double d_log2(double a)   { return log2(a); }
extern "C" __device__ float  f_log2f(float a)   { return log2f(a); }
extern "C" __device__ double d_log10(double a)   { return log10(a); }
extern "C" __device__ float  f_log10f(float a)   { return log10f(a); }
extern "C" __device__ double d_log1p(double a)   { return log1p(a); }
extern "C" __device__ float  f_log1pf(float a)   { return log1pf(a); }

// Trigonometric
extern "C" __device__ double d_sin(double a)   { return sin(a); }
extern "C" __device__ float  f_sinf(float a)   { return sinf(a); }
extern "C" __device__ float  f___sinf(float a) { return __sinf(a); }
extern "C" __device__ double d_cos(double a)   { return cos(a); }
extern "C" __device__ float  f_cosf(float a)   { return cosf(a); }
extern "C" __device__ float  f___cosf(float a) { return __cosf(a); }
extern "C" __device__ double d_tan(double a)   { return tan(a); }
extern "C" __device__ float  f_tanf(float a)   { return tanf(a); }
extern "C" __device__ float  f___tanf(float a) { return __tanf(a); }
extern "C" __device__ void d_sincos(double a, double *s, double *c) { sincos(a, s, c); }
extern "C" __device__ void f_sincosf(float a, float *s, float *c)   { sincosf(a, s, c); }
extern "C" __device__ void f___sincosf(float a, float *s, float *c) { __sincosf(a, s, c); }

// Inverse trigonometric
extern "C" __device__ double d_asin(double a) { return asin(a); }
extern "C" __device__ float  f_asinf(float a) { return asinf(a); }
extern "C" __device__ double d_acos(double a) { return acos(a); }
extern "C" __device__ float  f_acosf(float a) { return acosf(a); }
extern "C" __device__ double d_atan(double a) { return atan(a); }
extern "C" __device__ float  f_atanf(float a) { return atanf(a); }
extern "C" __device__ double d_atan2(double a, double b) { return atan2(a, b); }
extern "C" __device__ float  f_atan2f(float a, float b)  { return atan2f(a, b); }

// Hyperbolic
extern "C" __device__ double d_sinh(double a) { return sinh(a); }
extern "C" __device__ float  f_sinhf(float a) { return sinhf(a); }
extern "C" __device__ double d_cosh(double a) { return cosh(a); }
extern "C" __device__ float  f_coshf(float a) { return coshf(a); }
extern "C" __device__ double d_tanh(double a) { return tanh(a); }
extern "C" __device__ float  f_tanhf(float a) { return tanhf(a); }

// Inverse hyperbolic
extern "C" __device__ double d_asinh(double a) { return asinh(a); }
extern "C" __device__ float  f_asinhf(float a) { return asinhf(a); }
extern "C" __device__ double d_acosh(double a) { return acosh(a); }
extern "C" __device__ float  f_acoshf(float a) { return acoshf(a); }
extern "C" __device__ double d_atanh(double a) { return atanh(a); }
extern "C" __device__ float  f_atanhf(float a) { return atanhf(a); }

// Power / root
extern "C" __device__ double d_pow(double a, double b) { return pow(a, b); }
extern "C" __device__ float  f_powf(float a, float b)  { return powf(a, b); }
extern "C" __device__ float  f___powf(float a, float b) { return __powf(a, b); }
extern "C" __device__ double d_cbrt(double a) { return cbrt(a); }
extern "C" __device__ float  f_cbrtf(float a) { return cbrtf(a); }
extern "C" __device__ double d_hypot(double a, double b) { return hypot(a, b); }
extern "C" __device__ float  f_hypotf(float a, float b)  { return hypotf(a, b); }

// Special
extern "C" __device__ double d_erf(double a)    { return erf(a); }
extern "C" __device__ float  f_erff(float a)    { return erff(a); }
extern "C" __device__ double d_erfc(double a)   { return erfc(a); }
extern "C" __device__ float  f_erfcf(float a)   { return erfcf(a); }
extern "C" __device__ double d_tgamma(double a) { return tgamma(a); }
extern "C" __device__ float  f_tgammaf(float a) { return tgammaf(a); }
extern "C" __device__ double d_lgamma(double a) { return lgamma(a); }
extern "C" __device__ float  f_lgammaf(float a) { return lgammaf(a); }

// Fast f32 divide
extern "C" __device__ float f___fdividef(float a, float b) { return __fdividef(a, b); }
CUDA

# ── Compile ──────────────────────────────────────────────────────────────────

nvcc -ptx --device-c -arch=sm_89 -o "$PTX" "$CU_SRC" 2>/dev/null
if [[ ! -s "$PTX" ]]; then
    echo "ERROR: PTX compilation failed" >&2
    exit 1
fi

# ── Hardware instruction patterns ────────────────────────────────────────────

is_hw_op() {
    local body="$1"
    local ops=()

    for pat in \
        'ex2\.approx' 'lg2\.approx' 'sin\.approx' 'cos\.approx' \
        'rcp\.approx' 'rsqrt\.approx' 'sqrt\.rn' 'sqrt\.approx' \
        'fma\.rn' 'abs\.[fi]' 'neg\.[fi]' \
        'min\.[fusbi]' 'max\.[fusbi]' \
        'cvt\.r[nmzp]i' 'div\.approx'
    do
        local match
        match=$(echo "$body" | grep -oP "$pat" | head -1 || true)
        if [[ -n "$match" ]]; then
            ops+=("$match")
        fi
    done

    if [[ ${#ops[@]} -gt 0 ]]; then
        local IFS=';'
        echo "yes:${ops[*]}"
    elif echo "$body" | grep -qP 'call\.uni'; then
        echo "no:call"
    else
        echo "no"
    fi
}

precision_of() {
    case "$1" in
        f___*) echo "f32_fast" ;;
        f_*)   echo "f32" ;;
        d_*)   echo "f64" ;;
        *)     echo "unknown" ;;
    esac
}

base_name_of() {
    echo "$1" | sed -E 's/^(d_|f___|f_)//'
}

# ── Extract and measure each function ────────────────────────────────────────

OUT="$SCRIPT_DIR/results.csv"

{
echo "function,precision,instructions,hardware"

grep -oP '\.visible\s+\.func\s+.*?\b(d_|f___|f_)\w+' "$PTX" \
    | grep -oP '(d_|f___|f_)\w+' \
    | while read -r func_name; do

    body=$(awk "
        /\\.visible .* ${func_name}\\(/ { found=1; depth=0 }
        found { print }
        found && /{/ { depth++ }
        found && /}/ { depth--; if (depth<=0) { found=0 } }
    " "$PTX")

    insns=$(echo "$body" | grep -cP '^\t(?!\.reg|\.param|\.local|\.pragma|\.loc|\$)[a-z@]' || true)

    hw=$(is_hw_op "$body")
    prec=$(precision_of "$func_name")
    base=$(base_name_of "$func_name")

    echo "$base,$prec,$insns,$hw"
done
} > "$OUT"

echo "Wrote $OUT ($(wc -l < "$OUT") lines)" >&2
