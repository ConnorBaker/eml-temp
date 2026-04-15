#!/usr/bin/env bash
# survey/cpu/measure.sh — Measure x86-64 instruction counts for glibc elementary math functions.
#
# Usage:
#   nix develop --command -- bash survey/cpu/measure.sh
#
# Output: writes survey/cpu/results.csv
#
# Methodology:
#   For each function, we compile a minimal C wrapper with gcc -O2 -mfma -S,
#   then inspect the generated assembly. We count instructions in the test
#   function and classify whether the compiler emitted hardware instructions
#   or a library call (jmp/call to PLT).
#
#   For library calls, the actual work happens inside glibc's libm. We find
#   the libm implementation by asking gcc for the libm path, then disassemble
#   the relevant symbol and count its instructions.
#
# No manual nix store paths. All paths derived from gcc at runtime.

set -euo pipefail

TMPDIR=$(mktemp -d)
trap 'rm -rf "$TMPDIR"' EXIT

GCC_VERSION=$(gcc --version | head -1)

# ── Locate libm ──────────────────────────────────────────────────────────────

# gcc -print-file-name=libm.so returns either a real .so or a linker script.
LIBM_PATH=$(gcc -print-file-name=libm.so)

if file "$LIBM_PATH" | grep -q "ASCII text"; then
    # It's a linker script. Extract the real .so path from it.
    LIBM_PATH=$(grep -oP '/\S+libm\.so\.\d+' "$LIBM_PATH" | head -1)
fi

LIBM_PATH=$(readlink -f "$LIBM_PATH")

if [[ ! -f "$LIBM_PATH" ]]; then
    echo "ERROR: Could not locate libm. gcc -print-file-name gave: $(gcc -print-file-name=libm.so)" >&2
    exit 1
fi

echo "# gcc: $GCC_VERSION" >&2
echo "# libm: $LIBM_PATH" >&2

# ── Disassemble libm once ────────────────────────────────────────────────────

DISASM="$TMPDIR/libm.dis"
echo "# Disassembling libm..." >&2
objdump -d "$LIBM_PATH" > "$DISASM"

# ── Count instructions for a libm symbol ─────────────────────────────────────

count_libm() {
    local func="$1"

    # Search priority:
    #   1. FMA-optimized (the fast path on modern x86-64 with AVX2+FMA)
    #   2. SSE4.1 variant (rounding instructions)
    #   3. IEEE named variants
    #   4. Bare prefixed variants
    #   5. Versioned symbols (may include IFUNC dispatch — large, use as last resort)
    for sym in \
        "__ieee754_${func}_fma" \
        "__${func}_fma" \
        "__${func}_fma3" \
        "__${func}_fma4" \
        "__${func}_sse41" \
        "__${func}_avx" \
        "__ieee754_${func}" \
        "__${func}" \
        "${func}" \
        "${func}@@GLIBC_" \
        "${func}@GLIBC_"
    do
        local count
        # Match the EXACT symbol (or symbol with @GLIBC version suffix).
        # Use word boundary after the symbol to avoid prefix matching
        # (e.g., __ieee754_exp_fma must not match __ieee754_exp_fma4).
        count=$(awk "/^[0-9a-f]+ <${sym}(@[^>]*)?>:/,/^$/" "$DISASM" \
                | grep -cP '^\s+[0-9a-f]+:' || true)
        if [[ "$count" -gt 0 ]]; then
            echo "$count"
            return
        fi
    done
    echo "?"
}

# ── Compile wrapper and analyze ──────────────────────────────────────────────

analyze() {
    local func="$1" expr="$2" sig="$3"

    cat > "$TMPDIR/test.c" <<EOF
#include <math.h>
double test($sig) { return $expr; }
EOF

    gcc -O2 -mfma -S -o "$TMPDIR/test.s" "$TMPDIR/test.c" -lm 2>/dev/null

    local body
    body=$(sed -n '/^test:/,/\.size.*test/p' "$TMPDIR/test.s")

    local insns
    insns=$(echo "$body" | grep -cP '^\t[a-z]' || true)

    local hw="no"
    if   echo "$body" | grep -qP 'vsqrtsd|sqrtsd';                  then hw="yes:sqrt"
    elif echo "$body" | grep -qP 'vfmadd|vfmsub|vfnmadd|vfnmsub';   then hw="yes:fma"
    elif echo "$body" | grep -qP 'vroundsd|roundsd';                 then hw="yes:round"
    elif echo "$body" | grep -qP 'vminsd|vmaxsd|minsd|maxsd';        then hw="yes:minmax"
    elif echo "$body" | grep -qP 'vandpd|vxorpd|andpd|xorpd';       then hw="yes:bitop"
    elif echo "$body" | grep -qP 'vaddsd|addsd|vsubsd|subsd|vmulsd|mulsd|vdivsd|divsd'; then hw="yes:arith"
    fi

    if echo "$body" | grep -qP '\b(call|jmp)\b.*@PLT'; then
        if [[ "$hw" == "no" ]]; then hw="no:call"; fi
    fi

    echo "$insns,$hw"
}

# ── Function list ────────────────────────────────────────────────────────────
#
# Format: func:expr:signature
# Signature uses a,b,c as parameter names.

FUNCTIONS=(
    # Arithmetic (hardware expected)
    "add:a + b:double a, double b"
    "sub:a - b:double a, double b"
    "mul:a * b:double a, double b"
    "div:a / b:double a, double b"
    "neg:-a:double a"
    # math.h arithmetic
    "fma:fma(a, b, c):double a, double b, double c"
    "fabs:fabs(a):double a"
    "fmin:fmin(a, b):double a, double b"
    "fmax:fmax(a, b):double a, double b"
    "fdim:fdim(a, b):double a, double b"
    "remainder:remainder(a, b):double a, double b"
    "fmod:fmod(a, b):double a, double b"
    # Rounding
    "ceil:ceil(a):double a"
    "floor:floor(a):double a"
    "round:round(a):double a"
    "trunc:trunc(a):double a"
    "rint:rint(a):double a"
    "nearbyint:nearbyint(a):double a"
    # Root
    "sqrt:sqrt(a):double a"
    # Exponential
    "exp:exp(a):double a"
    "exp2:exp2(a):double a"
    "expm1:expm1(a):double a"
    # Logarithmic
    "log:log(a):double a"
    "log2:log2(a):double a"
    "log10:log10(a):double a"
    "log1p:log1p(a):double a"
    # Trigonometric
    "sin:sin(a):double a"
    "cos:cos(a):double a"
    "tan:tan(a):double a"
    # Inverse trig
    "asin:asin(a):double a"
    "acos:acos(a):double a"
    "atan:atan(a):double a"
    "atan2:atan2(a, b):double a, double b"
    # Hyperbolic
    "sinh:sinh(a):double a"
    "cosh:cosh(a):double a"
    "tanh:tanh(a):double a"
    # Inverse hyperbolic
    "asinh:asinh(a):double a"
    "acosh:acosh(a):double a"
    "atanh:atanh(a):double a"
    # Power
    "pow:pow(a, b):double a, double b"
    "cbrt:cbrt(a):double a"
    "hypot:hypot(a, b):double a, double b"
    # Special
    "erf:erf(a):double a"
    "erfc:erfc(a):double a"
    "tgamma:tgamma(a):double a"
    "lgamma:lgamma(a):double a"
)

# ── Output ───────────────────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$SCRIPT_DIR/results.csv"

{
echo "function,precision,instructions,hardware"

for entry in "${FUNCTIONS[@]}"; do
    IFS=':' read -r func expr sig <<< "$entry"

    # Arithmetic operators have no libm symbol
    case "$func" in
        add|sub|mul|div|neg)
            result=$(analyze "$func" "$expr" "$sig")
            echo "$func,f64,$(echo "$result" | cut -d, -f1),$(echo "$result" | cut -d, -f2)"
            continue
            ;;
    esac

    libm=$(count_libm "$func")
    result=$(analyze "$func" "$expr" "$sig")
    gcc_insns=$(echo "$result" | cut -d, -f1)
    hw=$(echo "$result" | cut -d, -f2)

    # Effective: hardware ops use gcc count, library calls use libm count
    if [[ "$hw" == yes:* ]]; then
        effective="$gcc_insns"
    elif [[ "$libm" != "?" ]]; then
        effective="$libm"
    else
        effective="$gcc_insns"
    fi

    echo "$func,f64,$effective,$hw"
done
} > "$OUT"

echo "Wrote $OUT ($(wc -l < "$OUT") lines)" >&2
