//! cvc5 K=7 ln synthesis spike. See `docs/research/k_minimal_synthesis_strategies.md` §6.5.
//!
//! This crate is library-only scaffolding; all interesting code lives in
//! `tests/k7_ln_spike.rs`. The library re-exports `cvc5` purely so that
//! `cargo build`/`cargo check` exercises the cvc5 build pipeline before
//! the integration test runs.
//!
//! # Build environment
//!
//! The crate depends on `cvc5 = "0.4.0"` with the `static` feature, which
//! compiles cvc5 1.3.1 from source (~2 minutes on the target host). Two
//! environment quirks must be worked around when building inside this
//! workspace's `nix develop .#cuda` shell:
//!
//! 1. **`/usr/bin/gmake` vs the Nix-provided GNU Make.** The Poly-EP and
//!    GMP-EP `ExternalProject_Add` cmake stamps hard-code `/usr/bin/gmake`,
//!    which on Ubuntu 24.04 is GNU Make 4.3. That version does not parse
//!    the fifo-style jobserver auth string ("invalid --jobserver-auth
//!    string 'fifo:/tmp/...'") that the Nix-provided GNU Make 4.4.1 emits.
//!    Symlink `gmake -> $(which make)` somewhere PATH-earlier than
//!    `/usr/bin`, e.g.:
//!
//!    ```sh
//!    mkdir -p /tmp/make-shim
//!    ln -sf $(which make) /tmp/make-shim/gmake
//!    export PATH=/tmp/make-shim:$PATH
//!    unset MAKEFLAGS MFLAGS MAKELEVEL
//!    ```
//!
//! 2. **clang 21 vs the bundled GMP `gmpxx.h`.** Nix's `llvmPackages_latest`
//!    is clang 21, which enables `-Wdeprecated-literal-operator` as an
//!    error. cvc5's bundled GMP 6.x ships `gmpxx.h` containing
//!    `operator"" _mpz` (with the deprecated space). Demote to a warning:
//!
//!    ```sh
//!    export CXXFLAGS="-Wno-deprecated-literal-operator \
//!                     -Wno-error=deprecated-literal-operator $CXXFLAGS"
//!    ```
//!
//! With both workarounds applied, `cargo build -p cvc5-spike` succeeds.
//!
//! # Findings (TL;DR)
//!
//! - The cvc5 Rust crate (v0.4.0) exposes `Kind::Exponential` but has
//!   **no `Logarithm` kind**. `log(b)` must be encoded as a fresh real
//!   `lb` constrained by `exp(lb) = b ∧ b > 0`.
//! - With both `tlimit` and `tlimit-per` set to 60000 ms, cvc5 returns
//!   `UNKNOWN (TIMEOUT)` after ~60 s on the verification of the known K=7
//!   `log(x)` identity — i.e., it cannot prove a single closed-form
//!   identity at K=7.
//! - SyGuS synthesis (asking cvc5 to find ANY tree equal to `log(x)`
//!   under the same encoding) does not return within 5 minutes; the
//!   process must be killed externally.
//!
//! Both outcomes match the round-6 §6.5 prediction. The SMT path
//! through cvc5 is closed.

pub use cvc5;

/// Returns a short marker so the library has a callable symbol; useful
/// only to verify the cvc5 link in `cargo check`.
pub fn marker() -> &'static str {
    "cvc5-spike: see tests/k7_ln_spike.rs"
}
