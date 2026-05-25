//! dReal4 K=7 ln verification spike. See
//! `docs/research/k_minimal_synthesis_strategies.md` §8.2.
//!
//! # Status: ABORTED — host-architecture / upstream-binding blockers
//!
//! Investigated 2026-05-22 on aarch64-linux (Linux 6.17, GH200). The
//! spike never reached the K=7 verification step because every viable
//! path into dReal4 is blocked on this host. Each path was checked in
//! turn:
//!
//! ## (1) Rust crate `dreal4-sys` — does NOT exist on crates.io
//!
//! Round-8 §8.2 of `k_minimal_synthesis_strategies.md` claimed
//! "`dreal4-sys` crate (last published 2023)". This is wrong.
//! The crates.io API responds with `crate "dreal4-sys" does not exist`
//! (request id 3458b625-5c50-a275-8a76-2cb34f7da0ce, 2026-05-22).
//!
//! A search for `q=dreal` returns only unrelated crates: `ode-rs`
//! (Open Dynamics Engine), `azure_mixedreality_*`, and similar
//! substring matches. There is no Rust binding to dReal — neither
//! `dreal4-sys`, `dreal-sys`, `dreal4`, nor `dreal` is published.
//!
//! GitHub repository search for `dreal language:Rust` returns
//! **0 results**. No Rust wrappers exist anywhere indexed.
//!
//! ## (2) System / pre-built dReal4 binary — wrong architecture
//!
//! dReal4's latest release is **4.21.06.2 (June 2021)**. The only
//! Linux artifact in that release is `dreal_4.21.06.2_amd64.deb`,
//! and the binary inside is x86-64:
//!
//! ```text
//! $ file extracted/opt/dreal/4.21.06.2/bin/dreal
//! ELF 64-bit LSB shared object, x86-64, version 1 (SYSV), ...
//! ```
//!
//! The host is aarch64:
//!
//! ```text
//! $ uname -m
//! aarch64
//! ```
//!
//! No qemu-user is installed (no `/usr/bin/qemu-x86_64*`, no
//! `/lib64/ld-linux-x86-64.so.2`), so binfmt emulation isn't an
//! option. Setting one up would compound the foreign-glibc /
//! foreign-libstdc++ problem because the .deb's dependency closure
//! (`coinor-libclp-dev, libbz2-dev, libgmp10, libgmpxx4ldbl,
//! libibex-dev, libnlopt-dev`) would also have to be amd64.
//!
//! ## (3) Build dReal4 from source on aarch64 — IBEX is the blocker
//!
//! dReal4's mandatory dependencies and their nixpkgs status on
//! aarch64-linux:
//!
//! | Dep | Role | nixpkgs aarch64-linux |
//! |-----|------|-----------------------|
//! | IBEX | Interval propagation backend | **NOT PACKAGED** |
//! | NLopt | Local solver | Available |
//! | CoinOR Clp | LP relaxation | Available (via `coinutils`) |
//! | GMP + GMPXX | Arbitrary-precision arithmetic | Available |
//! | Bazel 3.4.1 | Build system | Old version not packaged |
//!
//! `nix search nixpkgs '^ibex$'` returns `no results for the given
//! search term(s)!`. IBEX (the interval-arithmetic library from the
//! IBEX team at LIRMM) is not in nixpkgs at all — only false
//! substring hits like "libexif" come back.
//!
//! Without IBEX, dReal cannot be built at all: IBEX is the
//! interval-propagation kernel, not optional. Building IBEX itself
//! requires Gaol or FILIB++ for the underlying arithmetic, neither
//! of which is in nixpkgs either. Bazel 3.4.1 specifically (dReal's
//! pinned version) is old enough that the current nixpkgs Bazel
//! packages are 6.x/7.x; this would require either patching dReal
//! to use a modern Bazel or building Bazel 3.4.1 by hand.
//!
//! Estimated end-to-end work for this path: package IBEX + Gaol
//! into nixpkgs, build Bazel 3.4.1 or patch dReal to a modern
//! Bazel, fix aarch64-specific issues in dReal's ASM/intrinsics
//! (dReal4 issue #281, closed but unverified for aarch64-linux as
//! distinct from M1 macOS), and resolve dReal's pinned C++17
//! against the GH200's gcc/clang versions. This is several days at
//! minimum, well above the spike's "abort if > 2 hours on
//! environment issues" stop condition.
//!
//! ## (4) Subprocess to an existing system `dreal` — no system install
//!
//! `which dreal dreal4` returns nothing. dReal is not in the
//! ambient PATH on this host and is not in nixpkgs (the
//! `.#cuda` shell does not provide it).
//!
//! # Verdict
//!
//! **Drop.** dReal4 is unusable on this host without multi-day
//! packaging work that is outside the 1-day spike budget. The
//! abort triggers all three of the spike's documented stop
//! conditions simultaneously:
//!
//! - "if `dreal4-sys` isn't on crates.io and shelling out to a
//!   system dReal isn't viable in the time budget, stop" — both
//!   conditions hold
//! - "Spending more than ~2 hours on environment issues = abort"
//!   — the IBEX + Bazel + aarch64 path is hours of packaging work
//!   before any K=7 question can even be asked
//!
//! Round-7 §7.3's verdict "the SMT path through cvc5 is closed"
//! stands; dReal4 was the suggested round-8 alternative, and on
//! this host it is closed by environment, not by mathematics. A
//! future spike on an amd64 Linux host (or with a Nix derivation
//! for IBEX in hand) could revisit; the substantive question
//! "does dReal4 handle the K=7 ln identity in < 60 s?" remains
//! genuinely open and worth answering if the platform changes.
//!
//! # What this rules out for verification-as-a-service
//!
//! The spike spec noted that even if dReal4 cannot synthesize, it
//! could serve as a verifier for SAT-found candidates from
//! `crates/sat-explore`. That role too is closed on this host
//! until either (a) someone ports the verification harness to an
//! amd64 box where the .deb installs cleanly, or (b) dReal's
//! aarch64 packaging story improves upstream. The SAT prototype's
//! correctness checks therefore stay on the existing
//! kernel-faithful egglog oracle, which is sound for the operators
//! it covers but slower than a δ-decidable interval check would be.

/// Returns a short marker so the library has a callable symbol.
pub fn marker() -> &'static str {
    "dreal4-spike: see src/lib.rs module docs — ABORTED, no usable dReal4 path on aarch64"
}
