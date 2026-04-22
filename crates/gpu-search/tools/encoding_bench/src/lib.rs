//! Library half of the encoding-bench crate. Re-exports every module
//! used by both `main.rs` and the integration tests under `tests/`.
//!
//! The top-level `main.rs` declares the same modules with `mod …;`
//! when built as a binary target; both targets reuse the same source
//! files via the `path = "src/..."` attribute implied by the module
//! system. Keeping the module set identical on both sides means unit
//! tests inside each module compile once and the binary consumes the
//! already-compiled artefact.

pub mod bench;
pub mod bitpacked;
pub mod catalan;
pub mod dump_reader;
pub mod lazy;
pub mod shape;
pub mod vec_baseline;
