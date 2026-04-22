//! Library face of `trie-analysis` so the tests in `crates/gpu-search/tests`
//! can import the modules without resorting to `include!` hacks.
//!
//! The binary (`src/main.rs`) re-declares these modules as submodules of
//! its own. Keeping both surfaces in sync is trivial because the modules
//! live in their own files — `main.rs` and `lib.rs` only declare them.

pub mod dump_reader;
pub mod exp2;
pub mod exp6;
pub mod trie;
