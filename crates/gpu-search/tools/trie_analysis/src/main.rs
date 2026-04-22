//! `trie-analysis` — offline analyzer for the K=17 frontier witness
//! dump emitted by `crates/gpu-search/tests/dump_k17_frontier.rs`.
//!
//! Two experiments, both described in
//! `docs/research/witness_arena_streaming.md` §7:
//!
//! - `exp2` — trie node count vs flat arena (Candidate B sizing).
//! - `exp6` — subtree-sharing density (covers interior-node claim).
//! - `all`  — runs exp2 and exp6 in sequence, emitting a single report
//!   in the format the document wants.
//!
//! The tool is read-only: it never mutates the dump directory and never
//! calls into the GPU. Its only external state is stdout.
//!
//! Example:
//!
//! ```shell
//! cargo run --release -p trie-analysis -- all
//! cargo run --release -p trie-analysis -- exp2 --ks 11,13
//! cargo run --release -p trie-analysis -- exp6 --ks 13,15 --dump-dir /tmp/eml_k17_dump
//! ```

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use trie_analysis::{dump_reader, exp2, exp6};

/// Default list of Ks for Exp 2 (matches §7 Exp 2 + the K=17 extension).
const DEFAULT_EXP2_KS: &[u32] = &[11, 13, 17];

/// Default list of Ks for Exp 6 (matches §7 Exp 6 + the K=17 extension).
const DEFAULT_EXP6_KS: &[u32] = &[13, 15, 17];

#[derive(Parser)]
#[command(
    name = "trie-analysis",
    about = "Witness-arena trie analysis (witness_arena Exp 2 + Exp 6)"
)]
struct Cli {
    /// Dump directory containing `arena_kNN_strideMM.bin` artifacts.
    #[arg(long, default_value_os_t = dump_reader::default_dump_dir())]
    dump_dir: PathBuf,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Exp 2 — trie node count vs flat arena.
    Exp2 {
        /// Comma-separated list of Ks to report (must be odd; layers
        /// from 1 up to max(Ks) are walked cumulatively).
        #[arg(long, value_parser = parse_ks, default_value = "11,13,17")]
        ks: Vec<u32>,
    },
    /// Exp 6 — subtree-sharing density.
    Exp6 {
        #[arg(long, value_parser = parse_ks, default_value = "13,15,17")]
        ks: Vec<u32>,
    },
    /// Runs Exp 2 then Exp 6 with their default K lists.
    All,
}

fn parse_ks(s: &str) -> Result<Vec<u32>, String> {
    let mut v: Vec<u32> = s
        .split(',')
        .map(|t| t.trim().parse::<u32>().map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    v.sort();
    v.dedup();
    if v.is_empty() {
        return Err("--ks list is empty".to_string());
    }
    for &k in &v {
        if k == 0 || k % 2 == 0 {
            return Err(format!("K={k} is not a valid odd layer index"));
        }
    }
    Ok(v)
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if !cli.dump_dir.is_dir() {
        anyhow::bail!(
            "dump dir {} does not exist or is not a directory",
            cli.dump_dir.display()
        );
    }

    match &cli.cmd {
        Cmd::Exp2 { ks } => {
            let rows = exp2::analyze(&cli.dump_dir, ks).context("exp2 analyze")?;
            exp2::print_report(&rows);
        }
        Cmd::Exp6 { ks } => {
            let rows = exp6::analyze(&cli.dump_dir, ks).context("exp6 analyze")?;
            exp6::print_report(&rows);
        }
        Cmd::All => {
            let exp2_rows =
                exp2::analyze(&cli.dump_dir, DEFAULT_EXP2_KS).context("exp2 analyze")?;
            exp2::print_report(&exp2_rows);
            println!();
            let exp6_rows =
                exp6::analyze(&cli.dump_dir, DEFAULT_EXP6_KS).context("exp6 analyze")?;
            exp6::print_report(&exp6_rows);
        }
    }

    Ok(())
}
