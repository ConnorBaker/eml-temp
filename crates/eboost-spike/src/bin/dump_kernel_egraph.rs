//! Dump the kernel e-graph for a single candidate s-expression.
//!
//! Reads a kernel-or-search vocabulary s-expression from stdin, runs
//! the kernel-faithful (and optionally kernel-approximate) rules,
//! and writes the saturated e-graph to a JSON file in the format
//! consumed by e-boost's `extraction_tool` binary.
//!
//! Usage:
//!
//! ```ignore
//! echo '(EML (One) (EML (EML (One) (Var 0)) (One)))' \
//!     | dump_kernel_egraph \
//!         --basis eml \
//!         --out /tmp/ln_var0_k7.json \
//!         --search-syntax \
//!         --approximate
//! ```
//!
//! Exit code is 0 on success. The chosen-by-egglog extraction is
//! printed to stdout (useful as the baseline for the comparison
//! binary).

use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Result, anyhow};
use eboost_spike::{dump_and_extract, search_to_kernel};
use expr_dag::kernel_syntax::KernelBasis;

#[derive(Debug)]
struct Args {
    basis: KernelBasis,
    out: PathBuf,
    approximate: bool,
    search_syntax: bool,
}

fn parse_args() -> Result<Args> {
    let mut basis: Option<String> = None;
    let mut out: Option<PathBuf> = None;
    let mut approximate = false;
    let mut search_syntax = false;

    let mut argv = std::env::args().skip(1);
    while let Some(flag) = argv.next() {
        match flag.as_str() {
            "--basis" => {
                basis = Some(
                    argv.next()
                        .ok_or_else(|| anyhow!("--basis requires a value (eml | tt)"))?,
                );
            }
            "--out" => {
                out = Some(PathBuf::from(
                    argv.next()
                        .ok_or_else(|| anyhow!("--out requires a path"))?,
                ));
            }
            "--approximate" => approximate = true,
            "--search-syntax" => search_syntax = true,
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other => return Err(anyhow!("unknown flag: {other}")),
        }
    }

    let basis_name = basis.ok_or_else(|| anyhow!("missing --basis"))?;
    let basis = KernelBasis::from_sexp_tag(&basis_name.to_uppercase())
        .or_else(|| match basis_name.to_lowercase().as_str() {
            "eml" => KernelBasis::from_sexp_tag("EML"),
            "tt" => KernelBasis::from_sexp_tag("T"),
            _ => None,
        })
        .ok_or_else(|| anyhow!("unknown basis: {basis_name}"))?;
    let out = out.ok_or_else(|| anyhow!("missing --out"))?;

    Ok(Args {
        basis,
        out,
        approximate,
        search_syntax,
    })
}

fn print_help() {
    eprintln!(
        "Usage: dump_kernel_egraph --basis <eml|tt> --out <path> \
         [--search-syntax] [--approximate] < expr.sexp"
    );
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e:#}");
            print_help();
            return ExitCode::from(2);
        }
    };

    let mut buf = String::new();
    if let Err(e) = std::io::stdin().read_to_string(&mut buf) {
        eprintln!("error: read stdin: {e}");
        return ExitCode::from(2);
    }
    let raw = buf.trim();
    if raw.is_empty() {
        eprintln!("error: empty stdin");
        return ExitCode::from(2);
    }

    let kernel_sexp = if args.search_syntax {
        match search_to_kernel(raw, args.basis) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: search-to-kernel: {e}");
                return ExitCode::from(2);
            }
        }
    } else {
        raw.to_string()
    };

    match dump_and_extract(args.basis, &kernel_sexp, &args.out, args.approximate) {
        Ok((extracted, _egraph)) => {
            println!("{extracted}");
            eprintln!("dumped saturated e-graph to {}", args.out.display());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: dumping e-graph to {}: {e}", args.out.display());
            ExitCode::from(1)
        }
    }
}
