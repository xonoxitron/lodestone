//! `lodestone` CLI & autonomous pod daemon binary entry point.
//!
//! Explicitly honors `PodBudget::tokio_worker_threads` (`2` on 2GB/4GB pods, `4` on 8GB pods)
//! by pre-parsing CLI pod profile/config flags BEFORE constructing the Tokio runtime (`#268 #11`).

#![forbid(unsafe_code)]

use std::process::ExitCode;

use clap::Parser as _;
use lodestone_app::cli::{resolve_worker_threads_for_cli, run_parsed, Cli};

fn main() -> ExitCode {
    let cli = Cli::parse();
    let worker_threads = resolve_worker_threads_for_cli(&cli).max(1);
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(worker_threads)
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("lodestone error: failed to initialize Tokio runtime: {err}");
            return ExitCode::FAILURE;
        }
    };
    match runtime.block_on(run_parsed(cli)) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("lodestone error: {err:#}");
            ExitCode::FAILURE
        }
    }
}
