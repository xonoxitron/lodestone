//! `lodestone` CLI & autonomous pod daemon binary entry point.

#![forbid(unsafe_code)]

use std::process::ExitCode;

#[tokio::main]
async fn main() -> ExitCode {
    match lodestone_app::cli::run_from_env().await {
        Ok(code) => code,
        Err(err) => {
            eprintln!("lodestone error: {err:#}");
            ExitCode::FAILURE
        }
    }
}
