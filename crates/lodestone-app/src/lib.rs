//! `lodestone-app` — Single-Binary Autonomous Bug Bounty & CVD Daemon, Cgroup Watchdog,
//! CausalDeltaRouter, Interactive Pure-Rust TUI, Embedded Axum+SSE Dashboard, 19-Tool Stdio
//! MCP Server, Zero-Network Demo, Pod Benchmarks, and `lodestone` CLI.

#![forbid(unsafe_code)]

pub mod cli;
pub mod config;
pub mod control_plane;
pub mod daemon;
pub mod demo;
pub mod mcp;
pub mod tui;
pub mod ui;
pub mod watchdog;
