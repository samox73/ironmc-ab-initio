//! Time `VertexTable::load` on a real table (bench-compare preset `load`).
//! A relative path resolves against `$IRONMC_DATA_ROOT` when that is set,
//! because bench-compare runs from a worktree that has no datasets.
//!
//!   cargo run --release --example table_load -- datasets/LiF/table-n40-r800-f32.rmcvtab

use rmc_ab_initio::vertex_table::VertexTable;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arg = std::env::args().nth(1).ok_or("usage: table_load <table.rmcvtab>")?;
    let path = PathBuf::from(std::env::var("IRONMC_DATA_ROOT").unwrap_or_default()).join(arg);
    let gib = std::fs::metadata(&path)?.len() as f64 / 1024_f64.powi(3);
    let start = Instant::now();
    let table = VertexTable::load(&path)?;
    let secs = start.elapsed().as_secs_f64();
    println!("grid_n {}, {gib:.2} GiB, {:.2} GiB/s", table.grid_n, gib / secs);
    println!("load_secs: {secs:.4}");
    Ok(())
}
