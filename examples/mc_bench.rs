//! Step rate of the CPU (slotmap) engine on a real table, with the production
//! τ = 240 config and a fixed amount of work (bench-compare preset `mc`).
//! A relative table path resolves against `$IRONMC_DATA_ROOT` when that is
//! set. The rate counts the warmup steps: they are the same work.
//!
//!   cargo run --release --example mc_bench -- <table.rmcvtab> [chains=1] [steps per chain=1000000]

use rmc_ab_initio::model_abinitio::AbInitioModel;
use rmc_ab_initio::vertex_table::VertexTable;
use rmc_diagmc::DiagConfig;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let table = args.next().ok_or("usage: mc_bench <table.rmcvtab> [chains] [steps]")?;
    let chains: u64 = args.next().map_or(Ok(1), |value| value.parse())?;
    let max_steps: u64 = args.next().map_or(Ok(1_000_000), |value| value.parse())?;
    // The bars only clutter the few lines printed here.
    rmc_diagmc::SHOW_PROGRESS.store(false, std::sync::atomic::Ordering::Relaxed);
    let path = PathBuf::from(std::env::var("IRONMC_DATA_ROOT").unwrap_or_default()).join(table);
    let model = Arc::new(AbInitioModel::new(Arc::new(VertexTable::load(path)?)));
    // calcs/e0-fit/tau240/*/config.yaml, except chains and the step counts.
    let config = DiagConfig {
        mu: 0.0,
        max_tau: 240.0,
        max_order: 256,
        tau_fit: 120.0,
        seed: 8,
        chains,
        max_steps,
        warmup_steps: 100_000,
        fixed_tau: true,
        ..DiagConfig::default()
    };
    let steps = chains * (config.warmup_steps + max_steps);
    let start = Instant::now();
    let report = rmc_diagmc::run_leg(model, config, 0, None, None)?.report;
    let secs = start.elapsed().as_secs_f64();
    // The step cost grows with the order, so runs compare only at equal order.
    println!("mean order {:.1}, {secs:.1} s", report.mean_order.mean);
    println!("steps/sec: {:.1}", steps as f64 / secs);
    Ok(())
}
