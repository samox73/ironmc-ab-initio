//! Memory and step rate of MCP factor tables of a given rank against the SVD
//! tables of a real table (plan `mcp-compare`, `performance` note).
//!
//! There is no MCP fit of LiF yet, so the MCP factors are synthetic
//! (`McpTable::synthetic`) on top of the real long-range vertex, and both arms
//! of the step-rate comparison run the same trajectory:
//!   arm `mcp`  — vertex = MCP + long-range;
//!   arm `both` — the same value, and the real SVD dot product at the same
//!                (k, q, ν) is computed and discarded.
//! Their step times differ by the SVD evaluations alone, which gives the SVD
//! cost per evaluation in the engine. A third arm, `real`, is the unchanged
//! engine on the real table. The synthetic trajectory is not the real one
//! (its step is cheaper outside the vertex), so the gain is not
//! rate(mcp)/rate(both) but is predicted for the real trajectory:
//!   T_new = T_real − e_real · (t_svd − t_mcp),
//! with T the step time, e the vertex evaluations per step, and t_mcp taken
//! as t_svd times the cost ratio of the two kernels at random points.
//!
//!   cargo run --release --example mcp_bench -- <table.rmcvtab> <rank> [chains=1] [steps per chain=1000000] [reps=5]
//!
//! Environment: AMP=<eV> sets the root-mean-square of the synthetic short-range
//! vertex (default: that of the real table). DROP_SVD=1 frees the SVD tables
//! and runs the `mcp` arm only, so the printed VmRSS is the MCP memory.

use nalgebra::Vector3;
use num_complex::Complex64;
use rand::{Rng, RngExt, SeedableRng};
use rmc_ab_initio::mcp::{McpModel, McpTable};
use rmc_ab_initio::model_abinitio::AbInitioModel;
use rmc_ab_initio::vertex_table::{Tab, TablePrecision, VertexTable};
use rmc_diagmc::{DiagConfig, Model};
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

const MCP: u8 = 0;
const BOTH: u8 = 1;
const REAL: u8 = 2;

/// All three arms go through this wrapper, so they share its overhead.
struct Arms {
    model: McpModel,
    arm: AtomicU8,
    /// Counting is off in the timed runs: a shared counter would cost the
    /// chains a contended cache line.
    count: AtomicBool,
    evaluations: AtomicU64,
}

impl Model for Arms {
    fn n_branches(&self) -> usize {
        self.model.n_branches()
    }
    fn electron_energy(&self, k: Vector3<f64>) -> f64 {
        self.model.electron_energy(k)
    }
    fn phonon_energy(&self, q: Vector3<f64>, nu: usize) -> f64 {
        self.model.phonon_energy(q, nu)
    }
    fn vertex(&self, k: Vector3<f64>, q: Vector3<f64>, nu: usize) -> Complex64 {
        let table = &self.model.base.table;
        let k = table.index_of(k).expect("k off grid");
        let q = table.index_of(q).expect("q off grid");
        if self.count.load(Relaxed) {
            self.evaluations.fetch_add(1, Relaxed);
        }
        match self.arm.load(Relaxed) {
            REAL => self.model.base.vertex_index(k, q, nu),
            arm => {
                if arm == BOTH {
                    black_box(table.short_indices(k, q, nu));
                }
                self.model.vertex_index(k, q, nu)
            }
        }
    }
    fn propose_phonon(&self, rng: &mut dyn Rng) -> (Vector3<f64>, usize, f64) {
        self.model.propose_phonon(rng)
    }
    fn propose_phonon_pdf(&self, q: Vector3<f64>, nu: usize) -> f64 {
        self.model.propose_phonon_pdf(q, nu)
    }
    fn log_momentum_measure(&self) -> f64 {
        self.model.log_momentum_measure()
    }
    fn phonon_frequency_cutoff(&self) -> f64 {
        self.model.phonon_frequency_cutoff()
    }
    fn arc_weight_estimate(&self, q: Vector3<f64>, nu: usize) -> Option<f64> {
        if self.arm.load(Relaxed) == REAL {
            self.model.base.arc_weight_estimate(q, nu)
        } else {
            self.model.arc_weight_estimate(q, nu)
        }
    }
}

fn mean_and_stderr(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (mean, (var / n).sqrt())
}

fn rss_gib() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kb = status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .and_then(|rest| rest.split_whitespace().next()?.parse::<f64>().ok());
    kb.unwrap_or(f64::NAN) / 1024.0 / 1024.0
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: mcp_bench <table.rmcvtab> <rank> [chains] [steps] [reps]";
    let path = args.next().ok_or(usage)?;
    let rank: usize = args.next().ok_or(usage)?.parse()?;
    let chains: u64 = args.next().map_or(Ok(1), |value| value.parse())?;
    let max_steps: u64 = args.next().map_or(Ok(1_000_000), |value| value.parse())?;
    let reps: usize = args.next().map_or(Ok(5), |value| value.parse())?;
    let drop_svd = std::env::var("DROP_SVD").as_deref() == Ok("1");
    // The bars only clutter the few lines printed here.
    rmc_diagmc::SHOW_PROGRESS.store(false, Relaxed);

    let path = PathBuf::from(std::env::var("IRONMC_DATA_ROOT").unwrap_or_default()).join(path);
    let mut table = VertexTable::load(path)?;
    let (len, nm) = (table.len(), table.nmodes);

    // Evaluation points for the microbenchmark and the amplitude, drawn up
    // front so the timed loops contain no RNG.
    let mut rng = rand::rngs::StdRng::seed_from_u64(1);
    let points: Vec<(u32, u32, u32)> = (0..2_000_000)
        .map(|_| {
            (
                rng.random_range(0..len) as u32,
                rng.random_range(1..len) as u32,
                rng.random_range(0..nm) as u32,
            )
        })
        .collect();
    let real_rms = (points[..100_000]
        .iter()
        .map(|&(k, q, nu)| table.short_indices(k as usize, q as usize, nu as usize).norm_sqr())
        .sum::<f64>()
        / 100_000.0)
        .sqrt();
    let amp = std::env::var("AMP").map_or(Ok(real_rms), |value| value.parse())?;
    println!("short-range vertex rms: real {real_rms:.4e} eV, synthetic {amp:.4e} eV");

    // --- memory ---
    let complex_bytes = match table.precision() {
        TablePrecision::F32 => 8,
        TablePrecision::F64 => 16,
    };
    let svd_bytes = table.s.len() * len * (1 + nm) * complex_bytes;
    let mcp = McpTable::synthetic(table.grid_n, nm, rank, amp);
    let gib = |bytes: usize| bytes as f64 / 2_f64.powi(30);
    println!(
        "svd tables: {} components, {} bytes/point, {:.3} GiB",
        table.s.len(),
        svd_bytes / len,
        gib(svd_bytes)
    );
    println!(
        "mcp tables: rank {rank}, {} bytes/point, {:.3} GiB, ratio {:.1}",
        mcp.bytes() / len,
        gib(mcp.bytes()),
        svd_bytes as f64 / mcp.bytes() as f64
    );

    // --- cost of one evaluation at random (k, q, ν) ---
    let mut kernel_ratio = f64::NAN; // t_mcp / t_svd
    if !drop_svd {
        let time = |f: &dyn Fn(usize, usize, usize) -> Complex64| {
            let start = Instant::now();
            let mut sum = Complex64::new(0.0, 0.0);
            for &(k, q, nu) in &points {
                sum += f(k as usize, q as usize, nu as usize);
            }
            black_box(sum);
            start.elapsed().as_secs_f64() * 1e9 / points.len() as f64
        };
        let svd_ns = time(&|k, q, nu| table.short_indices(k, q, nu));
        let mcp_ns = time(&|k, q, nu| mcp.short(k, table.wrap_add(k, q), q, nu));
        kernel_ratio = mcp_ns / svd_ns;
        println!(
            "ns per short-range evaluation at random points: svd {svd_ns:.1}, mcp {mcp_ns:.1}, ratio {:.1}",
            svd_ns / mcp_ns
        );
    } else {
        // `short_indices` now returns 0; the long-range data stays.
        table.wtab = Tab::F32(vec![]);
        table.vtab = Tab::F32(vec![]);
        table.s.clear();
        table.pair_offsets.iter_mut().for_each(|offset| *offset = 0);
    }
    drop(points);

    let model = Arc::new(Arms {
        model: McpModel::new(AbInitioModel::new(Arc::new(table)), mcp),
        arm: AtomicU8::new(MCP),
        count: AtomicBool::new(false),
        evaluations: AtomicU64::new(0),
    });
    // examples/mc_bench.rs, i.e. calcs/e0-fit/tau240/*/config.yaml except chains and step counts.
    let config = |seed: u64, max_steps: u64| DiagConfig {
        mu: 0.0,
        max_tau: 240.0,
        max_order: 256,
        tau_fit: 120.0,
        seed,
        chains,
        max_steps,
        warmup_steps: 100_000,
        fixed_tau: true,
        ..DiagConfig::default()
    };
    // One leg: (mean order, seconds per step of one chain).
    let run =
        |seed: u64, arm: u8, max_steps: u64| -> Result<(f64, f64), Box<dyn std::error::Error>> {
            let steps = (chains * (100_000 + max_steps)) as f64;
            model.arm.store(arm, Relaxed);
            let start = Instant::now();
            let report =
                rmc_diagmc::run_leg(model.clone(), config(seed, max_steps), 0, None, None)?.report;
            Ok((report.mean_order.mean, start.elapsed().as_secs_f64() * chains as f64 / steps))
        };
    // Untimed leg with the counter on: (mean order, vertex evaluations per step).
    // At most 10⁶ steps per chain: the shared counter is a contended cache line
    // and slows the leg down with many chains.
    let diagnose = |arm: u8| -> Result<f64, Box<dyn std::error::Error>> {
        let max_steps = max_steps.min(1_000_000);
        model.evaluations.store(0, Relaxed);
        model.count.store(true, Relaxed);
        let (order, _) = run(8, arm, max_steps)?;
        model.count.store(false, Relaxed);
        let evaluations =
            model.evaluations.load(Relaxed) as f64 / (chains * (100_000 + max_steps)) as f64;
        let name = if arm == REAL { "real table" } else { "synthetic " };
        println!("{name}: mean order {order:.2}, vertex evaluations per step {evaluations:.3}");
        Ok(evaluations)
    };
    let e_real = if drop_svd { f64::NAN } else { diagnose(REAL)? };
    let e_synthetic = diagnose(MCP)?;

    // --- step time, arms alternating ---
    let arms: &[u8] = if drop_svd { &[MCP] } else { &[REAL, MCP, BOTH] };
    let mut times = [vec![], vec![], vec![]];
    for rep in 0..reps as u64 {
        let mut orders = [f64::NAN; 3];
        for &arm in arms {
            let (order, time) = run(8 + rep, arm, max_steps)?;
            orders[arm as usize] = order;
            times[arm as usize].push(time);
        }
        assert!(
            drop_svd || (orders[0] - orders[1]).abs() <= 1e-9 * orders[0].abs(),
            "arms mcp and both ran different trajectories: mean order {} vs {}",
            orders[0],
            orders[1]
        );
    }
    println!("{chains} chains, {reps} reps; steps/sec is the total over chains");
    let mut step_time = [f64::NAN; 3];
    for &arm in arms {
        let rates: Vec<f64> = times[arm as usize].iter().map(|t| chains as f64 / t).collect();
        let (mean, err) = mean_and_stderr(&rates);
        step_time[arm as usize] = mean_and_stderr(&times[arm as usize]).0;
        println!("steps/sec {}: {mean:.0} +- {err:.0}", ["mcp ", "both", "real"][arm as usize]);
    }
    if !drop_svd {
        let t_svd = (step_time[BOTH as usize] - step_time[MCP as usize]) / e_synthetic;
        let t_mcp = t_svd * kernel_ratio;
        let t_real = step_time[REAL as usize];
        let t_new = t_real - e_real * (t_svd - t_mcp);
        println!(
            "per evaluation in the engine: svd {:.0} ns (measured), mcp {:.0} ns (svd times the kernel ratio)",
            t_svd * 1e9,
            t_mcp * 1e9
        );
        println!(
            "real table: step {:.0} ns, of which svd evaluations {:.1}%",
            t_real * 1e9,
            100.0 * e_real * t_svd / t_real
        );
        println!(
            "predicted gain of rank {rank} on the real trajectory: {:.3} (bound for a free vertex: {:.3})",
            t_real / t_new,
            t_real / (t_real - e_real * t_svd)
        );
    }
    println!("VmRSS at exit: {:.2} GiB", rss_gib());
    Ok(())
}
