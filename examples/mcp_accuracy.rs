//! Accuracy of fitted MCP factors against the uncompressed short-range vertex
//! (every singular value kept) and next to the production SVD budget of 800.
//!
//!   cargo run --release --example mcp_accuracy -- dump <g.bin> [<evec.bin> [<phonon.bin>]]
//!   uv run … notebooks/mcp_fit.py fit|apply …                      (see that file)
//!   cargo run --release --example mcp_accuracy -- eval <steps per chain> <factors.bin | table.rmcvtab>…
//!
//! `GRID_N=<n>` in the environment selects the grid (default 8, the coarse
//! grid, where nothing is interpolated; on any other grid the uncompressed
//! vertex is the Wannier-interpolated one). The uncompressed table is cached
//! in `datasets/LiF/`; building it takes 10 min at n = 12 and 20 min at n = 16.
//!
//! `dump` writes g_S(k,q,ν) in eV as little-endian complex f64, `[k][q][ν]`,
//! and with a second path the CBM eigenvector U(k), `[k][orbital]`, that the
//! table contracted it with. A third path gets the phonon eigenvectors with the
//! zero-point amplitude, E_νa(q), `[q][ν][displacement]` (`shared_fit.py`).
//! `eval` prints, per vertex: the relative Frobenius error of g_S over q ≠ 0,
//! the error of the second-order energy E² at Γ, and the ground-state energy
//! E₀ from the sampler (config of `dmc_nsv_convergence.rs`, the Δ_rank gate).
//! `<steps per chain>` = 0 skips the sampler. The factor files must be on the
//! grid of `GRID_N` (`mcp_fit.py apply` writes them). A `.rmcvtab` file is a
//! vertex table of another compression on that grid (an SVD budget, or a tensor
//! rebuilt by `notebooks/tucker.py`), evaluated as it is; a `.rmcfitted` file is
//! a fitted SVD or Tucker form on that grid (`mcp-table`), and a fit of the
//! uncompressed tensor (`mcp_raw.py export`) is put on the grid here, once
//! contracted and once native.
//!
//! Progress goes to stderr: one line per sampler run with the time left, and
//! with `PROGRESS=1` the engine's per-chain bars. Measured on 14 threads at
//! 5e7 steps per chain: 2.5 min per vertex at n = 8, 3 min at n = 12.

use num_complex::Complex64;
use rayon::prelude::*;
use rmc_ab_initio::eph_svd::{DEFAULT_TOL, EphSvd, MAX_RANK};
use rmc_ab_initio::epw::{Crystal, EpmatWp, EpwData, Wigner};
use rmc_ab_initio::factors::{FactorModel, ShortVertex, phonon_eigenvectors};
use rmc_ab_initio::fitted::FittedTable;
use rmc_ab_initio::longrange::quantized_eigenvectors;
use rmc_ab_initio::mcp::{McpTable, RawMcp};
use rmc_ab_initio::model_abinitio::AbInitioModel;
use rmc_ab_initio::reconstruct::interpolate_d_polar;
use rmc_ab_initio::vertex_table::{
    DEFAULT_MAX_BYTES, DEFAULT_PHFREQ_CUTOFF_EV, TablePrecision, VertexTable,
};
use rmc_diagmc::{DiagConfig, Model};
use std::path::PathBuf;
use std::sync::Arc;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Grid points per axis, from the environment variable `GRID_N` (default 8,
/// the coarse grid, where nothing is interpolated).
fn grid_n() -> usize {
    std::env::var("GRID_N").map_or(8, |n| n.parse().expect("GRID_N must be an integer"))
}

fn lif(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("datasets/LiF").join(rel)
}

/// The table of the uncompressed tensor and, if asked, the production one.
/// Both are cached in `datasets/LiF/` (the uncompressed build takes minutes).
fn tables(production: bool) -> Result<(Arc<VertexTable>, Option<Arc<VertexTable>>)> {
    let cached = |name: &str, svd: &dyn Fn(&EpmatWp) -> EphSvd| -> Result<Arc<VertexTable>> {
        let path = lif(&format!("mcp-accuracy-n{}-{name}-f32.rmcvtab", grid_n()));
        if path.exists() {
            return Ok(Arc::new(VertexTable::load(path)?));
        }
        let epw = EpwData::read(lif("epwdata.fmt"))?;
        let crystal = Crystal::read(lif("crystal.fmt"))?;
        let wigner = Wigner::read(lif("wigner.fmt"))?;
        let epmat =
            EpmatWp::read(lif("out/LiF.epmatwp"), epw.nbnd, epw.nrr_k, epw.nmodes, epw.nrr_g)?;
        let table = VertexTable::build(
            &epw,
            &crystal,
            &wigner,
            &svd(&epmat),
            grid_n(),
            DEFAULT_PHFREQ_CUTOFF_EV,
            TablePrecision::F32,
            DEFAULT_MAX_BYTES,
        )?;
        table.save(path)?;
        Ok(Arc::new(table))
    };
    // Cap = nrr_k keeps every singular value above DEFAULT_TOL (`rank_error.rs`).
    let full = cached("full", &|epmat| EphSvd::compress(epmat, DEFAULT_TOL, epmat.nrr_k))?;
    let svd800 = if production {
        Some(cached("r800", &|epmat| {
            EphSvd::compress(epmat, DEFAULT_TOL, MAX_RANK).truncate_global(800)
        })?)
    } else {
        None
    };
    Ok((full, svd800))
}

/// g_S on the whole grid, `[k][q][ν]`.
fn short_all(
    table: &VertexTable,
    short: impl Fn(usize, usize, usize) -> Complex64 + Sync,
) -> Vec<Complex64> {
    let (len, nm) = (table.len(), table.nmodes);
    (0..len * len * nm)
        .into_par_iter()
        .map(|i| short(i / (len * nm), i / nm % len, i % nm))
        .collect()
}

/// E² at Γ (`vertex_table::e2`) for any full vertex g(Γ, q, ν).
fn e2(table: &VertexTable, vertex: impl Fn(usize, usize) -> Complex64) -> f64 {
    let eps0 = table.electron_ev[0];
    let mut sum = 0.0;
    for q in 1..table.len() {
        for nu in 0..table.nmodes {
            sum += vertex(q, nu).norm_sqr()
                / (eps0 - table.electron_ev[table.neg(q)] - table.phonon_ev[q * table.nmodes + nu]);
        }
    }
    sum / table.len() as f64
}

fn main() -> Result<()> {
    rmc_diagmc::SHOW_PROGRESS
        .store(std::env::var_os("PROGRESS").is_some(), std::sync::atomic::Ordering::Relaxed);
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: mcp_accuracy dump <g.bin> [<evec.bin> [<phonon.bin>]] | eval <steps per chain> <factors.bin | table.rmcvtab>...";
    match args.first().map(String::as_str) {
        Some("dump") => {
            let (full, _) = tables(false)?;
            let g = short_all(&full, |k, q, nu| full.short_indices(k, q, nu));
            let bytes = |z: &[Complex64]| -> Vec<u8> {
                z.iter().flat_map(|z| [z.re.to_le_bytes(), z.im.to_le_bytes()]).flatten().collect()
            };
            std::fs::write(args.get(1).ok_or(usage)?, bytes(&g))?;
            if let Some(path) = args.get(2) {
                std::fs::write(path, bytes(&full.cbm_evec))?;
            }
            if let Some(path) = args.get(3) {
                let epw = EpwData::read(lif("epwdata.fmt"))?;
                let crystal = Crystal::read(lif("crystal.fmt"))?;
                let wigner = Wigner::read(lif("wigner.fmt"))?;
                let evec: Vec<Complex64> = (0..full.len())
                    .into_par_iter()
                    .flat_map_iter(|q| {
                        let phonons = interpolate_d_polar(&epw, &crystal, &wigner, full.point(q));
                        quantized_eigenvectors(&crystal, &phonons, full.phfreq_cutoff_ev)
                    })
                    .collect();
                std::fs::write(path, bytes(&evec))?;
            }
            println!(
                "wrote g_S on the {}^3 grid, {} branches, {} values",
                grid_n(),
                full.nmodes,
                g.len()
            );
        }
        Some("eval") => {
            let max_steps: u64 = args.get(1).ok_or(usage)?.parse()?;
            eprintln!("loading the tables and the reference vertex (about 1 min)");
            let (full, svd800) = tables(true)?;
            let svd800 = svd800.unwrap();
            let (len, nm) = (full.len(), full.nmodes);
            let reference = short_all(&full, |k, q, nu| full.short_indices(k, q, nu));
            // Relative Frobenius error over q ≠ 0 (Γ is never sampled).
            let frobenius = |g: &[Complex64]| {
                let used = |i: &usize| !(i / nm).is_multiple_of(len);
                let err: f64 =
                    (0..g.len()).filter(used).map(|i| (g[i] - reference[i]).norm_sqr()).sum();
                let norm: f64 = (0..g.len()).filter(used).map(|i| reference[i].norm_sqr()).sum();
                (err / norm).sqrt()
            };
            let e2_ref = e2(&full, |q, nu| full.full_indices(0, q, nu));
            // Sampler runs: uncompressed, SVD 800, one per factor file.
            let (runs, started) = (args.len() as u64, std::time::Instant::now());
            let done = std::cell::Cell::new(0);
            let energy = |name: &str, model: Arc<dyn Model>| -> Result<Option<(f64, f64)>> {
                if max_steps == 0 {
                    return Ok(None);
                }
                let (i, mins) = (done.replace(done.get() + 1), started.elapsed().as_secs() / 60);
                let left = (started.elapsed().as_secs() * (runs - i))
                    .checked_div(i)
                    .map_or("unknown until the first run ends".into(), |secs| {
                        format!("about {} min", secs / 60 + 1)
                    });
                eprintln!("run {}/{runs} ({name}) after {mins} min, time left: {left}", i + 1);
                // `dmc_nsv_convergence.rs`, with one chain per thread.
                let cfg = DiagConfig {
                    max_tau: 60.0,
                    tau_fit: 30.0,
                    fixed_tau: true,
                    max_order: 500,
                    chains: 0,
                    max_steps,
                    warmup_steps: 100_000,
                    ..DiagConfig::default()
                };
                let report = rmc_diagmc::run(model, cfg)?;
                Ok(Some((report.e0_thermo.mean, report.e0_thermo.stderr)))
            };

            println!(
                "vertex        bytes/point  frobenius  dE2[meV]  E0[eV]              dE0[meV]"
            );
            let mut e0_ref = None;
            let mut row = |name: &str, bytes: usize, frob: f64, e2: f64, e0: Option<(f64, f64)>| {
                let e0_text = match (e0, e0_ref) {
                    (None, _) => String::new(),
                    (Some((mean, err)), None) => {
                        e0_ref = Some((mean, err));
                        format!("{mean:+.5} ± {err:.5}")
                    }
                    (Some((mean, err)), Some((ref_mean, ref_err))) => format!(
                        "{mean:+.5} ± {err:.5}  {:+.2} ± {:.2}",
                        (mean - ref_mean) * 1e3,
                        err.hypot(ref_err) * 1e3
                    ),
                };
                println!(
                    "{name:<12}  {bytes:>11}  {frob:.3e}  {:>+8.2}  {e0_text}",
                    (e2 - e2_ref) * 1e3
                );
            };
            let svd_bytes = |table: &VertexTable| table.s.len() * (1 + nm) * 8;
            row(
                "uncompressed",
                svd_bytes(&full),
                0.0,
                e2_ref,
                energy("uncompressed", Arc::new(AbInitioModel::new(full.clone())))?,
            );
            row(
                "svd 800",
                svd_bytes(&svd800),
                frobenius(&short_all(&full, |k, q, nu| svd800.short_indices(k, q, nu))),
                e2(&svd800, |q, nu| svd800.full_indices(0, q, nu)),
                energy("svd 800", Arc::new(AbInitioModel::new(svd800.clone())))?,
            );
            for path in &args[2..] {
                if path.ends_with(".rmcvtab") {
                    let table = Arc::new(VertexTable::load(path)?);
                    if (table.grid_n, table.nmodes) != (full.grid_n, nm) {
                        return Err(format!("{path} is not on the {}^3 grid", full.grid_n).into());
                    }
                    println!("{path}:");
                    row(
                        &format!("table {}", table.s.len()),
                        svd_bytes(&table),
                        frobenius(&short_all(&full, |k, q, nu| table.short_indices(k, q, nu))),
                        e2(&table, |q, nu| table.full_indices(0, q, nu)),
                        energy(path, Arc::new(AbInitioModel::new(table)))?,
                    );
                    continue;
                }
                let evec = || -> Result<Vec<Complex64>> {
                    let epw = EpwData::read(lif("epwdata.fmt"))?;
                    let crystal = Crystal::read(lif("crystal.fmt"))?;
                    let wigner = Wigner::read(lif("wigner.fmt"))?;
                    Ok(phonon_eigenvectors(&epw, &crystal, &wigner, &full)?)
                };
                // Boxed: only the values matter here, not the speed.
                let kernels: Vec<(String, Box<dyn ShortVertex>)> = if RawMcp::is_file(path) {
                    let fit = RawMcp::load(path)?;
                    let (rank, evec) = (fit.electron.rank, evec()?);
                    vec![
                        (format!("raw mcp {rank}"), Box::new(fit.table(&full, &evec))),
                        ("  native".into(), Box::new(fit.native(&full, evec))),
                    ]
                } else if path.ends_with(".rmcfitted") {
                    match FittedTable::load(path, &full, evec()?)? {
                        FittedTable::Svd(s) => vec![(format!("fit svd {}", s.rank), Box::new(s))],
                        FittedTable::Tucker(t) => {
                            vec![(format!("fit tuck {}", t.rank_p), Box::new(t))]
                        }
                    }
                } else {
                    let mcp = McpTable::load(path, grid_n(), nm)?;
                    vec![(format!("mcp {}", mcp.rank), Box::new(mcp))]
                };
                for (name, kernel) in kernels {
                    let bytes = kernel.bytes() / len;
                    let model =
                        Arc::new(FactorModel::new(AbInitioModel::new(full.clone()), kernel));
                    row(
                        &name,
                        bytes,
                        frobenius(&short_all(&full, |k, q, nu| {
                            model.short.short(&full, k, full.wrap_add(k, q), q, nu)
                        })),
                        e2(&full, |q, nu| model.vertex_index(0, q, nu)),
                        energy(path, model)?,
                    );
                }
            }
        }
        _ => return Err(usage.into()),
    }
    Ok(())
}
