//! Short-range vertex evaluations per second of every algorithm in
//! `factors.rs`, `mcp.rs` and `vertex_table.rs`, without the sampler.
//!
//!   cargo run --release --example kernel_bench -- time <grid> <threads,…> <kernel>…
//!   cargo run --release --example kernel_bench -- check <table.rmcvtab> <factors.rmctuck | svd>…
//!
//! `time` fills tables of the right size with random numbers (the time of an
//! evaluation does not depend on the values) and evaluates at pseudo-random
//! (k, q, ν), so on a production grid every row comes from main memory. Per
//! kernel: bytes per grid point, table size, and per thread count the
//! evaluations per second of all threads and the ns per evaluation of one.
//! Kernels, with LiF's 4 orbitals and 6 branches:
//!   svd:<budget>  svd-native:<budget>  tucker:<r_p>  tucker-native:<r_e>:<r_p>
//!   mcp:<rank>    mcp-native:<rank>    shared:<rank>
//!   svd-demand:<budget>  slice-demand:<rank per slice>  tucker-demand:<r_e>:<r_p>
//!   mcp-demand:<rank>   the Fourier sums in every evaluation, no tables; the size
//!     is that of the factors, per grid point it means nothing
//!   wannier-native   the uncompressed lattice sum (reads datasets/LiF/wigner.fmt)
//! `tucker:512` is the uncompressed vertex, precontracted. SECONDS=<s> sets the
//! time per measurement (default 3).
//!
//! `check` builds the real tables and prints the largest deviation of each
//! kernel from <table.rmcvtab> relative to the largest value, at 20 000 random
//! points: for a Tucker file the table of the rebuilt tensor (`tucker.py
//! rebuild`), for `svd` a table made from datasets/LiF.

use num_complex::{Complex, Complex64};
use rayon::prelude::*;
use rmc_ab_initio::eph_svd::{DEFAULT_TOL, EphSvd, MAX_RANK};
use rmc_ab_initio::epw::{Crystal, EpmatWp, EpwData, Wigner};
use rmc_ab_initio::factors::*;
use rmc_ab_initio::mcp::McpTable;
use rmc_ab_initio::on_demand::*;
use rmc_ab_initio::vertex_table::{DEFAULT_PHFREQ_CUTOFF_EV, Tab, VertexTable};
use std::hint::black_box;
use std::path::PathBuf;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type C32 = Complex<f32>;
const NB: usize = 4;
const NM: usize = 6;

/// The SVD arrays of the table itself, behind the common interface.
struct TableSvd;

impl ShortVertex for TableSvd {
    fn short(&self, base: &VertexTable, k: usize, _kp: usize, q: usize, nu: usize) -> Complex64 {
        base.short_indices(k, q, nu)
    }
    fn bytes(&self) -> usize {
        0 // counted from the table
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Values in (−1, 1), written in parallel so the pages spread over the NUMA nodes.
fn random(len: usize) -> Vec<C32> {
    let part = |bits: u64| (bits & 0xFF_FFFF) as f32 / (1 << 23) as f32 - 1.0;
    (0..len)
        .into_par_iter()
        .map(|i| splitmix64(i as u64))
        .map(|x| C32::new(part(x), part(x >> 32)))
        .collect()
}

fn random64(len: usize) -> Vec<Complex64> {
    random(len).iter().map(|z| Complex64::new(z.re as f64, z.im as f64)).collect()
}

fn lif(rel: &str) -> PathBuf {
    PathBuf::from(std::env::var("IRONMC_DATA_ROOT").unwrap_or_default()).join("datasets/LiF").join(rel)
}

/// A table with random eigenvectors and, for `components` > 0, SVD arrays.
fn base(grid_n: usize, components: usize) -> VertexTable {
    let nk = grid_n.pow(3);
    VertexTable {
        grid_n,
        nbnd: NB,
        nmodes: NM,
        pair_offsets: (0..=NB * NB).map(|pair| pair * components / (NB * NB)).collect(),
        s: vec![1.0; components],
        wtab: Tab::F32(random(nk * components)),
        bra_band: vec![],
        vtab: Tab::F32(random(nk * NM * components)),
        cbm_evec: random64(nk * NB),
        electron_ev: vec![0.0; nk],
        phonon_ev: vec![1.0; nk * NM],
        long_ev: vec![],
        phfreq_cutoff_ev: DEFAULT_PHFREQ_CUTOFF_EV,
    }
}

fn time(threads: &[usize], seconds: f64, name: &str, table: &VertexTable, kernel: &dyn ShortVertex) {
    let (len, nm) = (table.len(), table.nmodes);
    let bytes = kernel.bytes() + table.s.len() * len * (1 + nm) * size_of::<C32>();
    print!("{name:<24} {:>9} {:>9.2}", bytes / len, bytes as f64 / 2_f64.powi(30));
    for &count in threads {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(count).build().unwrap();
        // One number per thread: its evaluations per second.
        let rates = pool.broadcast(|context| {
            let seed = splitmix64(context.index() as u64);
            let (mut done, mut sum, start) = (0_u64, Complex64::new(0.0, 0.0), Instant::now());
            // The clock is read after 1, 2, 4, … evaluations, at most every 1024.
            let mut batch = 1;
            while start.elapsed() < Duration::from_secs_f64(seconds) {
                for i in done..done + batch {
                    let x = splitmix64(seed ^ i);
                    let k = (x & 0xFF_FFFF) as usize % len;
                    let q = 1 + (x >> 24 & 0xFF_FFFF) as usize % (len - 1);
                    let nu = (x >> 48) as usize % nm;
                    sum += kernel.short(table, k, table.wrap_add(k, q), q, nu);
                }
                done += batch;
                batch = (2 * batch).min(1024);
                if start.elapsed().as_secs_f64() * 2.0 > seconds {
                    batch = batch.min(1 + done / 16);
                }
            }
            black_box(sum);
            done as f64 / start.elapsed().as_secs_f64()
        });
        let total: f64 = rates.iter().sum();
        print!("   {total:>10.3e} {:>10.1}", count as f64 / total * 1e9);
    }
    println!();
}

fn time_command(args: &[String]) -> Result<()> {
    let usage = "usage: kernel_bench time <grid> <threads,...> <kernel>...";
    let [grid, threads, kernels @ ..] = args else { return Err(usage.into()) };
    let (grid, seconds): (usize, f64) =
        (grid.parse()?, std::env::var("SECONDS").map_or(Ok(3.0), |s| s.parse())?);
    if grid.pow(3) >= 1 << 24 {
        return Err("grids up to 255 only: the random momenta have 24 bits".into());
    }
    let threads: Vec<usize> =
        threads.split(',').map(|n| n.parse()).collect::<std::result::Result<_, _>>()?;
    print!("{:<24} {:>9} {:>9}", "kernel", "B/point", "GiB");
    threads.iter().for_each(|n| print!("   {:>10} {:>10}", format!("evals/s@{n}"), "ns"));
    println!();
    let nk = grid.pow(3);
    let evec = || random64(nk * NM * NM);
    for name in kernels {
        let parts: Vec<&str> = name.split(':').collect();
        let ranks: Vec<usize> =
            parts[1..].iter().map(|r| r.parse()).collect::<std::result::Result<_, _>>()?;
        let run = |table: &VertexTable, kernel: &dyn ShortVertex| {
            time(&threads, seconds, name, table, kernel)
        };
        match (parts[0], &ranks[..]) {
            ("svd", &[r]) => run(&base(grid, r), &TableSvd),
            ("svd-native", &[r]) => {
                let table = base(grid, 0);
                let pair_offsets = (0..=NB * NB).map(|pair| pair * r / (NB * NB)).collect();
                let (u, v) = (random(nk * r), random(nk * NM * r));
                run(&table, &NativeSvd { pair_offsets, u, v, evec: evec() });
            }
            ("tucker", &[r]) => {
                let (x, v) = (random(nk * NB * NM * r), random(nk * NM / 3 * r));
                run(&base(grid, 0), &PreTucker { rank_p: r, x, v, evec: evec() });
            }
            ("tucker-native", &[rank_e, rank_p]) => {
                let core = random(rank_e * rank_p * NM * NB * NB);
                let (u, v) = (random(nk * rank_e), random(nk * NM / 3 * rank_p));
                let kernel = NativeTucker { rank_e, rank_p, core, u, v, evec: evec() };
                run(&base(grid, 0), &kernel);
            }
            ("mcp", &[rank]) => {
                let (etab, ptab) = (random(nk * rank * 2), random(nk * NM * rank * 2));
                run(&base(grid, 0), &McpTable { grid_n: grid, nmodes: NM, rank, etab, ptab });
            }
            ("mcp-native", &[rank]) => {
                let (electron, phonon) = (random(nk * rank * NB * 2), random(nk * rank * NM));
                run(&base(grid, 0), &NativeMcp { rank, electron, phonon, evec: evec() });
            }
            ("shared", &[rank]) => {
                let (w, v) = (random(nk * NB * rank), random(nk * NM * rank));
                run(&base(grid, 0), &SharedSvd { rank, w, v });
            }
            ("svd-demand" | "slice-demand", &[r]) => {
                let (wigner, slices) = (Wigner::read(lif("wigner.fmt"))?, NB * NB * NM);
                let components: Vec<_> = if parts[0] == "svd-demand" {
                    let pair = |g| g * NB * NB / r;
                    (0..r).map(|g| (pair(g) / NB, pair(g) % NB, (0..NM).collect())).collect()
                } else {
                    let slice = |g: usize| (g / r / NM / NB, g / r / NM % NB, vec![g / r % NM]);
                    (0..slices * r).map(slice).collect()
                };
                let terms: usize = components.iter().map(|c: &(_, _, Vec<_>)| c.2.len()).sum();
                let kernel = OnDemandSvd {
                    u: random(components.len() * wigner.k.nr()),
                    v: random(terms * wigner.g.nr()),
                    electron: Lattice::new(wigner.k.irvec.clone()),
                    phonon: Lattice::new(wigner.g.irvec.clone()),
                    components,
                    evec: evec(),
                };
                run(&base(grid, 0), &kernel);
            }
            ("tucker-demand", &[rank_e, rank_p]) => {
                let wigner = Wigner::read(lif("wigner.fmt"))?;
                let kernel = OnDemandTucker {
                    rank_e,
                    rank_p,
                    core: random(rank_e * rank_p * NM * NB * NB),
                    a: random(rank_e * wigner.k.nr()),
                    b: random(NM / 3 * rank_p * wigner.g.nr()),
                    electron: Lattice::new(wigner.k.irvec.clone()),
                    phonon: Lattice::new(wigner.g.irvec.clone()),
                    evec: evec(),
                };
                run(&base(grid, 0), &kernel);
            }
            ("mcp-demand", &[rank]) => {
                // `mcp_raw.py` uses as many vectors as the electron grid has.
                let vectors = Wigner::read(lif("wigner.fmt"))?.k.irvec;
                let kernel = OnDemandMcp {
                    rank,
                    electron: random(rank * NB * 2 * vectors.len()),
                    phonon: random(rank * NM * vectors.len()),
                    lattice: Lattice::new(vectors),
                    evec: evec(),
                };
                run(&base(grid, 0), &kernel);
            }
            ("wannier-native", &[]) => {
                let wigner = Wigner::read(lif("wigner.fmt"))?;
                let nrr_k = wigner.k.nr();
                let tensor = random(NB * NB * nrr_k * NM * wigner.g.nr());
                let kernel = WannierSum { wigner: &wigner, nrr_k, tensor, evec: evec() };
                run(&base(grid, 0), &kernel);
            }
            _ => return Err(format!("unknown kernel {name}; {usage}").into()),
        }
    }
    Ok(())
}

fn check_command(args: &[String]) -> Result<()> {
    let [table_path, factors @ ..] = args else {
        return Err("usage: kernel_bench check <table.rmcvtab> <factors.rmctuck | svd>...".into());
    };
    let table = VertexTable::load(table_path)?;
    let epw = EpwData::read(lif("epwdata.fmt"))?;
    let (crystal, wigner) = (Crystal::read(lif("crystal.fmt"))?, Wigner::read(lif("wigner.fmt"))?);
    let evec = phonon_eigenvectors(&epw, &crystal, &wigner, &table)?;
    let report = |name: &str, seconds: f64, kernel: &dyn ShortVertex| {
        let (error, largest) = (0..20_000_u64)
            .into_par_iter()
            .map(|i| {
                let index = |salt: u64| splitmix64(i ^ (salt << 32)) as usize;
                let (k, q) = (index(1) % table.len(), 1 + index(2) % (table.len() - 1));
                let nu = index(3) % table.nmodes;
                let expected = table.short_indices(k, q, nu);
                let value = kernel.short(&table, k, table.wrap_add(k, q), q, nu);
                ((value - expected).norm(), expected.norm())
            })
            .reduce(|| (0.0, 0.0), |x, y| (x.0.max(y.0), x.1.max(y.1)));
        println!("{name}: largest deviation {:.2e}, built in {seconds:.1} s", error / largest);
    };
    for path in factors {
        if path == "svd" {
            let epmat = EpmatWp::read(
                lif("out/LiF.epmatwp"),
                epw.nbnd,
                epw.nrr_k,
                epw.nmodes,
                epw.nrr_g,
            )?;
            let svd = EphSvd::compress_global(&epmat, DEFAULT_TOL, MAX_RANK, table.s.len());
            let start = Instant::now();
            let kernel = NativeSvd::build(&svd, &wigner, &table, evec.clone());
            report("svd-native", start.elapsed().as_secs_f64(), &kernel);
            continue;
        }
        let t = TuckerFactors::load(path, &epw)?;
        let start = Instant::now();
        let kernel = PreTucker::build(&t, &wigner, &table, evec.clone());
        report(&format!("tucker {path}"), start.elapsed().as_secs_f64(), &kernel);
        let start = Instant::now();
        let kernel = NativeTucker::build(&t, &wigner, &table, evec.clone());
        report(&format!("tucker-native {path}"), start.elapsed().as_secs_f64(), &kernel);
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("time") => time_command(&args[1..]),
        Some("check") => check_command(&args[1..]),
        _ => Err("usage: kernel_bench time|check ... (see the head of the file)".into()),
    }
}
