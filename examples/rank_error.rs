//! Matrix error against energy error of the vertex compression, per total rank:
//! relative Frobenius error of the truncated Wannier-space tensor next to the
//! error of the second-order energy E² at Γ on the 8³ grid (the sweep of
//! `tests/svd_rank_convergence_lif.rs`). Reference for both is the uncapped
//! decomposition (up to nrr_k components per band pair), not the production
//! per-pair cap (16 pairs × MAX_RANK = 1600), whose own E² error is printed first.
//!
//!   cargo run --release --example rank_error

use rmc_ab_initio::eph_svd::{DEFAULT_TOL, EphSvd, MAX_RANK};
use rmc_ab_initio::epw::{Crystal, EpmatWp, EpwData, Wigner};
use rmc_ab_initio::vertex_table::{
    DEFAULT_MAX_BYTES, DEFAULT_PHFREQ_CUTOFF_EV, TablePrecision, VertexTable, e2,
};
use std::path::PathBuf;

fn lif(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("datasets/LiF").join(rel)
}

fn main() {
    let epw = EpwData::read(lif("epwdata.fmt")).unwrap();
    let crystal = Crystal::read(lif("crystal.fmt")).unwrap();
    let wigner = Wigner::read(lif("wigner.fmt")).unwrap();
    let epmat =
        EpmatWp::read(lif("out/LiF.epmatwp"), epw.nbnd, epw.nrr_k, epw.nmodes, epw.nrr_g).unwrap();
    let norm2: f64 = epmat.data.iter().map(|z| z.norm_sqr()).sum();
    // Cap = nrr_k keeps every singular value above DEFAULT_TOL: the true reference.
    let full = EphSvd::compress(&epmat, DEFAULT_TOL, epmat.nrr_k);
    println!(
        "matrix per band pair: {} x {} (nrr_k x nrr_g*nmodes), {} pairs, capped rank {}",
        epmat.nrr_k,
        epmat.nrr_g * epmat.nmodes,
        epmat.nbnd * epmat.nbnd,
        full.rank()
    );

    let e2_at = |svd: &EphSvd| {
        let table = VertexTable::build(
            &epw,
            &crystal,
            &wigner,
            svd,
            8,
            DEFAULT_PHFREQ_CUTOFF_EV,
            TablePrecision::F64,
            DEFAULT_MAX_BYTES,
        )
        .unwrap();
        e2(&table, true, &usize::MAX)
    };
    let reference = e2_at(&full);

    println!("rank  frobenius_rel  e2_error_meV");
    let capped = EphSvd::compress(&epmat, DEFAULT_TOL, MAX_RANK); // production "1600"
    println!(
        "production reference (100 per pair): e2_error_meV {:+.2}",
        (e2_at(&capped) - reference) * 1e3
    );
    for total in [50, 100, 150, 200, 300, 400, 600, 800, 1200, 1600, 3200, full.rank()] {
        let svd = full.truncate_global(total);
        // U has orthonormal columns and V orthonormal rows per pair, so the kept weight is Σσ².
        let kept: f64 = svd.s.iter().map(|s| s * s).sum();
        let frobenius = (1.0 - kept / norm2).max(0.0).sqrt();
        println!("{total:>4}  {frobenius:.4e}  {:+.2}", (e2_at(&svd) - reference) * 1e3);
    }
}
