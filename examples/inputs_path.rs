//! The three ab-initio inputs along L → Γ → X, for plots: Wannier bands ε_m(k)
//! (ascending, [0] = CBM), phonon branches ω_ν(q) and the long-range polar
//! coupling |g_L,ν(q)| (all eV). Legs as in `band_mass`: x = s·(1,0,1),
//! l = s·(1,1,1) in fractional coordinates, s ∈ (0, 1/2]. Prints JSON:
//!
//!   cargo run --release --example inputs_path out> inputs-path.json

use nalgebra::Vector3;
use rmc_ab_initio::epw::{Crystal, EpwData, Wigner};
use rmc_ab_initio::longrange::g_long_branch;
use rmc_ab_initio::reconstruct::{RY_TO_EV, RY_TO_THZ, interpolate_d_polar, interpolate_h};
use rmc_ab_initio::vertex_table::DEFAULT_PHFREQ_CUTOFF_EV;
use std::path::PathBuf;

fn lif(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("datasets/LiF").join(rel)
}

fn main() {
    let epw = EpwData::read(lif("epwdata.fmt")).unwrap();
    let crystal = Crystal::read(lif("crystal.fmt")).unwrap();
    let wigner = Wigner::read(lif("wigner.fmt")).unwrap();
    let thz_to_ev = RY_TO_EV / RY_TO_THZ;
    let e_gamma = interpolate_h(&epw, &wigner, Vector3::zeros()).0[0];
    let join = |v: Vec<f64>| v.iter().map(|x| format!("{x:.8e}")).collect::<Vec<_>>().join(",");

    let steps = 200;
    let mut rows = Vec::new();
    for (leg, dir) in [("x", Vector3::new(1.0, 0.0, 1.0)), ("l", Vector3::new(1.0, 1.0, 1.0))] {
        for i in 1..=steps {
            let s = 0.5 * i as f64 / steps as f64;
            let p = dir * s;
            let bands = interpolate_h(&epw, &wigner, p).0.iter().map(|e| e - e_gamma).collect();
            let omega = interpolate_d_polar(&epw, &crystal, &wigner, p)
                .omega_thz
                .iter()
                .map(|w| w * thz_to_ev)
                .collect();
            let g = g_long_branch(&crystal, &epw, &wigner, p, DEFAULT_PHFREQ_CUTOFF_EV)
                .iter()
                .map(|g| g.norm())
                .collect();
            rows.push(format!(
                r#"{{"leg":"{leg}","s":{s:.6},"bands":[{}],"omega":[{}],"g_long":[{}]}}"#,
                join(bands),
                join(omega),
                join(g)
            ));
        }
    }
    println!("[\n{}\n]", rows.join(",\n"));
}
