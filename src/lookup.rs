//! The full vertex g(k,q,ν) of any grid model as one array, for small grids.
//!
//! An evaluation is then one read, so the uncompressed reference runs as fast
//! as the compressed vertices it is compared with. The array has nmodes·n⁶
//! entries: 0.27 GiB at n = 12, 5.7 at 20, 366 at 40. The values are kept in
//! f64, so a run is bit-identical to one on the wrapped model.
//!
//! The short-range part can also come from a file ([`LookupModel::add_short`]),
//! so a fitted vertex can be tested in the sampler before it has a kernel.

use crate::vertex_table::VertexTable;
use nalgebra::Vector3;
use num_complex::Complex64;
use rand::Rng;
use rayon::prelude::*;
use rmc_diagmc::Model;
use std::path::Path;
use std::sync::Arc;

pub struct LookupModel {
    inner: Arc<dyn Model>,
    /// The grid of `inner`; its SVD arrays may be absent.
    table: Arc<VertexTable>,
    /// `[k][q][ν]`, short- and long-range part, in eV.
    g: Vec<Complex64>,
    /// |g(Γ, q, ν)|² plus a floor, as in `AbInitioModel`.
    g2_estimate: Vec<f64>,
}

impl LookupModel {
    /// Evaluate `inner` at every (k, q, ν) of the grid of `table`.
    // ponytail: one call per entry. At n = 40 that is 2.5e10 calls (hours for
    // the 8192-component table); contract whole blocks with a matrix product then.
    pub fn new(
        inner: Arc<dyn Model>,
        table: Arc<VertexTable>,
        max_bytes: u64,
    ) -> Result<Self, String> {
        let (len, nm) = (table.len(), table.nmodes);
        let bytes = (len as u64).pow(2) * (nm * size_of::<Complex64>()) as u64;
        let gib = |bytes: u64| bytes as f64 / 2_f64.powi(30);
        if bytes > max_bytes {
            return Err(format!(
                "a lookup vertex on the {}^3 grid needs {:.1} GiB, above the {:.1} GiB limit",
                table.grid_n,
                gib(bytes),
                gib(max_bytes)
            ));
        }
        let points: Vec<_> = (0..len).map(|i| table.point(i)).collect();
        let g: Vec<_> = (0..len * len * nm)
            .into_par_iter()
            .map(|i| inner.vertex(points[i / (len * nm)], points[i / nm % len], i % nm))
            .collect();
        let g2_estimate = Self::estimate(&g[..len * nm]);
        Ok(Self { inner, table, g, g2_estimate })
    }

    /// The delayed-acceptance estimate of `AbInitioModel`, from the row k = Γ.
    fn estimate(gamma: &[Complex64]) -> Vec<f64> {
        let floor = 1.0e-3 * gamma.iter().map(|g| g.norm_sqr()).sum::<f64>() / gamma.len() as f64;
        gamma.iter().map(|g| g.norm_sqr() + floor).collect()
    }

    /// Add the short-range vertex stored in `path`: little-endian complex f64 in
    /// eV, `[k][q][ν]`, the format of `mcp_accuracy dump` and `shared_fit.py
    /// apply`. The wrapped model then has to be the long-range part alone (a
    /// table from `VertexTable::load_without_svd`).
    pub fn add_short(&mut self, path: &Path) -> Result<(), String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if bytes.len() != self.g.len() * size_of::<Complex64>() {
            return Err(format!(
                "{} is not a vertex on the {}^3 grid: {} bytes, expected {}",
                path.display(),
                self.table.grid_n,
                bytes.len(),
                self.g.len() * size_of::<Complex64>()
            ));
        }
        let (table, nm) = (&self.table, self.table.nmodes);
        let part = |b: &[u8]| f64::from_le_bytes(b.try_into().unwrap());
        self.g.par_iter_mut().zip(bytes.par_chunks_exact(16)).enumerate().for_each(
            |(i, (g, b))| {
                // Modes below the cutoff must have a zero vertex (`Model::phonon_frequency_cutoff`).
                if table.phonon_ev[i % (table.len() * nm)] > table.phfreq_cutoff_ev {
                    *g += Complex64::new(part(&b[..8]), part(&b[8..]));
                }
            },
        );
        if !self.g.par_iter().all(|g| g.is_finite()) {
            return Err(format!("{} holds values that are not finite", path.display()));
        }
        self.g2_estimate = Self::estimate(&self.g[..self.table.len() * nm]);
        Ok(())
    }
}

impl Model for LookupModel {
    fn vertex(&self, k: Vector3<f64>, q: Vector3<f64>, nu: usize) -> Complex64 {
        let nm = self.table.nmodes;
        assert!(nu < nm, "phonon branch is out of range");
        let k = self.table.index_of(k).expect("k off grid");
        let q = self.table.index_of(q).expect("q off grid");
        self.g[(k * self.table.len() + q) * nm + nu]
    }

    fn n_branches(&self) -> usize {
        self.inner.n_branches()
    }
    fn electron_energy(&self, k: Vector3<f64>) -> f64 {
        self.inner.electron_energy(k)
    }
    fn phonon_energy(&self, q: Vector3<f64>, nu: usize) -> f64 {
        self.inner.phonon_energy(q, nu)
    }
    fn propose_phonon(&self, rng: &mut dyn Rng) -> (Vector3<f64>, usize, f64) {
        self.inner.propose_phonon(rng)
    }
    fn propose_phonon_pdf(&self, q: Vector3<f64>, nu: usize) -> f64 {
        self.inner.propose_phonon_pdf(q, nu)
    }
    fn log_momentum_measure(&self) -> f64 {
        self.inner.log_momentum_measure()
    }
    fn phonon_frequency_cutoff(&self) -> f64 {
        self.inner.phonon_frequency_cutoff()
    }
    fn arc_weight_estimate(&self, q: Vector3<f64>, nu: usize) -> Option<f64> {
        let q = self.table.index_of(q).expect("q off grid");
        Some(self.g2_estimate[q * self.table.nmodes + nu])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_abinitio::AbInitioModel;
    use crate::vertex_table::{DEFAULT_PHFREQ_CUTOFF_EV, Tab};

    #[test]
    fn lookup_equals_the_wrapped_model_everywhere() {
        let (n, nmodes) = (3_usize, 2);
        let nk = n.pow(3);
        let z = |i: usize| Complex64::new((i as f64 * 0.7).sin(), (i as f64 * 1.3).cos());
        let table = Arc::new(VertexTable {
            grid_n: n,
            nbnd: 1,
            nmodes,
            pair_offsets: vec![0, 3],
            s: vec![1.0; 3],
            wtab: Tab::F64((0..nk * 3).map(z).collect()),
            bra_band: vec![0; 3],
            vtab: Tab::F64((0..nk * nmodes * 3).map(|i| z(i + 100)).collect()),
            cbm_evec: (0..nk).map(|i| z(i + 7)).collect(),
            electron_ev: vec![0.0; nk],
            phonon_ev: vec![1.0; nk * nmodes],
            long_ev: (0..nk * nmodes).map(|i| z(i + 31)).collect(),
            phfreq_cutoff_ev: DEFAULT_PHFREQ_CUTOFF_EV,
        });
        let inner: Arc<dyn Model> = Arc::new(AbInitioModel::new(table.clone()));
        let lookup = LookupModel::new(inner.clone(), table.clone(), u64::MAX).unwrap();
        for k in 0..nk {
            for q in 0..nk {
                for nu in 0..nmodes {
                    let (k, q) = (table.point(k), table.point(q));
                    assert_eq!(lookup.vertex(k, q, nu), inner.vertex(k, q, nu));
                    assert_eq!(lookup.arc_weight_estimate(q, nu), inner.arc_weight_estimate(q, nu));
                }
            }
        }

        // The short part from a file on top of the long-range part alone.
        let long_only = Arc::new(VertexTable {
            pair_offsets: vec![0, 0],
            s: vec![],
            wtab: Tab::F64(vec![]),
            bra_band: vec![],
            vtab: Tab::F64(vec![]),
            ..(*table).clone()
        });
        let short: Vec<u8> = (0..nk * nk * nmodes)
            .map(|i| table.short_indices(i / (nk * nmodes), i / nmodes % nk, i % nmodes))
            .flat_map(|g| [g.re.to_le_bytes(), g.im.to_le_bytes()].concat())
            .collect();
        let path = std::env::temp_dir().join(format!("lookup-short-{}.bin", std::process::id()));
        std::fs::write(&path, &short).unwrap();
        let long: Arc<dyn Model> = Arc::new(AbInitioModel::new(long_only.clone()));
        let mut from_file = LookupModel::new(long, long_only, u64::MAX).unwrap();
        from_file.add_short(&path).unwrap();
        for (new, old) in from_file.g.iter().zip(&lookup.g) {
            assert!((new - old).norm() < 1e-12, "{new} {old}");
        }
        std::fs::write(&path, &short[16..]).unwrap();
        assert!(from_file.add_short(&path).is_err());
        std::fs::remove_file(&path).unwrap();
        let bytes = (nk * nk * nmodes * 16) as u64;
        assert!(LookupModel::new(inner, table, bytes - 1).is_err());
    }
}
