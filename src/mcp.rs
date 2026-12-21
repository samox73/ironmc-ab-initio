//! Momentum-conserving CP (MCP) factor tables for the short-range vertex
//! (Luo, Seshan, Le, Bernardi, arXiv:2611.36608, Eq. 2), contracted onto one
//! band and onto phonon branches:
//!
//! g_S(k,q,ν) = Σ_γ [ a_γ*(k+q) b_γ(q,ν) c_γ(k) + c_γ*(k+q) b̃_γ(q,ν) a_γ(k) ]
//!
//! The second term is the paper's "+H.c."; the vertex is Hermitian,
//! g_S(k,q,ν) = g_S*(k+q,−q,ν), when b̃_γ(q,ν) = b_γ*(−q,ν).
//!
//! Factors come from [`McpTable::synthetic`] (cost and memory tests,
//! `examples/mcp_bench.rs`) or from a fit on the grid itself
//! (`notebooks/mcp_fit.py`, read by [`McpTable::load_raw`]; accuracy tests,
//! `examples/mcp_accuracy.rs`). Fitted factors are not interpolated: a table
//! exists only on the grid it was fitted on.

use crate::model_abinitio::AbInitioModel;
use nalgebra::Vector3;
use num_complex::{Complex, Complex64};
use rand::Rng;
use rayon::prelude::*;
use rmc_diagmc::Model;
use std::f64::consts::TAU;
use std::path::Path;

type Cf = Complex64;

#[derive(Clone, Debug)]
pub struct McpTable {
    pub grid_n: usize,
    pub nmodes: usize,
    pub rank: usize,
    /// `[k][γ]` pairs `(a, c)`: flat index `(k*rank + γ)*2`.
    pub etab: Vec<Complex<f32>>,
    /// `[q][ν][γ]` pairs `(b, b̃)`: flat index `((q*nmodes + ν)*rank + γ)*2`, in eV.
    pub ptab: Vec<Complex<f32>>,
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Lattice vector number `slot` (0: a, 1: c, 2: b) of component `gamma`,
/// components in −2..=2.
fn lattice_vector(gamma: usize, slot: u64) -> [i64; 3] {
    let h = splitmix64(gamma as u64 * 3 + slot);
    [0, 8, 16].map(|shift| ((h >> shift) % 5) as i64 - 2)
}

/// Fixed phase of `b_γ(q,ν)` as a fraction of a turn.
fn turn(gamma: usize, nu: usize) -> f64 {
    (splitmix64(u64::MAX - (gamma * 64 + nu) as u64) >> 11) as f64 / (1u64 << 53) as f64
}

/// exp(2πi (p·r/n + extra)) for the grid point with flat index `point`.
/// The integer part is reduced mod n first, so it is exactly periodic.
fn plane_wave(n: usize, point: usize, r: [i64; 3], extra: f64) -> Cf {
    let ijk = [point / (n * n), point / n % n, point % n];
    let m = (0..3).map(|axis| ijk[axis] as i64 * r[axis]).sum::<i64>().rem_euclid(n as i64);
    Cf::from_polar(1.0, TAU * (m as f64 / n as f64 + extra))
}

fn f32c(z: Cf) -> Complex<f32> {
    Complex::new(z.re as f32, z.im as f32)
}

fn f64c(z: Complex<f32>) -> Cf {
    Cf::new(z.re as f64, z.im as f64)
}

impl McpTable {
    /// Plane-wave factors, the momentum dependence of a factor that sits on
    /// one lattice vector: a = e^{2πi k·R}, c = e^{2πi k·R'},
    /// b = amp/√(2·rank) · e^{2πi (q·R'' + φ)}, b̃(q) = b*(−q). `amp_ev` is the
    /// root-mean-square of g_S over the grid. No RNG: the table is a function
    /// of its arguments alone.
    pub fn synthetic(grid_n: usize, nmodes: usize, rank: usize, amp_ev: f64) -> Self {
        let nk = grid_n.pow(3);
        let scale = amp_ev / ((2 * rank) as f64).sqrt();
        let mut etab = vec![Complex::new(0.0, 0.0); nk * rank * 2];
        let mut ptab = vec![Complex::new(0.0, 0.0); nk * nmodes * rank * 2];
        etab.par_chunks_mut(rank * 2)
            .zip(ptab.par_chunks_mut(nmodes * rank * 2))
            .enumerate()
            .for_each(|(point, (e_row, p_rows))| {
                for gamma in 0..rank {
                    e_row[gamma * 2] =
                        f32c(plane_wave(grid_n, point, lattice_vector(gamma, 0), 0.0));
                    e_row[gamma * 2 + 1] =
                        f32c(plane_wave(grid_n, point, lattice_vector(gamma, 1), 0.0));
                    let r = lattice_vector(gamma, 2);
                    for nu in 0..nmodes {
                        let at = (nu * rank + gamma) * 2;
                        let phi = turn(gamma, nu);
                        p_rows[at] = f32c(scale * plane_wave(grid_n, point, r, phi));
                        // b*(−q): the conjugate flips the sign of φ only.
                        p_rows[at + 1] = f32c(scale * plane_wave(grid_n, point, r, -phi));
                    }
                }
            });
        Self { grid_n, nmodes, rank, etab, ptab }
    }

    /// Factors as `notebooks/mcp_fit.py` writes them: little-endian complex
    /// f64, the arrays a[k][γ], c[k][γ], b[q][ν][γ], b̃[q][ν][γ] one after the
    /// other, b and b̃ in eV. The rank follows from the file size.
    pub fn load_raw(path: impl AsRef<Path>, grid_n: usize, nmodes: usize) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        let nk = grid_n.pow(3);
        let per_rank = nk * (2 + 2 * nmodes) * 16;
        if bytes.is_empty() || bytes.len() % per_rank != 0 {
            return Err(std::io::Error::other(format!(
                "factor file has {} bytes, not a multiple of {per_rank} (grid {grid_n}, {nmodes} branches)",
                bytes.len()
            )));
        }
        let rank = bytes.len() / per_rank;
        let value = |index: usize| {
            let at = index * 16;
            let part = |o: usize| f64::from_le_bytes(bytes[at + o..at + o + 8].try_into().unwrap());
            Complex::new(part(0) as f32, part(8) as f32)
        };
        let (a, c, b, bt) = (0, nk * rank, 2 * nk * rank, (2 + nmodes) * nk * rank);
        let mut etab = Vec::with_capacity(nk * rank * 2);
        for i in 0..nk * rank {
            etab.extend([value(a + i), value(c + i)]);
        }
        let mut ptab = Vec::with_capacity(nk * nmodes * rank * 2);
        for i in 0..nk * nmodes * rank {
            ptab.extend([value(b + i), value(bt + i)]);
        }
        Ok(Self { grid_n, nmodes, rank, etab, ptab })
    }

    /// Bytes of the two factor tables.
    pub fn bytes(&self) -> usize {
        (self.etab.len() + self.ptab.len()) * size_of::<Complex<f32>>()
    }

    /// g_S(k,q,ν) in eV; `kp` is the flat index of k+q. Sums in f64.
    // ponytail: scalar loop; vectorise like `vertex_table::dot_f32` if this
    // evaluation shows up in a profile at the rank a fit ends up needing.
    #[inline]
    pub fn short(&self, k: usize, kp: usize, q: usize, nu: usize) -> Cf {
        let w = self.rank * 2;
        let e_k = self.etab[k * w..][..w].as_chunks::<2>().0;
        let e_kp = self.etab[kp * w..][..w].as_chunks::<2>().0;
        let p = self.ptab[(q * self.nmodes + nu) * w..][..w].as_chunks::<2>().0;
        let mut out = Cf::new(0.0, 0.0);
        for ((&[a_k, c_k], &[a_kp, c_kp]), &[b, bt]) in e_k.iter().zip(e_kp).zip(p) {
            out +=
                f64c(a_kp).conj() * f64c(b) * f64c(c_k) + f64c(c_kp).conj() * f64c(bt) * f64c(a_k);
        }
        out
    }
}

/// [`AbInitioModel`] with the SVD short-range vertex replaced by MCP factors;
/// energies, the long-range vertex and the phonon proposal are the base's.
pub struct McpModel {
    pub base: AbInitioModel,
    pub mcp: McpTable,
    /// |g(Γ, q, ν)|² of this vertex plus a floor, as in [`AbInitioModel`].
    g2_estimate: Vec<f64>,
}

impl McpModel {
    pub fn new(base: AbInitioModel, mut mcp: McpTable) -> Self {
        let table = base.table.clone();
        assert_eq!((mcp.grid_n, mcp.nmodes), (table.grid_n, table.nmodes));
        // Modes below the cutoff must have a zero vertex (`Model::phonon_frequency_cutoff`).
        for (row, &omega) in mcp.ptab.chunks_mut(mcp.rank * 2).zip(&table.phonon_ev) {
            if omega <= table.phfreq_cutoff_ev {
                row.fill(Default::default());
            }
        }
        let mut model = Self { base, mcp, g2_estimate: vec![] };
        let nm = table.nmodes;
        let mut g2: Vec<f64> = (0..table.len() * nm)
            .into_par_iter()
            .map(|i| model.vertex_index(0, i / nm, i % nm).norm_sqr())
            .collect();
        let floor = 1.0e-3 * g2.iter().sum::<f64>() / g2.len() as f64;
        g2.iter_mut().for_each(|g2| *g2 += floor);
        model.g2_estimate = g2;
        model
    }

    /// MCP short part + the long-range part of `VertexTable::full_indices_capped`.
    pub fn vertex_index(&self, k: usize, q: usize, nu: usize) -> Cf {
        let table = &self.base.table;
        let nb = table.nbnd;
        let kp = table.wrap_add(k, q);
        let overlap: Cf = table.cbm_evec[kp * nb..(kp + 1) * nb]
            .iter()
            .zip(&table.cbm_evec[k * nb..(k + 1) * nb])
            .map(|(bra, ket)| bra.conj() * ket)
            .sum();
        self.mcp.short(k, kp, q, nu) + overlap * table.long_ev[q * table.nmodes + nu]
    }
}

impl Model for McpModel {
    fn n_branches(&self) -> usize {
        self.base.n_branches()
    }
    fn electron_energy(&self, k: Vector3<f64>) -> f64 {
        self.base.electron_energy(k)
    }
    fn phonon_energy(&self, q: Vector3<f64>, nu: usize) -> f64 {
        self.base.phonon_energy(q, nu)
    }
    fn vertex(&self, k: Vector3<f64>, q: Vector3<f64>, nu: usize) -> Cf {
        let table = &self.base.table;
        let k = table.index_of(k).expect("k off grid");
        let q = table.index_of(q).expect("q off grid");
        self.vertex_index(k, q, nu)
    }
    fn propose_phonon(&self, rng: &mut dyn Rng) -> (Vector3<f64>, usize, f64) {
        self.base.propose_phonon(rng)
    }
    fn propose_phonon_pdf(&self, q: Vector3<f64>, nu: usize) -> f64 {
        self.base.propose_phonon_pdf(q, nu)
    }
    fn log_momentum_measure(&self) -> f64 {
        self.base.log_momentum_measure()
    }
    fn phonon_frequency_cutoff(&self) -> f64 {
        self.base.phonon_frequency_cutoff()
    }
    fn arc_weight_estimate(&self, q: Vector3<f64>, nu: usize) -> Option<f64> {
        let q = self.base.table.index_of(q).expect("q off grid");
        Some(self.g2_estimate[q * self.base.table.nmodes + nu])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 3;
    const NMODES: usize = 2;
    const RANK: usize = 5;
    const AMP: f64 = 0.7;

    /// (k, k+q, q, −q) as flat indices, for every pair of grid points.
    fn pairs() -> impl Iterator<Item = (usize, usize, usize, usize)> {
        let nk = N.pow(3);
        let coords = |p: usize| [p / (N * N), p / N % N, p % N];
        let flat = |c: [usize; 3]| (c[0] * N + c[1]) * N + c[2];
        (0..nk * nk).map(move |i| {
            let (k, q) = (i / nk, i % nk);
            let (ck, cq) = (coords(k), coords(q));
            let kp = flat([0, 1, 2].map(|x| (ck[x] + cq[x]) % N));
            let neg_q = flat([0, 1, 2].map(|x| (N - cq[x]) % N));
            (k, kp, q, neg_q)
        })
    }

    #[test]
    fn short_matches_the_formula() {
        let table = McpTable::synthetic(N, NMODES, RANK, AMP);
        let scale = AMP / ((2 * RANK) as f64).sqrt();
        for (k, kp, q, _) in pairs() {
            for nu in 0..NMODES {
                let mut expected = Cf::new(0.0, 0.0);
                for gamma in 0..RANK {
                    let a = |p| plane_wave(N, p, lattice_vector(gamma, 0), 0.0);
                    let c = |p| plane_wave(N, p, lattice_vector(gamma, 1), 0.0);
                    let r = lattice_vector(gamma, 2);
                    let b = scale * plane_wave(N, q, r, turn(gamma, nu));
                    let bt = scale * plane_wave(N, q, r, -turn(gamma, nu));
                    expected += a(kp).conj() * b * c(k) + c(kp).conj() * bt * a(k);
                }
                assert!((table.short(k, kp, q, nu) - expected).norm() < 1e-5);
            }
        }
    }

    #[test]
    fn load_raw_reads_the_four_arrays_in_order() {
        let (nk, nm, rank) = (8, 2, 3); // grid 2
        let count = nk * rank * (2 + 2 * nm);
        let bytes: Vec<u8> = (0..count)
            .flat_map(|i| [(i as f64).to_le_bytes(), (-(i as f64)).to_le_bytes()])
            .flatten()
            .collect();
        let path = std::env::temp_dir().join("rmc-mcp-load-raw-test.bin");
        std::fs::write(&path, bytes).unwrap();
        let table = McpTable::load_raw(&path, 2, nm).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(table.rank, rank);
        // Element (k=5, γ=1) of a and c; element (q=5, ν=1, γ=2) of b and b̃.
        let e = (5 * rank + 1) as f32;
        assert_eq!(table.etab[(5 * rank + 1) * 2].re, e);
        assert_eq!(table.etab[(5 * rank + 1) * 2 + 1].re, (nk * rank) as f32 + e);
        let p = ((5 * nm + 1) * rank + 2) as f32;
        assert_eq!(table.ptab[((5 * nm + 1) * rank + 2) * 2].re, (2 * nk * rank) as f32 + p);
        assert_eq!(
            table.ptab[((5 * nm + 1) * rank + 2) * 2 + 1],
            Complex::new(((2 + nm) * nk * rank) as f32 + p, -(((2 + nm) * nk * rank) as f32 + p))
        );
    }

    #[test]
    fn short_is_hermitian_and_has_the_requested_rms() {
        let table = McpTable::synthetic(N, NMODES, RANK, AMP);
        let (mut sum2, mut count) = (0.0, 0);
        for (k, kp, q, neg_q) in pairs() {
            for nu in 0..NMODES {
                let g = table.short(k, kp, q, nu);
                assert!((g - table.short(kp, k, neg_q, nu).conj()).norm() < 1e-5);
                sum2 += g.norm_sqr();
                count += 1;
            }
        }
        // Loose: on a 3³ grid the cross terms of the 2·RANK plane waves do not average out.
        let rms = (sum2 / count as f64).sqrt();
        assert!(rms > 0.5 * AMP && rms < 2.0 * AMP, "rms {rms}");
    }
}
