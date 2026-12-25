//! Per-band-pair truncated SVD of the short-range e-ph tensor.
//!
//! `max_rank` is a per-pair cap used for cheap convergence sweeps.
//! [`EphSvd::compress_global`] applies the production `total_rank` budget across
//! all band pairs.

use crate::epw::EpmatWp;
use crate::reconstruct::hermitian_eig;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{ops::Range, path::Path};

type Cf = Complex64;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Numerical-rank floor relative to each pair's largest singular value.
///
/// This removes numerical noise; it is not an element-wise accuracy promise.
pub const DEFAULT_TOL: f64 = 1e-6;
/// Production cap on the components of one band pair, applied before the global
/// budget. A cap of `nrr_k` or more keeps every singular value above the tolerance.
pub const MAX_RANK: usize = 100;

/// The `max_rank` largest singular values above `tol` times the largest, with
/// u and u†M/σ, descending. From the eigenvectors of M M†.
fn leading_components(
    matrix: &DMatrix<Cf>,
    tol: f64,
    max_rank: usize,
) -> Vec<(f64, Vec<Cf>, Vec<Cf>)> {
    let nrow = matrix.nrows();
    let gram = matrix * matrix.adjoint();
    let mut gram_row_major = Vec::with_capacity(nrow * nrow);
    for i in 0..nrow {
        for j in 0..nrow {
            gram_row_major.push(gram[(i, j)]);
        }
    }
    // Performance: benchmark faer's self-adjoint eigensolver here if
    // compression becomes a bottleneck; current faer needs a newer MSRV.
    let (evals, evecs) = hermitian_eig(&gram_row_major, nrow);
    let mut order: Vec<usize> = (0..nrow).collect();
    order.sort_by(|&a, &b| evals[b].partial_cmp(&evals[a]).unwrap());
    let sigma0 = evals[order[0]].max(0.0).sqrt();
    assert!(sigma0.is_finite(), "e-ph tensor has non-finite singular values");
    if sigma0 == 0.0 {
        return vec![];
    }
    order.retain(|&i| evals[i].max(0.0).sqrt() / sigma0 > tol);
    if order.len() > max_rank {
        log::debug!("SVD capped at {max_rank}; {} singular values exceed {tol:.1e}", order.len());
    }
    order.truncate(max_rank);
    order
        .into_iter()
        .map(|i| {
            let sigma = evals[i].max(0.0).sqrt();
            let left = DVector::from_column_slice(&evecs[i]);
            let right = left.adjoint() * matrix / Cf::new(sigma, 0.0);
            (sigma, left.as_slice().to_vec(), right.as_slice().to_vec())
        })
        .collect()
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct EphSvd {
    pub nbnd: usize,
    pub nrr_k: usize,
    pub nmodes: usize,
    pub nrr_g: usize,
    pub tol: f64,
    /// Component offsets for each `(bra,ket)` pair, plus the final total.
    pub pair_offsets: Vec<usize>,
    /// `Some(budget)` when produced by [`Self::truncate_global`]; `None` for a
    /// plain per-pair-capped decomposition. Distinguishes the two rank
    /// semantics, which otherwise share the same numeric range.
    #[serde(default)]
    pub total_budget: Option<usize>,
    pub s: Vec<f64>,
    /// `[component][R_e]`.
    pub u: Vec<Cf>,
    /// `[component][R_p][cart]`; stores `U†M/σ`, so `M = U S V`.
    pub v: Vec<Cf>,
}

impl EphSvd {
    pub fn compress_default(epmat: &EpmatWp) -> Self {
        Self::compress(epmat, DEFAULT_TOL, MAX_RANK)
    }

    /// Keep the `total_rank` largest components over all band pairs, at most
    /// `max_rank` per pair (production: [`MAX_RANK`]).
    pub fn compress_global(epmat: &EpmatWp, tol: f64, max_rank: usize, total_rank: usize) -> Self {
        let svd = Self::compress(epmat, tol, max_rank).truncate_global(total_rank);
        // Production visibility: element-wise error is a diagnostic, not a gate
        // (that is `tests/svd_rank_convergence_lif.rs`), but every production
        // compression logs it.
        log::info!(
            "compress_global(total_rank={total_rank}, max_rank={max_rank}): rank {}, \
             max relative reconstruction error {:.3e}",
            svd.rank(),
            svd.max_relative_error(epmat)
        );
        svd
    }

    /// Decompose each band pair through its smaller `M M†` Gram matrix.
    pub fn compress(epmat: &EpmatWp, tol: f64, max_rank: usize) -> Self {
        assert!(tol > 0.0 && tol.is_finite());
        assert!(max_rank > 0);
        let nrow = epmat.nrr_k;
        let ncol = epmat.nrr_g * epmat.nmodes;
        assert!(nrow <= ncol, "M M† is only smaller when nrr_k <= nrr_g*nmodes");

        let npair = epmat.nbnd * epmat.nbnd;
        let mut pair_offsets = Vec::with_capacity(npair + 1);
        let mut s = Vec::with_capacity(npair * max_rank);
        let mut u = Vec::with_capacity(npair * max_rank * nrow);
        let mut v = Vec::with_capacity(npair * max_rank * ncol);
        pair_offsets.push(0);

        for n in 0..epmat.nbnd {
            for m in 0..epmat.nbnd {
                let mut data = Vec::with_capacity(nrow * ncol);
                for rp in 0..epmat.nrr_g {
                    for a in 0..epmat.nmodes {
                        for re in 0..epmat.nrr_k {
                            data.push(epmat.g(re, rp, a, n, m));
                        }
                    }
                }
                let matrix = DMatrix::from_column_slice(nrow, ncol, &data);
                for (sigma, left, right) in leading_components(&matrix, tol, max_rank) {
                    s.push(sigma);
                    u.extend(left);
                    v.extend(right);
                }
                pair_offsets.push(s.len());
            }
        }

        Self {
            nbnd: epmat.nbnd,
            nrr_k: epmat.nrr_k,
            nmodes: epmat.nmodes,
            nrr_g: epmat.nrr_g,
            tol,
            pair_offsets,
            total_budget: None,
            s,
            u,
            v,
        }
    }

    /// The slice-wise SVD of Luo et al. (Phys. Rev. X 14, 021023): one SVD in (R_e, R_p)
    /// for every orbital pair *and* displacement, `rank` components each. Stored
    /// like the other decompositions; a component of displacement a has v = 0
    /// for the others.
    pub fn compress_slices(epmat: &EpmatWp, tol: f64, rank: usize) -> Self {
        assert!(tol > 0.0 && tol.is_finite() && rank > 0);
        let (nb, nm, nrow, nrp) = (epmat.nbnd, epmat.nmodes, epmat.nrr_k, epmat.nrr_g);
        let slices: Vec<_> = (0..nb * nb * nm)
            .into_par_iter()
            .map(|slice| {
                let (pair, a) = (slice / nm, slice % nm);
                let matrix =
                    DMatrix::from_fn(nrow, nrp, |re, rp| epmat.g(re, rp, a, pair / nb, pair % nb));
                leading_components(&matrix, tol, rank)
            })
            .collect();
        let (mut pair_offsets, mut s, mut u, mut v) = (vec![0], vec![], vec![], vec![]);
        for pair in slices.chunks_exact(nm) {
            let mut components: Vec<_> =
                pair.iter().enumerate().flat_map(|(a, c)| c.iter().map(move |c| (a, c))).collect();
            // Descending within a pair, like `compress`.
            components.sort_by(|x, y| y.1.0.total_cmp(&x.1.0));
            for (a, (sigma, left, right)) in components {
                s.push(*sigma);
                u.extend_from_slice(left);
                for &value in right {
                    v.extend((0..nm).map(|b| if a == b { value } else { Cf::new(0.0, 0.0) }));
                }
            }
            pair_offsets.push(s.len());
        }
        let svd = Self {
            nbnd: nb,
            nrr_k: nrow,
            nmodes: nm,
            nrr_g: nrp,
            tol,
            pair_offsets,
            total_budget: None,
            s,
            u,
            v,
        };
        log::info!(
            "compress_slices(rank={rank}): {} components, squared relative error {:.3e}",
            svd.rank(),
            svd.squared_error(epmat)
        );
        svd
    }

    /// ‖g − ĝ‖²/‖g‖² of the Wannier tensor: the weight of the singular values
    /// left out (u and v are orthonormal within every matrix decomposed).
    pub fn squared_error(&self, epmat: &EpmatWp) -> f64 {
        let total: f64 = epmat.data.iter().map(|z| z.norm_sqr()).sum();
        1.0 - self.s.iter().map(|s| s * s).sum::<f64>() / total
    }

    /// Keep the globally largest singular values while preserving pair-local
    /// order. Borrows `self` and copies only the kept components, so sweeping
    /// several budgets from one decomposition never clones the full tensor.
    pub fn truncate_global(&self, total_rank: usize) -> Self {
        let mut components = Vec::with_capacity(self.rank());
        for (pair, range) in self.pair_offsets.windows(2).enumerate() {
            // The per-pair-prefix rebuild below is only correct because
            // `compress` stores each pair's σ in descending order.
            debug_assert!(
                self.s[range[0]..range[1]].windows(2).all(|w| w[0] >= w[1]),
                "within-pair singular values must be non-increasing"
            );
            for component in range[0]..range[1] {
                components.push((pair, component, self.s[component]));
            }
        }
        components.sort_by(|a, b| {
            b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)).then_with(|| a.1.cmp(&b.1))
        });

        let mut pair_ranks = vec![0; self.pair_offsets.len() - 1];
        for &(pair, _, _) in components.iter().take(total_rank) {
            pair_ranks[pair] += 1;
        }

        let ncol = self.nrr_g * self.nmodes;
        let mut pair_offsets = Vec::with_capacity(self.pair_offsets.len());
        let mut s = Vec::with_capacity(total_rank.min(self.rank()));
        let mut u = Vec::with_capacity(s.capacity() * self.nrr_k);
        let mut v = Vec::with_capacity(s.capacity() * ncol);
        pair_offsets.push(0);
        for (pair, rank) in pair_ranks.into_iter().enumerate() {
            let start = self.pair_offsets[pair];
            let end = start + rank;
            s.extend_from_slice(&self.s[start..end]);
            u.extend_from_slice(&self.u[start * self.nrr_k..end * self.nrr_k]);
            v.extend_from_slice(&self.v[start * ncol..end * ncol]);
            pair_offsets.push(s.len());
        }
        Self {
            nbnd: self.nbnd,
            nrr_k: self.nrr_k,
            nmodes: self.nmodes,
            nrr_g: self.nrr_g,
            tol: self.tol,
            pair_offsets,
            total_budget: Some(total_rank),
            s,
            u,
            v,
        }
    }

    pub fn rank(&self) -> usize {
        self.s.len()
    }

    pub fn pair_range(&self, n: usize, m: usize) -> Range<usize> {
        let pair = n * self.nbnd + m;
        self.pair_offsets[pair]..self.pair_offsets[pair + 1]
    }

    pub fn pair_ranks(&self) -> Vec<usize> {
        self.pair_offsets.windows(2).map(|w| w[1] - w[0]).collect()
    }

    pub fn u_at(&self, component: usize, re: usize) -> Cf {
        self.u[component * self.nrr_k + re]
    }

    pub fn v_at(&self, component: usize, rp: usize, a: usize) -> Cf {
        self.v[(component * self.nrr_g + rp) * self.nmodes + a]
    }

    pub fn reconstruct(&self, re: usize, rp: usize, a: usize, n: usize, m: usize) -> Cf {
        self.pair_range(n, m).map(|g| self.s[g] * self.u_at(g, re) * self.v_at(g, rp, a)).sum()
    }

    /// Largest element error relative to the largest input element.
    pub fn max_relative_error(&self, epmat: &EpmatWp) -> f64 {
        assert_eq!(
            (self.nbnd, self.nrr_k, self.nmodes, self.nrr_g),
            (epmat.nbnd, epmat.nrr_k, epmat.nmodes, epmat.nrr_g)
        );
        let ncol = self.nrr_g * self.nmodes;
        let scale = epmat.data.iter().map(|z| z.norm()).fold(0.0, f64::max);
        let mut worst: f64 = 0.0;
        for n in 0..self.nbnd {
            for m in 0..self.nbnd {
                let range = self.pair_range(n, m);
                let rank = range.len();
                let mut left = DMatrix::from_column_slice(
                    self.nrr_k,
                    rank,
                    &self.u[range.start * self.nrr_k..range.end * self.nrr_k],
                );
                for (column, g) in range.clone().enumerate() {
                    left.column_mut(column).scale_mut(self.s[g]);
                }
                let right = DMatrix::from_row_slice(
                    rank,
                    ncol,
                    &self.v[range.start * ncol..range.end * ncol],
                );
                let reconstructed = left * right;
                for rp in 0..self.nrr_g {
                    for a in 0..self.nmodes {
                        for re in 0..self.nrr_k {
                            let error = (reconstructed[(re, rp * self.nmodes + a)]
                                - epmat.g(re, rp, a, n, m))
                            .norm()
                                / scale;
                            worst = worst.max(error);
                        }
                    }
                }
            }
        }
        worst
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        std::fs::write(path, serde_json::to_vec(self)?)?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gram_svd_reconstructs_a_small_tensor() {
        let epmat = EpmatWp {
            nbnd: 1,
            nrr_k: 3,
            nmodes: 1,
            nrr_g: 4,
            // 3x4, column-major, rank two.
            data: vec![
                Cf::new(1.0, 0.0),
                Cf::new(2.0, 1.0),
                Cf::new(0.0, 1.0),
                Cf::new(2.0, 0.0),
                Cf::new(4.0, 2.0),
                Cf::new(0.0, 2.0),
                Cf::new(0.0, 1.0),
                Cf::new(1.0, 0.0),
                Cf::new(1.0, 1.0),
                Cf::new(1.0, 1.0),
                Cf::new(3.0, 1.0),
                Cf::new(1.0, 2.0),
            ],
        };
        let svd = EphSvd::compress_global(&epmat, 1e-7, MAX_RANK, 4);
        assert_eq!(svd.pair_ranks(), vec![2]);
        assert!(svd.max_relative_error(&epmat) < 1e-10);
    }

    #[test]
    fn slices_are_decomposed_separately() {
        // Two displacements, each of rank one with its own R_e vector: one
        // component per slice is exact, one per orbital pair is not.
        let (nrr_k, nmodes, nrr_g) = (2, 2, 3);
        let left = [[Cf::new(1.0, 1.0), Cf::new(2.0, 0.0)], [Cf::new(0.0, 1.0), Cf::new(3.0, 0.0)]];
        let mut data = vec![];
        for rp in 0..nrr_g {
            for u in &left {
                data.extend(u.iter().map(|u| u * Cf::new(1.0 + rp as f64, 0.5)));
            }
        }
        let epmat = EpmatWp { nbnd: 1, nrr_k, nmodes, nrr_g, data };
        let svd = EphSvd::compress_slices(&epmat, 1e-7, 1);
        assert_eq!(svd.pair_ranks(), vec![2]);
        assert!(svd.s[0] >= svd.s[1]);
        assert!(svd.max_relative_error(&epmat) < 1e-10);
        assert!(svd.squared_error(&epmat).abs() < 1e-10);
        let pair = EphSvd::compress(&epmat, 1e-7, 1);
        let lost: f64 = (0..epmat.data.len())
            .map(|i| {
                let (re, a, rp) = (i % nrr_k, i / nrr_k % nmodes, i / nrr_k / nmodes);
                (pair.reconstruct(re, rp, a, 0, 0) - epmat.g(re, rp, a, 0, 0)).norm_sqr()
            })
            .sum();
        let total: f64 = epmat.data.iter().map(|z| z.norm_sqr()).sum();
        assert!(lost > 1e-3 * total);
        assert!((pair.squared_error(&epmat) - lost / total).abs() < 1e-10);
    }

    #[test]
    fn global_truncation_keeps_the_largest_singular_values() {
        let svd = EphSvd {
            nbnd: 2,
            nrr_k: 1,
            nmodes: 1,
            nrr_g: 1,
            tol: 1e-6,
            pair_offsets: vec![0, 2, 4, 6, 8],
            total_budget: None,
            s: vec![9.0, 2.0, 8.0, 7.0, 6.0, 1.0, 5.0, 3.0],
            u: vec![Cf::new(1.0, 0.0); 8],
            v: vec![Cf::new(1.0, 0.0); 8],
        };
        let mut expected = svd.s.clone();
        expected.sort_by(|a, b| b.total_cmp(a));
        expected.truncate(5);

        let truncated = svd.truncate_global(5);
        let mut actual = truncated.s.clone();
        actual.sort_by(|a, b| b.total_cmp(a));
        assert_eq!(actual, expected);
        assert_eq!(truncated.rank(), 5);
        assert_eq!(truncated.pair_ranks(), vec![1, 2, 1, 1]);
        assert_eq!(truncated.total_budget, Some(5));
        assert_eq!(svd.total_budget, None);
    }

    #[test]
    fn cache_round_trip() {
        let svd = EphSvd {
            nbnd: 1,
            nrr_k: 1,
            nmodes: 1,
            nrr_g: 1,
            tol: 1e-6,
            pair_offsets: vec![0, 1],
            total_budget: None,
            s: vec![2.0],
            u: vec![Cf::new(0.0, 1.0)],
            v: vec![Cf::new(1.0, 0.0)],
        };
        let path = std::env::temp_dir().join("rmc-eph-svd-test.json");
        svd.save(&path).unwrap();
        assert_eq!(svd, EphSvd::load(&path).unwrap());
        std::fs::remove_file(path).ok();
    }
}
