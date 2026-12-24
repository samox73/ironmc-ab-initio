//! Momentum-conserving CP (MCP) factor tables for the short-range vertex
//! (Luo, Seshan, Le, Bernardi, arXiv:2611.36608, Eq. 2), contracted onto one
//! band and onto phonon branches:
//!
//! g_S(k,q,ν) = Σ_γ [ a_γ*(k+q) b_γ(q,ν) c_γ(k) + c_γ*(k+q) b̃_γ(q,ν) a_γ(k) ]
//!
//! The second term is the paper's "+H.c."; the vertex is Hermitian,
//! g_S(k,q,ν) = g_S*(k+q,−q,ν), when b̃_γ(q,ν) = b_γ*(−q,ν).
//!
//! Factors come from
//! - [`McpTable::synthetic`]: cost and memory tests (`examples/mcp_bench.rs`);
//! - `notebooks/mcp_fit.py apply`, read by [`McpTable::load_raw`]: factors on
//!   the grid of a vertex dump (accuracy tests, `examples/mcp_accuracy.rs`);
//! - [`McpTable::build`]: a table on any grid from a [`SmoothFit`], the
//!   production route (`mcp-table` subcommand);
//! - [`RawMcp`]: a fit of the uncompressed tensor, tabulated on any grid.
//!
//! `build` in formulas. The electron factors are Fourier series in the
//! orbital basis, with U the CBM eigenvector and R lattice vectors:
//!   a_γ(k) = Σ_i U_i(k) Σ_R e^{2πi k·R} α_γ(i,R),   c likewise with ζ.
//! The phonon factors are not parametrised. For each q they are the
//! least-squares solution against the uncompressed short-range vertex on a
//! subgrid K of electron momenta: with the row
//!   D_k = (a_γ*(k+q) c_γ(k), c_γ*(k+q) a_γ(k))_γ   (length 2·rank)
//! and d = (b, b̃),
//!   (Σ_{k∈K} D_k† D_k) d(q,ν) = Σ_{k∈K} D_k† g_S(k,q,ν).
//! The target is the direct Wannier sum, no SVD (as `DirectVertex`, in the
//! mode basis and band gauge of the base table):
//!   g_S(k,q,ν) = Ry Σ_n U_n*(k+q) Σ_a E_νa(q) Σ_Rp e^{2πi q·Rp} h_k(Rp,a,n),
//!   h_k(Rp,a,n) = Σ_{Re,m} e^{2πi k·Re} U_m(k) g(Re,Rp,a,n,m) / (d_e d_p),
//! with E the quantised phonon eigenvectors and d_e, d_p the Wigner-Seitz
//! degeneracies. h_k is tabulated once for k ∈ K.

use crate::epw::{Crystal, EpmatWp, EpwData, Wigner};
use crate::factors::{FactorModel, NativeMcp, ShortVertex};
use crate::longrange::{g_long_cart, project_cartesian_branches, quantized_eigenvectors};
use crate::reconstruct::{RY_TO_EV, interpolate_d_polar, phase};
use crate::vertex_table::{VertexTable, read_complex_f32};
use nalgebra::DMatrix;
use num_complex::{Complex, Complex64};
use rayon::prelude::*;
use std::f64::consts::TAU;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::Instant;

type Cf = Complex64;
type C32 = Complex<f32>;
pub(crate) type BuildResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// File of a table: magic, then grid_n, nmodes, rank as u64, then `etab` and
/// `ptab` as little-endian f32 pairs.
const TABLE_MAGIC: &[u8; 8] = b"RMCMCPT1";
const TABLE_HEADER: u64 = 32;
/// File of a [`SmoothFit`].
const FIT_MAGIC: &[u8; 8] = b"RMCMCPF1";
/// Ridge on the normal matrix, relative to its mean diagonal (`mcp_fit.py`).
const RIDGE: f64 = 1e-10;
/// Phonon momenta solved together, so the tabulated h_k is streamed once per
/// block and not once per q; 32 phase vectors fit in the L2 cache.
const Q_BLOCK: usize = 32;

/// Fit parameters of smooth electron factors, written by
/// `notebooks/mcp_fit.py export`: magic, then rank, number of lattice vectors
/// and number of orbitals as u64, the vectors as i64 triples, then α and ζ as
/// complex f64, all little-endian.
#[derive(Clone, Debug)]
pub struct SmoothFit {
    pub rank: usize,
    pub nbnd: usize,
    /// Lattice vectors R in integer multiples of the primitive vectors.
    pub vectors: Vec<[i64; 3]>,
    /// α_γ(i,R) at flat index `(r*nbnd + i)*rank + γ`.
    pub alpha: Vec<Cf>,
    /// ζ_γ(i,R), same layout.
    pub zeta: Vec<Cf>,
}

impl SmoothFit {
    pub fn load(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        let bad = || std::io::Error::other("not an MCP fit file (`mcp_fit.py export` writes one)");
        if bytes.len() < 32 || &bytes[..8] != FIT_MAGIC {
            return Err(bad());
        }
        let int = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        let (rank, nvec, nbnd) = (int(8) as usize, int(16) as usize, int(24) as usize);
        let coeffs = nvec * nbnd * rank;
        if bytes.len() != 32 + nvec * 24 + 2 * coeffs * 16 {
            return Err(bad());
        }
        let vectors =
            (0..nvec).map(|r| [0, 1, 2].map(|axis| int(32 + (r * 3 + axis) * 8) as i64)).collect();
        let complex = |start: usize| {
            (0..coeffs)
                .map(|i| {
                    let at = start + i * 16;
                    Cf::new(f64::from_bits(int(at)), f64::from_bits(int(at + 8)))
                })
                .collect::<Vec<_>>()
        };
        let alpha = complex(32 + nvec * 24);
        let zeta = complex(32 + nvec * 24 + coeffs * 16);
        Ok(Self { rank, nbnd, vectors, alpha, zeta })
    }
}

/// Σ_t (hr + i·hi)[t] · (pr + i·pi)[t], the inner loop of the build. Four
/// lanes: a plain float sum is not reordered by the compiler, so it would not
/// vectorise. No fused multiply-add is generated, so both paths give the same bits.
fn dot_split(hr: &[f64], hi: &[f64], pr: &[f64], pi: &[f64]) -> Cf {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected on this CPU.
        return unsafe { dot_split_avx2(hr, hi, pr, pi) };
    }
    dot_split_lanes(hr, hi, pr, pi)
}

/// [`dot_split_lanes`] compiled for AVX2, so one lane array is one register.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn dot_split_avx2(hr: &[f64], hi: &[f64], pr: &[f64], pi: &[f64]) -> Cf {
    dot_split_lanes(hr, hi, pr, pi)
}

#[inline(always)]
fn dot_split_lanes(hr: &[f64], hi: &[f64], pr: &[f64], pi: &[f64]) -> Cf {
    let (mut re, mut im) = ([0.0; 4], [0.0; 4]);
    let [hr4, hi4, pr4, pi4] = [hr, hi, pr, pi].map(|x| x.as_chunks::<4>().0);
    let chunks = hr4.iter().zip(hi4).zip(pr4).zip(pi4);
    for (((hr, hi), pr), pi) in chunks {
        for lane in 0..4 {
            re[lane] += hr[lane] * pr[lane] - hi[lane] * pi[lane];
            im[lane] += hr[lane] * pi[lane] + hi[lane] * pr[lane];
        }
    }
    let (mut re, mut im) = (re.iter().sum::<f64>(), im.iter().sum::<f64>());
    for t in hr.len() / 4 * 4..hr.len() {
        re += hr[t] * pr[t] - hi[t] * pi[t];
        im += hr[t] * pi[t] + hi[t] * pr[t];
    }
    Cf::new(re, im)
}

pub(crate) fn le_bytes(values: &[Complex<f32>]) -> Vec<u8> {
    values.iter().flat_map(|z| [z.re.to_le_bytes(), z.im.to_le_bytes()]).flatten().collect()
}

/// A compressed form whose phonon factors are solved for each q against the
/// uncompressed vertex, given its electron factors on the grid: MCP here, the
/// fitted SVD and Tucker forms in [`crate::fitted`].
pub(crate) trait PhononSolve: Sync {
    /// Length of a design row D_k.
    fn columns(&self) -> usize;
    /// Numbers stored per q.
    fn width(&self) -> usize;
    /// Electron momenta needed to fix the unknowns.
    fn min_momenta(&self) -> usize;
    /// D_k(q), with `kp` the flat index of k+q: g_S(k,q,ν) ≈ Σ_c D_k[c] d(c,ν).
    fn row(&self, base: &VertexTable, k: usize, kp: usize, d: &mut [Cf]);
    /// Solve for the stored numbers `out` of one q, from the upper triangle of
    /// Σ_k D_k† D_k, from Σ_k D_k† g_S `[c][ν]`, and E `[ν][a]`. `None` if the
    /// normal matrix is not positive definite.
    fn solve(&self, gram: &[Cf], rhs: &[Cf], evec: &[Cf], out: &mut [C32]) -> Option<()>;
}

/// Solution of the normal equations with the ridge of `mcp_fit.py`; `gram` is
/// `dim`² with the upper triangle filled, `rhs` has `dim` rows.
pub(crate) fn solve_normal(gram: &[Cf], rhs: &[Cf], dim: usize) -> Option<DMatrix<Cf>> {
    let ridge = RIDGE * (0..dim).map(|i| gram[i * dim + i].re).sum::<f64>() / dim as f64;
    let matrix = DMatrix::from_fn(dim, dim, |i, l| {
        if i == l {
            gram[i * dim + i] + ridge
        } else if i < l {
            gram[i * dim + l]
        } else {
            gram[l * dim + i].conj()
        }
    });
    Some(matrix.cholesky()?.solve(&DMatrix::from_row_slice(dim, rhs.len() / dim, rhs)))
}

/// MCP for given electron factors (`etab` layout): d = (b, b̃).
struct McpSolve<'a> {
    etab: &'a [C32],
    rank: usize,
    nmodes: usize,
}

impl PhononSolve for McpSolve<'_> {
    fn columns(&self) -> usize {
        2 * self.rank
    }
    fn width(&self) -> usize {
        2 * self.rank * self.nmodes
    }
    fn min_momenta(&self) -> usize {
        2 * self.rank
    }
    fn row(&self, _base: &VertexTable, k: usize, kp: usize, d: &mut [Cf]) {
        let (rank, dim) = (self.rank, 2 * self.rank);
        let factor = |k: usize, i: usize| f64c(self.etab[k * dim + i]);
        for gamma in 0..rank {
            d[gamma] = factor(kp, 2 * gamma).conj() * factor(k, 2 * gamma + 1);
            d[rank + gamma] = factor(kp, 2 * gamma + 1).conj() * factor(k, 2 * gamma);
        }
    }
    fn solve(&self, gram: &[Cf], rhs: &[Cf], _evec: &[Cf], out: &mut [C32]) -> Option<()> {
        let rank = self.rank;
        let solution = solve_normal(gram, rhs, 2 * rank)?;
        for (nu, out) in out.chunks_exact_mut(2 * rank).enumerate() {
            for gamma in 0..rank {
                out[2 * gamma] = f32c(solution[(gamma, nu)]);
                out[2 * gamma + 1] = f32c(solution[(rank + gamma, nu)]);
            }
        }
        Some(())
    }
}

/// What [`McpTable::build`] needs besides the fit.
pub struct BuildInputs<'a> {
    pub epw: &'a EpwData,
    pub crystal: &'a Crystal,
    pub wigner: &'a Wigner,
    pub epmat: &'a EpmatWp,
    /// Table on the target grid: its eigenvectors, phonon branches and
    /// long-range vertex are the ones the run will use.
    pub base: &'a VertexTable,
}

impl BuildInputs<'_> {
    /// h_k(Rp,a,n) for the k in `ks`, as real and imaginary parts at flat
    /// index `((kk*nmodes + a)*nbnd + n)*nrr_g + rp`.
    fn ket_contracted(&self, ks: &[usize]) -> (Vec<f64>, Vec<f64>) {
        let (epw, wigner, base) = (self.epw, self.wigner, self.base);
        let (nb, nm, nre, nrp) = (epw.nbnd, epw.nmodes, epw.nrr_k, epw.nrr_g);
        let per_k = nm * nb * nrp;
        let (mut h_re, mut h_im) = (vec![0.0; ks.len() * per_k], vec![0.0; ks.len() * per_k]);
        h_re.par_chunks_mut(per_k).zip(h_im.par_chunks_mut(per_k)).zip(ks).for_each(
            |((h_re, h_im), &k)| {
                let (point, u) = (base.point(k), &base.cbm_evec[k * nb..(k + 1) * nb]);
                // w[re][m][n] = e^{2πi k·Re} U_m(k) / d_e, in the order of `EpmatWp::g`.
                let mut w = vec![Cf::new(0.0, 0.0); nre * nb * nb];
                for re in 0..nre {
                    let p = phase(point, wigner.k.irvec[re]);
                    for m in 0..nb {
                        for n in 0..nb {
                            let de = wigner.k.ndegen(re, n, m);
                            if de > 0 {
                                w[(re * nb + m) * nb + n] = p * u[m] / de as f64;
                            }
                        }
                    }
                }
                let mut sum = vec![Cf::new(0.0, 0.0); nb];
                for rp in 0..nrp {
                    for a in 0..nm {
                        let dp = wigner.g.ndegen(rp, 0, a / 3);
                        if dp <= 0 {
                            continue;
                        }
                        sum.fill(Cf::new(0.0, 0.0));
                        for re in 0..nre {
                            for m in 0..nb {
                                for n in 0..nb {
                                    sum[n] +=
                                        w[(re * nb + m) * nb + n] * self.epmat.g(re, rp, a, n, m);
                                }
                            }
                        }
                        for n in 0..nb {
                            h_re[(a * nb + n) * nrp + rp] = sum[n].re / dp as f64;
                            h_im[(a * nb + n) * nrp + rp] = sum[n].im / dp as f64;
                        }
                    }
                }
            },
        );
        (h_re, h_im)
    }

    /// Relative Frobenius error of `kernel` against the direct vertex, over
    /// `samples` electron momenta with 32 phonon momenta q ≠ 0 each, all
    /// pseudo-random on the grid. Unlike the residual of the solve, this
    /// includes momenta the phonon factors were not solved on.
    pub fn direct_error(&self, kernel: &dyn ShortVertex, samples: usize) -> f64 {
        let (epw, base) = (self.epw, self.base);
        let (nb, nm, nrp, nk) = (epw.nbnd, epw.nmodes, epw.nrr_g, base.len());
        let (error, norm) = (0..samples)
            .into_par_iter()
            .map(|sample| {
                let k = (splitmix64(sample as u64) % nk as u64) as usize;
                let (h_re, h_im) = self.ket_contracted(&[k]);
                let (mut error, mut norm) = (0.0, 0.0);
                for draw in 0..32 {
                    let q =
                        1 + (splitmix64(!((sample * 32 + draw) as u64)) % (nk as u64 - 1)) as usize;
                    let (point, kp) = (base.point(q), base.wrap_add(k, q));
                    let (p_re, p_im): (Vec<f64>, Vec<f64>) = (self.wigner.g.irvec.iter())
                        .map(|&r| phase(point, r))
                        .map(|p| (p.re, p.im))
                        .unzip();
                    let phonons = interpolate_d_polar(epw, self.crystal, self.wigner, point);
                    let evec =
                        quantized_eigenvectors(self.crystal, &phonons, base.phfreq_cutoff_ev);
                    let bra = &base.cbm_evec[kp * nb..(kp + 1) * nb];
                    let cart: Vec<Cf> = (0..nm)
                        .map(|a| {
                            (0..nb)
                                .map(|n| {
                                    let row = (a * nb + n) * nrp..(a * nb + n + 1) * nrp;
                                    bra[n].conj()
                                        * dot_split(&h_re[row.clone()], &h_im[row], &p_re, &p_im)
                                })
                                .sum()
                        })
                        .collect();
                    for nu in 0..nm {
                        let target: Cf =
                            (0..nm).map(|a| cart[a] * evec[nu * nm + a]).sum::<Cf>() * RY_TO_EV;
                        error += (kernel.short(base, k, kp, q, nu) - target).norm_sqr();
                        norm += target.norm_sqr();
                    }
                }
                (error, norm)
            })
            .reduce(|| (0.0, 0.0), |x, y| (x.0 + y.0, x.1 + y.1));
        (error / norm).sqrt()
    }

    /// The phonon factors of `form` for the phonon momenta `q0..`, one per
    /// `form.width()` entries of `rows`.
    fn solve_block(
        &self,
        form: &dyn PhononSolve,
        ks: &[usize],
        (h_re, h_im): (&[f64], &[f64]),
        q0: usize,
        rows: &mut [Complex<f32>],
    ) -> Result<(), String> {
        let (epw, base) = (self.epw, self.base);
        let (nb, nm, nrp, nkk, dim) = (epw.nbnd, epw.nmodes, epw.nrr_g, ks.len(), form.columns());
        let nq = rows.len() / form.width();
        let zero = Cf::new(0.0, 0.0);

        // Phases e^{2πi q·Rp} and quantised eigenvectors E[ν][a] per q.
        let (mut p_re, mut p_im) = (vec![0.0; nq * nrp], vec![0.0; nq * nrp]);
        let mut evec = Vec::with_capacity(nq);
        for j in 0..nq {
            let point = base.point(q0 + j);
            for (rp, &r) in self.wigner.g.irvec.iter().enumerate() {
                let p = phase(point, r);
                (p_re[j * nrp + rp], p_im[j * nrp + rp]) = (p.re, p.im);
            }
            let phonons = interpolate_d_polar(epw, self.crystal, self.wigner, point);
            // The mode basis must be the base table's, or MCP short part and
            // tabulated long part would be in different bases. Spot check.
            if (q0 + j).is_multiple_of(251) {
                let long = project_cartesian_branches(
                    self.crystal,
                    &phonons,
                    &g_long_cart(self.crystal, epw, point),
                    base.phfreq_cutoff_ev,
                );
                let stored = &base.long_ev[(q0 + j) * nm..(q0 + j + 1) * nm];
                if long
                    .iter()
                    .zip(stored)
                    .any(|(new, old)| (new - old).norm() > 1e-9 + 1e-6 * old.norm())
                {
                    return Err(format!(
                        "phonon branches at q index {} differ from the base table's; it was built from other inputs or code",
                        q0 + j
                    ));
                }
            }
            evec.push(quantized_eigenvectors(self.crystal, &phonons, base.phfreq_cutoff_ev));
        }

        // s[kk][a*nb + n][j] = Σ_Rp e^{2πi q_j·Rp} h_k(Rp,a,n); j innermost, so
        // the results of one row of h are written next to each other.
        let per_k = nm * nb;
        let mut s = vec![zero; nq * nkk * per_k];
        for row in 0..nkk * per_k {
            let (hr, hi) = (&h_re[row * nrp..(row + 1) * nrp], &h_im[row * nrp..(row + 1) * nrp]);
            for j in 0..nq {
                s[row * nq + j] =
                    dot_split(hr, hi, &p_re[j * nrp..(j + 1) * nrp], &p_im[j * nrp..(j + 1) * nrp]);
            }
        }

        let (mut d, mut target) = (vec![zero; dim], vec![zero; nm]);
        for j in 0..nq {
            let q = q0 + j;
            // Normal matrix (upper triangle) and right-hand sides.
            let (mut gram, mut rhs) = (vec![zero; dim * dim], vec![zero; dim * nm]);
            for (kk, &k) in ks.iter().enumerate() {
                let kp = base.wrap_add(k, q);
                form.row(base, k, kp, &mut d);
                let bra = &base.cbm_evec[kp * nb..(kp + 1) * nb];
                target.fill(zero);
                for a in 0..nm {
                    let cart: Cf =
                        (0..nb).map(|n| bra[n].conj() * s[((kk * nm + a) * nb + n) * nq + j]).sum();
                    for nu in 0..nm {
                        target[nu] += cart * evec[j][nu * nm + a] * RY_TO_EV;
                    }
                }
                for i in 0..dim {
                    let di = d[i].conj();
                    for l in i..dim {
                        gram[i * dim + l] += di * d[l];
                    }
                    for nu in 0..nm {
                        rhs[i * nm + nu] += di * target[nu];
                    }
                }
            }
            form.solve(&gram, &rhs, &evec[j], &mut rows[j * form.width()..][..form.width()])
                .ok_or_else(|| format!("normal matrix at q index {q} is not positive definite"))?;
        }
        Ok(())
    }

    /// Write a table to `out`: `prefix` (header and electron factors), then the
    /// phonon factors of `form`, solved on the `k_grid`³ subgrid of electron
    /// momenta; `k_grid` must divide the grid. The file grows in order of q as
    /// `<out>.partial`, so a build that was killed continues where it stopped
    /// when started again.
    pub(crate) fn write_table(
        &self,
        form: &dyn PhononSolve,
        k_grid: usize,
        prefix: Vec<u8>,
        out: &Path,
    ) -> BuildResult<()> {
        let (n, nk, width) = (self.base.grid_n, self.base.len(), form.width());
        if k_grid == 0 || !n.is_multiple_of(k_grid) {
            return Err(format!("--k-grid {k_grid} does not divide the grid {n}").into());
        }
        if k_grid.pow(3) < form.min_momenta() {
            return Err(format!(
                "{} electron momenta are fewer than the {} needed; raise --k-grid",
                k_grid.pow(3),
                form.min_momenta()
            )
            .into());
        }
        let stride = n / k_grid;
        let ks: Vec<usize> = (0..k_grid.pow(3))
            .map(|i| ((i / (k_grid * k_grid) * n + i / k_grid % k_grid) * n + i % k_grid) * stride)
            .collect();
        let started = Instant::now();
        let tables = self.ket_contracted(&ks);
        log::info!(
            "vertex table: grid {n}, {} electron momenta per solve, {} unknowns or fewer; Wannier \
             contraction took {:.0} s",
            ks.len(),
            form.columns(),
            started.elapsed().as_secs_f64()
        );

        // Header and electron factors, or the state a killed run left.
        let partial = out.with_extension("partial");
        let (ptab_start, q_bytes) = (prefix.len() as u64, (width * 8) as u64);
        let mut file =
            File::options().read(true).write(true).create(true).truncate(false).open(&partial)?;
        let stored_len = file.metadata()?.len();
        let mut stored = vec![0; stored_len.min(ptab_start) as usize];
        file.read_exact_at(&mut stored, 0)?;
        if stored[..] != prefix[..stored.len()] {
            return Err(format!(
                "{} was started with another fit or grid; delete it to start over",
                partial.display()
            )
            .into());
        }
        let mut done = (stored_len.saturating_sub(ptab_start) / q_bytes) as usize;
        if stored_len < ptab_start {
            file.write_all_at(&prefix, 0)?;
        } else if done > 0 {
            log::info!("continuing {}: {done} of {nk} phonon momenta are done", partial.display());
        }
        drop((prefix, stored));
        file.set_len(ptab_start + done as u64 * q_bytes)?;
        file.seek(SeekFrom::End(0))?;

        // Phonon factors, in chunks that are written as they finish.
        let chunk_q = Q_BLOCK * 8 * rayon::current_num_threads();
        let (started, first) = (Instant::now(), done);
        while done < nk {
            let hi = (done + chunk_q).min(nk);
            let mut chunk = vec![Complex::new(0.0, 0.0); (hi - done) * width];
            chunk.par_chunks_mut(Q_BLOCK * width).enumerate().try_for_each(|(block, rows)| {
                let q0 = done + block * Q_BLOCK;
                self.solve_block(form, &ks, (&tables.0, &tables.1), q0, rows)
            })?;
            file.write_all(&le_bytes(&chunk))?;
            file.sync_data()?;
            done = hi;
            let rate = (done - first) as f64 / started.elapsed().as_secs_f64();
            log::info!(
                "phonon factors: {done}/{nk} momenta ({:.0}%), {rate:.0} per second, about {:.1} min left",
                done as f64 * 100.0 / nk as f64,
                (nk - done) as f64 / rate / 60.0
            );
        }
        drop(file);
        std::fs::rename(&partial, out)?;
        Ok(())
    }
}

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

/// Σ_γ a*(k+q) b c(k) + c*(k+q) b̃ a(k), rows of pairs (a, c), (a, c), (b, b̃).
fn mcp_sum(e_k: &[[C32; 2]], e_kp: &[[C32; 2]], p: &[[C32; 2]]) -> Cf {
    let mut out = Cf::new(0.0, 0.0);
    for ((&[a_k, c_k], &[a_kp, c_kp]), &[b, bt]) in e_k.iter().zip(e_kp).zip(p) {
        out += f64c(a_kp).conj() * f64c(b) * f64c(c_k) + f64c(c_kp).conj() * f64c(bt) * f64c(a_k);
    }
    out
}

/// [`mcp_sum`] with AVX2: the two products of one γ side by side, in the same
/// order of operations, so the bits are the same.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn mcp_sum_avx2(e_k: &[[C32; 2]], e_kp: &[[C32; 2]], p: &[[C32; 2]]) -> Cf {
    use std::arch::x86_64::*;
    // SAFETY: one element is two `repr(C)` (re, im) f32 pairs = 4 floats.
    let load = |z: &[C32; 2]| unsafe { _mm256_cvtps_pd(_mm_loadu_ps(z.as_ptr().cast())) };
    // Two complex products x·y.
    let mul = |x: __m256d, y: __m256d| {
        _mm256_addsub_pd(
            _mm256_mul_pd(_mm256_movedup_pd(x), y),
            _mm256_mul_pd(_mm256_permute_pd(x, 0xF), _mm256_permute_pd(y, 0x5)),
        )
    };
    let conj = _mm256_setr_pd(0.0, -0.0, 0.0, -0.0);
    let mut sum = _mm_setzero_pd();
    for ((e_k, e_kp), p) in e_k.iter().zip(e_kp).zip(p) {
        // (a, c) at k → (c, a)
        let ket = _mm256_permute2f128_pd(load(e_k), load(e_k), 0x01);
        let terms = mul(mul(_mm256_xor_pd(load(e_kp), conj), load(p)), ket);
        let pair = _mm_add_pd(_mm256_castpd256_pd128(terms), _mm256_extractf128_pd(terms, 1));
        sum = _mm_add_pd(sum, pair);
    }
    let mut out = [0.0; 2];
    // SAFETY: the store writes two doubles.
    unsafe { _mm_storeu_pd(out.as_mut_ptr(), sum) };
    Cf::new(out[0], out[1])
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
    #[inline]
    pub fn short(&self, k: usize, kp: usize, q: usize, nu: usize) -> Cf {
        let w = self.rank * 2;
        let e_k = self.etab[k * w..][..w].as_chunks::<2>().0;
        let e_kp = self.etab[kp * w..][..w].as_chunks::<2>().0;
        let p = self.ptab[(q * self.nmodes + nu) * w..][..w].as_chunks::<2>().0;
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected on this CPU.
            return unsafe { mcp_sum_avx2(e_k, e_kp, p) };
        }
        mcp_sum(e_k, e_kp, p)
    }
}

impl McpTable {
    /// The electron factors (a, c) of `fit` on the grid of `base`, `etab` layout.
    pub fn electron_factors(base: &VertexTable, fit: &SmoothFit) -> Vec<Complex<f32>> {
        let (nb, rank) = (base.nbnd, fit.rank);
        assert_eq!(nb, fit.nbnd, "fit and table have different numbers of orbitals");
        let mut etab = vec![Complex::new(0.0, 0.0); base.len() * rank * 2];
        etab.par_chunks_mut(rank * 2).enumerate().for_each(|(k, row)| {
            let (point, u) = (base.point(k), &base.cbm_evec[k * nb..(k + 1) * nb]);
            let mut sums = vec![Cf::new(0.0, 0.0); rank * 2];
            for (r, &vector) in fit.vectors.iter().enumerate() {
                let p = phase(point, vector);
                for i in 0..nb {
                    let (x, at) = (p * u[i], (r * nb + i) * rank);
                    for gamma in 0..rank {
                        sums[gamma * 2] += x * fit.alpha[at + gamma];
                        sums[gamma * 2 + 1] += x * fit.zeta[at + gamma];
                    }
                }
            }
            row.iter_mut().zip(sums).for_each(|(out, sum)| *out = f32c(sum));
        });
        etab
    }

    /// Build the table of `fit` on the grid of `inputs.base` and write it to
    /// `out` (module docs for the formulas), see [`BuildInputs::write_table`].
    pub fn build(
        inputs: &BuildInputs,
        fit: &SmoothFit,
        k_grid: usize,
        out: &Path,
    ) -> BuildResult<()> {
        let base = inputs.base;
        let etab = Self::electron_factors(base, fit);
        let mut prefix = TABLE_MAGIC.to_vec();
        for value in [base.grid_n, base.nmodes, fit.rank] {
            prefix.extend((value as u64).to_le_bytes());
        }
        prefix.extend(le_bytes(&etab));
        let form = McpSolve { etab: &etab, rank: fit.rank, nmodes: base.nmodes };
        inputs.write_table(&form, k_grid, prefix, out)
    }

    /// Read a table file of [`Self::build`], or the raw factors of
    /// `mcp_fit.py apply` ([`Self::load_raw`]) if the file has no table header.
    pub fn load(path: impl AsRef<Path>, grid_n: usize, nmodes: usize) -> std::io::Result<Self> {
        let file = File::open(&path)?;
        let mut header = [0; TABLE_HEADER as usize];
        if file.read_exact_at(&mut header, 0).is_err() || &header[..8] != TABLE_MAGIC {
            return Self::load_raw(path, grid_n, nmodes);
        }
        let field =
            |i: usize| u64::from_le_bytes(header[8 + 8 * i..16 + 8 * i].try_into().unwrap());
        let rank = field(2);
        let (e_len, p_len) =
            (grid_n.pow(3) as u64 * rank * 2, (grid_n.pow(3) * nmodes) as u64 * rank * 2);
        let complete = file.metadata()?.len() == TABLE_HEADER + (e_len + p_len) * 8;
        if (field(0), field(1)) != (grid_n as u64, nmodes as u64) || !complete {
            return Err(std::io::Error::other(format!(
                "MCP table is for grid {} with {} branches (wanted: grid {grid_n}, {nmodes} branches) or is incomplete",
                field(0),
                field(1)
            )));
        }
        let read = |start: u64, len: u64| {
            read_complex_f32(&file, start, len)
                .map_err(|error| std::io::Error::other(error.to_string()))
        };
        Ok(Self {
            grid_n,
            nmodes,
            rank: rank as usize,
            etab: read(TABLE_HEADER, e_len)?,
            ptab: read(TABLE_HEADER + e_len * 8, p_len)?,
        })
    }
}

/// MCP fitted to the uncompressed tensor on the coarse grid ("raw MCP",
/// `notebooks/mcp_raw.py export`): Fourier series of the published factors,
///   A_γ(i,k) = Σ_R e^{2πi k·R} α_γ(i,R), C likewise with ζ,
///   B_γ(κα,q) = Σ_R e^{2πi q·R} β_γ(κα,R), in eV per displacement,
/// so a table on any grid needs no solve and is made at the start of a run.
pub struct RawMcp {
    /// A and C; the same file layout and use as the smooth electron factors.
    pub electron: SmoothFit,
    pub nmodes: usize,
    /// β_γ(κα,R) at flat index `(r*nmodes + κα)*rank + γ`.
    pub beta: Vec<Cf>,
}

/// File of a [`RawMcp`]: magic, then rank, number of lattice vectors, orbitals
/// and displacements as u64, the vectors as i64 triples, then α, ζ, β as
/// complex f64, all little-endian.
const RAW_MAGIC: &[u8; 8] = b"RMCMCPR1";

impl RawMcp {
    /// Whether `path` is such a file (and not an MCP table).
    pub fn is_file(path: impl AsRef<Path>) -> bool {
        let mut magic = [0; 8];
        File::open(path)
            .is_ok_and(|f| f.read_exact_at(&mut magic, 0).is_ok() && &magic == RAW_MAGIC)
    }

    pub fn load(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        let bad = || std::io::Error::other("not a raw MCP fit (`mcp_raw.py export` writes one)");
        if bytes.len() < 40 || !bytes.len().is_multiple_of(8) || &bytes[..8] != RAW_MAGIC {
            return Err(bad());
        }
        let words: Vec<u64> =
            bytes[8..].as_chunks::<8>().0.iter().map(|&w| u64::from_le_bytes(w)).collect();
        let [rank, nvec, nbnd, nmodes] = [0, 1, 2, 3].map(|i| words[i] as usize);
        let sizes = [nvec * nbnd * rank, nvec * nbnd * rank, nvec * nmodes * rank];
        if words.len() != 4 + 3 * nvec + 2 * sizes.iter().sum::<usize>() {
            return Err(bad());
        }
        let vectors = (words[4..4 + 3 * nvec].as_chunks::<3>().0.iter())
            .map(|r| r.map(|x| x as i64))
            .collect();
        let mut values = (words[4 + 3 * nvec..].as_chunks::<2>().0.iter())
            .map(|z| Cf::new(f64::from_bits(z[0]), f64::from_bits(z[1])));
        let [alpha, zeta, beta] = sizes.map(|size| values.by_ref().take(size).collect());
        Ok(Self { electron: SmoothFit { rank, nbnd, vectors, alpha, zeta }, nmodes, beta })
    }

    /// Factors as they are, for [`NativeMcp`]; `evec` from
    /// [`phonon_eigenvectors`](crate::factors::phonon_eigenvectors).
    pub fn native(&self, base: &VertexTable, evec: Vec<Cf>) -> NativeMcp {
        let (fit, nm) = (&self.electron, self.nmodes);
        let (rank, nb) = (fit.rank, fit.nbnd);
        assert_eq!((nb, nm), (base.nbnd, base.nmodes), "fit and table are of different materials");
        // Σ_R e^{2πi p·R} coef[R][x][γ] into out[γ][x][slot of the stride].
        let series =
            |p: usize, coef: &[Cf], inner: usize, slot: usize, stride: usize, out: &mut [C32]| {
                let mut sum = vec![Cf::new(0.0, 0.0); inner * rank];
                for (&vector, coef) in fit.vectors.iter().zip(coef.chunks_exact(inner * rank)) {
                    let p = phase(base.point(p), vector);
                    sum.iter_mut().zip(coef).for_each(|(sum, c)| *sum += p * c);
                }
                for x in 0..inner {
                    for gamma in 0..rank {
                        out[(gamma * inner + x) * stride + slot] = f32c(sum[x * rank + gamma]);
                    }
                }
            };
        let zero = Complex::new(0.0, 0.0);
        let mut electron = vec![zero; base.len() * rank * nb * 2];
        electron.par_chunks_mut(rank * nb * 2).enumerate().for_each(|(k, out)| {
            series(k, &fit.alpha, nb, 0, 2, out);
            series(k, &fit.zeta, nb, 1, 2, out);
        });
        // The kernel converts from Ry, like the others.
        let beta: Vec<Cf> = self.beta.iter().map(|b| b / RY_TO_EV).collect();
        let mut phonon = vec![zero; base.len() * rank * nm];
        phonon
            .par_chunks_mut(rank * nm)
            .enumerate()
            .for_each(|(q, out)| series(q, &beta, nm, 0, 1, out));
        NativeMcp { rank, electron, phonon, evec }
    }

    /// The same factors contracted with U and E beforehand.
    pub fn table(&self, base: &VertexTable, evec: &[Cf]) -> McpTable {
        let (rank, nm) = (self.electron.rank, self.nmodes);
        let etab = McpTable::electron_factors(base, &self.electron);
        let mut ptab = vec![Complex::new(0.0, 0.0); base.len() * nm * rank * 2];
        ptab.par_chunks_mut(nm * rank * 2).enumerate().for_each(|(q, rows)| {
            // B_γ(κα,q) and B_γ(κα,−q)*
            let mut b = vec![[Cf::new(0.0, 0.0); 2]; nm * rank];
            for (&vector, beta) in
                self.electron.vectors.iter().zip(self.beta.chunks_exact(nm * rank))
            {
                let p = phase(base.point(q), vector);
                for (b, beta) in b.iter_mut().zip(beta) {
                    b[0] += p * beta;
                    b[1] += p * beta.conj();
                }
            }
            for (i, out) in rows.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let (nu, gamma) = (i / rank, i % rank);
                let e = &evec[(q * nm + nu) * nm..][..nm];
                *out = [0, 1].map(|side| {
                    f32c(e.iter().enumerate().map(|(a, e)| e * b[a * rank + gamma][side]).sum())
                });
            }
        });
        McpTable { grid_n: base.grid_n, nmodes: nm, rank, etab, ptab }
    }
}

/// [`AbInitioModel`](crate::model_abinitio::AbInitioModel) with the SVD
/// short-range vertex replaced by MCP factors.
pub type McpModel = FactorModel<McpTable>;

impl ShortVertex for McpTable {
    fn short(&self, _base: &VertexTable, k: usize, kp: usize, q: usize, nu: usize) -> Cf {
        McpTable::short(self, k, kp, q, nu)
    }
    fn bytes(&self) -> usize {
        McpTable::bytes(self)
    }
    fn clear_modes_below_cutoff(&mut self, base: &VertexTable) {
        assert_eq!((self.grid_n, self.nmodes), (base.grid_n, base.nmodes));
        for (row, &omega) in self.ptab.chunks_mut(self.rank * 2).zip(&base.phonon_ev) {
            if omega <= base.phfreq_cutoff_ev {
                row.fill(Default::default());
            }
        }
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
    fn dot_split_is_the_complex_dot_product() {
        // 11 elements: two full lanes of four and a remainder.
        let z = |i: usize, s: f64| Cf::new((i as f64 * s).sin(), (i as f64 * s).cos() * 0.5);
        let (h, p): (Vec<Cf>, Vec<Cf>) = (0..11).map(|i| (z(i, 0.7), z(i, 1.3))).unzip();
        let split = |v: &[Cf]| -> (Vec<f64>, Vec<f64>) { v.iter().map(|z| (z.re, z.im)).unzip() };
        let ((hr, hi), (pr, pi)) = (split(&h), split(&p));
        let expected: Cf = h.iter().zip(&p).map(|(h, p)| h * p).sum();
        assert!((dot_split(&hr, &hi, &pr, &pi) - expected).norm() < 1e-13);
        assert!((dot_split_lanes(&hr, &hi, &pr, &pi) - expected).norm() < 1e-13);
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
    fn the_avx2_sum_has_the_bits_of_the_portable_one() {
        let row = |s: f32| -> Vec<[C32; 2]> {
            let z = |i: usize| C32::new((i as f32 * s).sin(), (i as f32 * s).cos() * 0.3);
            (0..33).map(|i| [z(2 * i), z(2 * i + 1)]).collect()
        };
        let (e_k, e_kp, p) = (row(0.7), row(1.3), row(2.1));
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was just detected.
            assert_eq!(unsafe { mcp_sum_avx2(&e_k, &e_kp, &p) }, mcp_sum(&e_k, &e_kp, &p));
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
