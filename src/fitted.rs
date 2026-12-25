//! Tables of the SVD and the Tucker form fitted to the contracted short-range
//! vertex (`notebooks/shared_fit.py`), on any grid.
//!
//!   svd     g = Σ_n U_n*(k') Σ_γ W_γn(k) V_γ(q,ν)                    ([`SharedSvd`])
//!   tucker  g = Σ_an U_n*(k') E_νa(q) Σ_β X_βan(k) v_β,at(a)(q)      ([`PreTucker`])
//!
//! The electron factors are the fit, W_γn(k) = Σ_m U_m(k) Σ_R e^{2πi k·R} ω_γn(R,m)
//! and X with the pair (β,a) in place of γ. The phonon factors are not part of
//! the fit: as for MCP they are the least-squares solution at each q against the
//! uncompressed vertex on a subgrid of electron momenta (`mcp.rs`). With
//!   y_c(k) = Σ_n U_n*(k+q) W_cn(k),   c = γ or (β,a),
//! the svd form solves (Σ_k y† y) V = Σ_k y† g_S, and the tucker form, where one
//! v serves the three directions of an atom and all branches,
//!   Σ_{a∈at, a'∈at'} M_aa' (Σ_k y†_βa y_β'a') v_β',at' = Σ_{a∈at,ν} E*_νa (Σ_k y†_βa g_S,ν),
//!   M_aa' = Σ_ν E*_νa E_νa'.

use crate::factors::{PreTucker, SharedSvd, ShortVertex};
use crate::mcp::{BuildInputs, BuildResult, PhononSolve, le_bytes, solve_normal};
use crate::reconstruct::{RY_TO_EV, phase};
use crate::vertex_table::{VertexTable, read_complex_f32};
use num_complex::{Complex, Complex64};
use rayon::prelude::*;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

type Cf = Complex64;
type C32 = Complex<f32>;

const FIT_MAGIC: &[u8; 8] = b"RMCSHRF1";
/// Magic, then form (0 svd, 1 tucker), grid, orbitals, branches, rank as u64,
/// then electron and phonon factors as complex f32.
const TABLE_MAGIC: &[u8; 8] = b"RMCSHRT1";
const TABLE_HEADER: u64 = 48;
const ZERO: Cf = Cf::new(0.0, 0.0);

/// Parameters of a fit, written by `shared_fit.py export`: magic, then form,
/// rank, number of lattice vectors and of orbitals as u64, the vectors as i64
/// triples, then ω as complex f64, all little-endian.
#[derive(Clone, Debug)]
pub struct SharedFit {
    pub tucker: bool,
    pub rank: usize,
    pub nbnd: usize,
    pub vectors: Vec<[i64; 3]>,
    /// ω_cn(R,m) at flat index `((r*nbnd + m)*columns + c)*nbnd + n`, with
    /// c = γ or c = β·6 + a.
    pub coef: Vec<Cf>,
}

impl SharedFit {
    pub fn is_file(path: impl AsRef<Path>) -> bool {
        let mut magic = [0; 8];
        File::open(path)
            .is_ok_and(|f| f.read_exact_at(&mut magic, 0).is_ok() && &magic == FIT_MAGIC)
    }

    /// Columns c of the electron factor.
    fn columns(&self) -> usize {
        if self.tucker { self.rank * 6 } else { self.rank }
    }

    pub fn load(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        let bad = || std::io::Error::other("not a fit of `shared_fit.py export`");
        if bytes.len() < 40 || !bytes.len().is_multiple_of(8) || &bytes[..8] != FIT_MAGIC {
            return Err(bad());
        }
        let words: Vec<u64> =
            bytes[8..].as_chunks::<8>().0.iter().map(|&w| u64::from_le_bytes(w)).collect();
        let [form, rank, nvec, nbnd] = [0, 1, 2, 3].map(|i| words[i] as usize);
        let mut fit = Self { tucker: form == 1, rank, nbnd, vectors: vec![], coef: vec![] };
        if form > 1 || words.len() != 4 + 3 * nvec + 2 * nvec * nbnd * nbnd * fit.columns() {
            return Err(bad());
        }
        let (vectors, coef) = words[4..].split_at(3 * nvec);
        fit.vectors = vectors.as_chunks::<3>().0.iter().map(|r| r.map(|x| x as i64)).collect();
        fit.coef = (coef.as_chunks::<2>().0.iter())
            .map(|z| Cf::new(f64::from_bits(z[0]), f64::from_bits(z[1])))
            .collect();
        Ok(fit)
    }

    /// The electron factor on the grid of `base`, `[k][n][c]` with c = γ, or
    /// `[k][n][a][β]`: the layouts of [`SharedSvd`] and [`PreTucker`].
    fn electron_factors(&self, base: &VertexTable) -> Vec<C32> {
        let (nb, columns) = (self.nbnd, self.columns());
        assert_eq!(nb, base.nbnd, "fit and table have different numbers of orbitals");
        let width = columns * nb;
        let mut table = vec![C32::new(0.0, 0.0); base.len() * width];
        table.par_chunks_mut(width).enumerate().for_each(|(k, row)| {
            let (point, u) = (base.point(k), &base.cbm_evec[k * nb..][..nb]);
            let mut sum = vec![ZERO; width];
            for (r, &vector) in self.vectors.iter().enumerate() {
                let p = phase(point, vector);
                for (m, u) in u.iter().enumerate() {
                    let x = p * u;
                    let coef = &self.coef[(r * nb + m) * width..][..width];
                    sum.iter_mut().zip(coef).for_each(|(sum, c)| *sum += x * c);
                }
            }
            for (i, z) in sum.into_iter().enumerate() {
                let (c, n) = (i / nb, i % nb);
                let at = if self.tucker { c % 6 * self.rank + c / 6 } else { c };
                row[n * columns + at] = C32::new(z.re as f32, z.im as f32);
            }
        });
        table
    }

    /// Build the table on the grid of `inputs.base` and write it to `out`, see
    /// [`BuildInputs::write_table`].
    pub fn build(&self, inputs: &BuildInputs, k_grid: usize, out: &Path) -> BuildResult<()> {
        let base = inputs.base;
        if self.tucker && base.nmodes != 6 {
            return Err("the tucker fits are for two atoms".into());
        }
        let electron = self.electron_factors(base);
        let mut prefix = TABLE_MAGIC.to_vec();
        for value in [self.tucker as usize, base.grid_n, base.nbnd, base.nmodes, self.rank] {
            prefix.extend((value as u64).to_le_bytes());
        }
        prefix.extend(le_bytes(&electron));
        let form = SharedSolve { fit: self, electron: &electron, nmodes: base.nmodes };
        inputs.write_table(&form, k_grid, prefix, out)
    }
}

/// Both forms for given electron factors. Columns are in table order: γ, or
/// (a,β) with β fastest.
struct SharedSolve<'a> {
    fit: &'a SharedFit,
    electron: &'a [C32],
    nmodes: usize,
}

impl PhononSolve for SharedSolve<'_> {
    fn columns(&self) -> usize {
        self.fit.columns()
    }
    fn width(&self) -> usize {
        self.fit.rank * if self.fit.tucker { self.nmodes / 3 } else { self.nmodes }
    }
    fn min_momenta(&self) -> usize {
        // Every k gives one equation per branch; tucker uses them all for one v.
        if self.fit.tucker { self.width().div_ceil(self.nmodes) } else { self.fit.rank }
    }
    fn row(&self, base: &VertexTable, k: usize, kp: usize, d: &mut [Cf]) {
        let nb = base.nbnd;
        let bra = &base.cbm_evec[kp * nb..][..nb];
        let w = &self.electron[k * nb * d.len()..][..nb * d.len()];
        d.fill(ZERO);
        for (bra, w) in bra.iter().zip(w.chunks_exact(d.len())) {
            let bra = bra.conj();
            d.iter_mut().zip(w).for_each(|(d, w)| *d += bra * Cf::new(w.re as f64, w.im as f64));
        }
    }
    fn solve(&self, gram: &[Cf], rhs: &[Cf], evec: &[Cf], out: &mut [C32]) -> Option<()> {
        let (rank, nm, columns) = (self.fit.rank, self.nmodes, self.columns());
        let narrow = |z: Cf| C32::new(z.re as f32, z.im as f32);
        if !self.fit.tucker {
            let v = solve_normal(gram, rhs, rank)?;
            out.iter_mut().enumerate().for_each(|(i, out)| *out = narrow(v[(i % rank, i / rank)]));
            return Some(());
        }
        // M_ab = Σ_ν E*_νa E_νb
        let metric = |a: usize, b: usize| -> Cf {
            (0..nm).map(|nu| evec[nu * nm + a].conj() * evec[nu * nm + b]).sum()
        };
        let dim = self.width(); // (atom, β), β fastest
        let (mut small, mut right) = (vec![ZERO; dim * dim], vec![ZERO; dim]);
        for a in 0..nm {
            for b in 0..nm {
                let m = metric(a, b);
                for x in 0..rank {
                    for y in 0..rank {
                        let (i, l) = (a * rank + x, b * rank + y);
                        let (si, sl) = (a / 3 * rank + x, b / 3 * rank + y);
                        if si <= sl {
                            let g = if i <= l {
                                gram[i * columns + l]
                            } else {
                                gram[l * columns + i].conj()
                            };
                            small[si * dim + sl] += m * g;
                        }
                    }
                }
            }
            for x in 0..rank {
                right[a / 3 * rank + x] += (0..nm)
                    .map(|nu| evec[nu * nm + a].conj() * rhs[(a * rank + x) * nm + nu])
                    .sum::<Cf>();
            }
        }
        // `PreTucker` converts from Ry.
        let v = solve_normal(&small, &right, dim)?;
        out.iter_mut().zip(v.iter()).for_each(|(out, v)| *out = narrow(v / RY_TO_EV));
        Some(())
    }
}

/// A table read back, as the kernel that evaluates it.
pub enum FittedTable {
    Svd(SharedSvd),
    Tucker(PreTucker),
}

impl FittedTable {
    /// Read a table of [`SharedFit::build`] for the grid of `base`. `evec`, from
    /// [`phonon_eigenvectors`](crate::factors::phonon_eigenvectors), is used by
    /// the tucker form only.
    pub fn load(
        path: impl AsRef<Path>,
        base: &VertexTable,
        evec: Vec<Cf>,
    ) -> std::io::Result<Self> {
        let path = path.as_ref();
        let bad = |what: String| std::io::Error::other(format!("{}: {what}", path.display()));
        let file = File::open(path)?;
        let mut header = [0; TABLE_HEADER as usize];
        if file.read_exact_at(&mut header, 0).is_err() || &header[..8] != TABLE_MAGIC {
            return Err(bad("not a table of a fitted SVD or Tucker form".into()));
        }
        let words = header[8..].as_chunks::<8>().0;
        let [form, grid, nbnd, nmodes, rank] =
            [0, 1, 2, 3, 4].map(|i| u64::from_le_bytes(words[i]) as usize);
        if (grid, nbnd, nmodes) != (base.grid_n, base.nbnd, base.nmodes) || form > 1 {
            return Err(bad(format!("made for the {grid}^3 grid, wanted {}^3", base.grid_n)));
        }
        let (columns, phonon) = if form == 1 { (nmodes, nmodes / 3) } else { (1, nmodes) };
        let electron_len = (base.len() * nbnd * columns * rank) as u64;
        let phonon_len = (base.len() * phonon * rank) as u64;
        if file.metadata()?.len() != TABLE_HEADER + 8 * (electron_len + phonon_len) {
            return Err(bad("incomplete".into()));
        }
        let read = |start: u64, len: u64| {
            read_complex_f32(&file, start, len).map_err(|error| bad(error.to_string()))
        };
        let (w, v) =
            (read(TABLE_HEADER, electron_len)?, read(TABLE_HEADER + 8 * electron_len, phonon_len)?);
        Ok(if form == 1 {
            Self::Tucker(PreTucker { rank_p: rank, x: w, v, evec })
        } else {
            Self::Svd(SharedSvd { rank, w, v })
        })
    }

    /// Whether `path` holds the SVD form, whose phonon factors are stored per
    /// branch and not per displacement.
    pub fn is_per_branch(path: impl AsRef<Path>) -> bool {
        let mut head = [0; 16];
        File::open(path).is_ok_and(|f| f.read_exact_at(&mut head, 0).is_ok())
            && &head[..8] == TABLE_MAGIC
            && head[8..] == [0; 8]
    }

    pub fn kernel(&self) -> &dyn ShortVertex {
        match self {
            Self::Svd(svd) => svd,
            Self::Tucker(tucker) => tucker,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vertex_table::{DEFAULT_PHFREQ_CUTOFF_EV, Tab};

    /// Phonon factors that generated a vertex are found again, for both forms,
    /// through the layouts and units the two kernels read.
    #[test]
    fn the_solve_recovers_the_phonon_factors_of_a_vertex_of_the_form() {
        let (n, nb, nm, rank) = (3, 4, 6, 2);
        let nk: usize = n * n * n;
        let random = |salt: usize, count: usize| -> Vec<Cf> {
            let part = |i: usize| (((i * 7919 + salt * 104_729) as f64) * 0.61803).sin();
            (0..count).map(|i| Cf::new(part(2 * i), part(2 * i + 1))).collect()
        };
        let narrow = |z: Vec<Cf>| -> Vec<C32> {
            z.iter().map(|z| C32::new(z.re as f32, z.im as f32)).collect()
        };
        let base = VertexTable {
            grid_n: n,
            nbnd: nb,
            nmodes: nm,
            pair_offsets: vec![0; nb * nb + 1],
            s: vec![],
            wtab: Tab::F32(vec![]),
            bra_band: vec![],
            vtab: Tab::F32(vec![]),
            cbm_evec: random(1, nk * nb),
            electron_ev: vec![0.0; nk],
            phonon_ev: vec![1.0; nk * nm],
            long_ev: vec![],
            phfreq_cutoff_ev: DEFAULT_PHFREQ_CUTOFF_EV,
        };
        let evec = random(2, nk * nm * nm);
        for tucker in [false, true] {
            let fit = SharedFit { tucker, rank, nbnd: nb, vectors: vec![], coef: vec![] };
            let columns = fit.columns();
            let electron = narrow(random(3, nk * nb * columns));
            let form = SharedSolve { fit: &fit, electron: &electron, nmodes: nm };
            let v = narrow(random(4, nk * form.width()));
            let kernel: Box<dyn ShortVertex> = if tucker {
                let (x, evec) = (electron.clone(), evec.clone());
                Box::new(PreTucker { rank_p: rank, x, v: v.clone(), evec })
            } else {
                Box::new(SharedSvd { rank, w: electron.clone(), v: v.clone() })
            };
            for q in 0..nk {
                let (mut gram, mut rhs) = (vec![ZERO; columns * columns], vec![ZERO; columns * nm]);
                let mut d = vec![ZERO; columns];
                for k in 0..nk {
                    let kp = base.wrap_add(k, q);
                    form.row(&base, k, kp, &mut d);
                    for i in 0..columns {
                        // Upper triangle only, as `write_table` passes it.
                        for l in i..columns {
                            gram[i * columns + l] += d[i].conj() * d[l];
                        }
                        for nu in 0..nm {
                            rhs[i * nm + nu] += d[i].conj() * kernel.short(&base, k, kp, q, nu);
                        }
                    }
                }
                let mut out = vec![C32::new(0.0, 0.0); form.width()];
                form.solve(&gram, &rhs, &evec[q * nm * nm..][..nm * nm], &mut out).unwrap();
                for (out, v) in out.iter().zip(&v[q * form.width()..]) {
                    assert!((out - v).norm() < 1e-4, "tucker {tucker}, q {q}: {out} {v}");
                }
            }
        }
    }
}
