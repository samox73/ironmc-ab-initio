//! Raw forms evaluated without tables: the Fourier sums over the lattice
//! vectors are done again for every evaluation. This is the cost of a momentum
//! that is not known beforehand and has no table row; the kernels in
//! `factors.rs` do the same sums once per grid momentum. The numbers are the same.
//!
//! The band and phonon eigenvectors are still read from tables. They are not
//! part of the compression and the same for every form. The uncompressed form
//! without tables is [`WannierSum`](crate::factors::WannierSum).
//!
//! Complex products per evaluation, N_e and N_p lattice vectors, M = nbnd²·nmodes:
//!   SVD     Σ over components: N_e + N_p·(displacements of the component)
//!   Tucker  r_e·N_e + 2·r_p·N_p + M·r_e·r_p   (2: one sum per atom of the cell)
//!   MCP     R·N_R·(4·nbnd + 2·nmodes)

use crate::eph_svd::EphSvd;
use crate::epw::{Wigner, WsGrid};
use crate::factors::{
    C32, NativeMcp, ShortVertex, TuckerFactors, contract_tucker, f32c, inverse, row,
};
use crate::mcp::RawMcp;
use crate::reconstruct::RY_TO_EV;
use crate::vertex_table::{VertexTable, dot_f32};
use nalgebra::Vector3;
use num_complex::Complex64 as Cf;

/// Lattice vectors of a Fourier sum.
pub struct Lattice {
    vectors: Vec<[i64; 3]>,
    reach: i64,
}

impl Lattice {
    pub fn new(vectors: Vec<[i64; 3]>) -> Self {
        let reach = vectors.iter().flatten().map(|x| x.abs()).max().unwrap_or(0);
        Self { vectors, reach }
    }

    /// e^{2πi p·R} for every vector: one sine and cosine per axis and integer,
    /// two products per vector.
    fn waves(&self, p: Vector3<f64>) -> Vec<C32> {
        let axis = |x: f64| -> Vec<Cf> {
            (-self.reach..=self.reach)
                .map(|n| Cf::cis(std::f64::consts::TAU * x * n as f64))
                .collect()
        };
        let (x, y, z) = (axis(p.x), axis(p.y), axis(p.z));
        let at = |n: i64| (n + self.reach) as usize;
        self.vectors.iter().map(|r| f32c(x[at(r[0])] * y[at(r[1])] * z[at(r[2])])).collect()
    }
}

/// Σ_R coef[i][R]·wave[R] for every row i.
fn sums<'a>(coef: &'a [C32], waves: &'a [C32]) -> impl Iterator<Item = Cf> + 'a {
    coef.chunks_exact(waves.len()).map(move |row| dot_f32(row, waves))
}

/// `[i][R]` from a function of (i, R).
fn rows(count: usize, width: usize, f: impl Fn(usize, usize) -> Cf) -> Vec<C32> {
    (0..count * width).map(|x| f32c(f(x / width, x % width))).collect()
}

/// Truncated SVD: g = Ry Σ_γ U_n*(k') U_m(k) u_γ(k) Σ_a E_νa(q) v_γa(q), (n,m)
/// the orbital pair of γ. Works for both kinds of [`EphSvd`]; displacements
/// without an entry in v are left out.
pub struct OnDemandSvd {
    pub electron: Lattice,
    pub phonon: Lattice,
    /// Per component: n, m and its displacements.
    pub components: Vec<(usize, usize, Vec<usize>)>,
    /// `[γ][Re]`, singular value and weights included.
    pub u: Vec<C32>,
    /// `[(γ,a)][Rp]`, in the order of `components`.
    pub v: Vec<C32>,
    pub evec: Vec<Cf>,
}

impl OnDemandSvd {
    pub fn build(svd: &EphSvd, wigner: &Wigner, evec: Vec<Cf>) -> Self {
        let (ne, np) = (wigner.k.nr(), wigner.g.nr());
        let mut components = Vec::with_capacity(svd.rank());
        for pair in 0..svd.nbnd * svd.nbnd {
            let (n, m) = (pair / svd.nbnd, pair % svd.nbnd);
            for g in svd.pair_range(n, m) {
                let used = |a: &usize| (0..np).any(|rp| svd.v_at(g, rp, *a).norm_sqr() > 0.0);
                components.push((n, m, (0..svd.nmodes).filter(used).collect::<Vec<_>>()));
            }
        }
        let u = rows(components.len(), ne, |g, re| {
            let (n, m, _) = &components[g];
            svd.s[g] * svd.u_at(g, re) * inverse(wigner.k.ndegen(re, *n, *m))
        });
        let parts: Vec<(usize, usize)> = (components.iter().enumerate())
            .flat_map(|(g, (.., displacements))| displacements.iter().map(move |&a| (g, a)))
            .collect();
        let v = rows(parts.len(), np, |i, rp| {
            let (g, a) = parts[i];
            svd.v_at(g, rp, a) * inverse(wigner.g.ndegen(rp, 0, a / 3))
        });
        let lattice = |grid: &WsGrid| Lattice::new(grid.irvec.clone());
        Self { electron: lattice(&wigner.k), phonon: lattice(&wigner.g), components, u, v, evec }
    }
}

impl ShortVertex for OnDemandSvd {
    fn short(&self, base: &VertexTable, k: usize, kp: usize, q: usize, nu: usize) -> Cf {
        let (bra, ket) = (base.cbm(kp), base.cbm(k));
        let e = row(&self.evec, q * base.nmodes + nu, base.nmodes);
        let (at_k, at_q) = (self.electron.waves(base.point(k)), self.phonon.waves(base.point(q)));
        let mut v = sums(&self.v, &at_q);
        let mut out = Cf::new(0.0, 0.0);
        for ((n, m, displacements), u) in self.components.iter().zip(sums(&self.u, &at_k)) {
            let v: Cf = displacements.iter().zip(&mut v).map(|(&a, v)| e[a] * v).sum();
            out += bra[*n].conj() * ket[*m] * u * v;
        }
        out * RY_TO_EV
    }
    /// The factors only, without the phonon eigenvectors.
    fn bytes(&self) -> usize {
        size_of_val(&self.u[..]) + size_of_val(&self.v[..])
    }
}

/// Tucker form; the core as in [`NativeTucker`](crate::factors::NativeTucker).
pub struct OnDemandTucker {
    pub electron: Lattice,
    pub phonon: Lattice,
    pub rank_e: usize,
    pub rank_p: usize,
    /// Core `[a][n][m][α][β]`.
    pub core: Vec<C32>,
    /// `[α][Re]`.
    pub a: Vec<C32>,
    /// `[atom][β][Rp]`.
    pub b: Vec<C32>,
    pub evec: Vec<Cf>,
}

impl OnDemandTucker {
    pub fn build(t: &TuckerFactors, wigner: &Wigner, base: &VertexTable, evec: Vec<Cf>) -> Self {
        let (re, rp, block) = (t.rank_e, t.rank_p, base.nmodes * base.nbnd * base.nbnd);
        Self {
            electron: Lattice::new(wigner.k.irvec.clone()),
            phonon: Lattice::new(wigner.g.irvec.clone()),
            rank_e: re,
            rank_p: rp,
            core: rows(block, re * rp, |anm, ab| t.core[ab * block + anm]),
            a: rows(re, wigner.k.nr(), |alpha, r| {
                t.a[r * re + alpha] * inverse(wigner.k.ndegen(r, 0, 0))
            }),
            b: rows(base.nmodes / 3 * rp, wigner.g.nr(), |i, r| {
                t.b[r * rp + i % rp] * inverse(wigner.g.ndegen(r, 0, i / rp))
            }),
            evec,
        }
    }
}

impl ShortVertex for OnDemandTucker {
    fn short(&self, base: &VertexTable, k: usize, kp: usize, q: usize, nu: usize) -> Cf {
        let at_k = self.electron.waves(base.point(k));
        let at_q = self.phonon.waves(base.point(q));
        let u: Vec<C32> = sums(&self.a, &at_k).map(f32c).collect();
        let v: Vec<C32> = sums(&self.b, &at_q).map(f32c).collect();
        let e = row(&self.evec, q * base.nmodes + nu, base.nmodes);
        contract_tucker(&self.core, &u, &v, e, base.cbm(kp), base.cbm(k))
    }
    /// The factors only, without the phonon eigenvectors.
    fn bytes(&self) -> usize {
        size_of_val(&self.core[..]) + size_of_val(&self.a[..]) + size_of_val(&self.b[..])
    }
}

/// Raw MCP with factors that are short Fourier series.
pub struct OnDemandMcp {
    pub lattice: Lattice,
    pub rank: usize,
    /// `[γ][i][A or C][R]`.
    pub electron: Vec<C32>,
    /// `[γ][a][R]`.
    pub phonon: Vec<C32>,
    pub evec: Vec<Cf>,
}

impl OnDemandMcp {
    pub fn build(fit: &RawMcp, evec: Vec<Cf>) -> Self {
        let (f, nm) = (&fit.electron, fit.nmodes);
        let (rank, nb, nr) = (f.rank, f.nbnd, f.vectors.len());
        Self {
            lattice: Lattice::new(f.vectors.clone()),
            rank,
            electron: rows(rank * nb * 2, nr, |x, r| {
                let (gamma, i) = (x / (nb * 2), x / 2 % nb);
                [&f.alpha, &f.zeta][x % 2][(r * nb + i) * rank + gamma]
            }),
            phonon: rows(rank * nm, nr, |x, r| {
                fit.beta[(r * nm + x % nm) * rank + x / nm] / RY_TO_EV
            }),
            evec,
        }
    }
}

impl ShortVertex for OnDemandMcp {
    fn short(&self, base: &VertexTable, k: usize, kp: usize, q: usize, nu: usize) -> Cf {
        let at = |coef: &[C32], p: usize| -> Vec<C32> {
            sums(coef, &self.lattice.waves(base.point(p))).map(f32c).collect()
        };
        NativeMcp::contract(
            [&at(&self.electron, k), &at(&self.electron, kp)],
            [&at(&self.phonon, q), &at(&self.phonon, base.neg(q))],
            [base.cbm(k), base.cbm(kp)],
            row(&self.evec, q * base.nmodes + nu, base.nmodes),
        )
    }
    /// The factors only, without the phonon eigenvectors.
    fn bytes(&self) -> usize {
        size_of_val(&self.electron[..]) + size_of_val(&self.phonon[..])
    }
}
