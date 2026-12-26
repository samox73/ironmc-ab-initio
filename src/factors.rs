//! Evaluation of the short-range vertex g_S(k,q,ν) from the factors of an SVD,
//! a Tucker or an MCP decomposition: one struct per algorithm, all behind
//! [`ShortVertex`], and [`FactorModel`] to run any of them in the sampler.
//!
//! Two ways to evaluate the same factors (performance note, "Compression and
//! implementation"):
//! - *native*: the factors are tabulated on the momentum grid as the
//!   decomposition gives them, and the eigenvectors U (conduction band) and E
//!   (phonons) are applied at every evaluation: [`NativeSvd`], [`NativeTucker`],
//!   [`NativeMcp`], and [`WannierSum`] without any compression;
//! - *optimised*: everything that depends on one momentum is contracted
//!   beforehand: [`PreTucker`] and [`SharedSvd`] here, the SVD arrays of
//!   [`VertexTable`] and [`McpTable`](crate::mcp::McpTable) elsewhere.
//!
//! Notation: g(Re,Rp,a,n,m) the Wannier tensor with electron and phonon lattice
//! vectors Re, Rp, displacement a, final and initial orbital n, m; d_e, d_p
//! the Wigner-Seitz degeneracies; k' = k+q.
//!
//!   g_S(k,q,ν) = Ry Σ_a E_νa(q) Σ_nm U_n*(k') U_m(k) g_nm,a(k,q),
//!   g_nm,a(k,q) = Σ_Re e^{2πi k·Re}/d_e Σ_Rp e^{2πi q·Rp}/d_p g(Re,Rp,a,n,m).

use crate::eph_svd::EphSvd;
use crate::epw::{Crystal, EpmatWp, EpwData, Wigner, WsGrid};
use crate::longrange::{g_long_cart, project_cartesian_branches, quantized_eigenvectors};
use crate::model_abinitio::AbInitioModel;
use crate::reconstruct::{RY_TO_EV, RY_TO_THZ, interpolate_d_polar, phase};
use crate::vertex_table::{VertexTable, dot_f32};
use nalgebra::{DMatrix, Vector3};
use num_complex::{Complex, Complex64};
use rand::Rng;
use rayon::prelude::*;
use rmc_diagmc::Model;
use std::ops::Range;
use std::path::Path;

type Cf = Complex64;
pub(crate) type C32 = Complex<f32>;

/// One way to evaluate g_S. Momenta are flat grid indices, `kp` that of k+q;
/// `base` supplies the eigenvectors of the conduction band.
pub trait ShortVertex: Send + Sync {
    /// g_S(k,q,ν) in eV.
    fn short(&self, base: &VertexTable, k: usize, kp: usize, q: usize, nu: usize) -> Cf;
    /// Bytes of the arrays this evaluation reads.
    fn bytes(&self) -> usize;
    /// Make the vertex zero for modes below the frequency cutoff, if the
    /// factors do not have that property already.
    fn clear_modes_below_cutoff(&mut self, _base: &VertexTable) {}
}

impl ShortVertex for Box<dyn ShortVertex> {
    fn short(&self, base: &VertexTable, k: usize, kp: usize, q: usize, nu: usize) -> Cf {
        (**self).short(base, k, kp, q, nu)
    }
    fn bytes(&self) -> usize {
        (**self).bytes()
    }
    fn clear_modes_below_cutoff(&mut self, base: &VertexTable) {
        (**self).clear_modes_below_cutoff(base)
    }
}

/// [`AbInitioModel`] with the SVD short-range vertex replaced by another one;
/// energies, the long-range vertex and the phonon proposal are the base's.
pub struct FactorModel<S> {
    pub base: AbInitioModel,
    pub short: S,
    /// |g(Γ, q, ν)|² of this vertex plus a floor, as in [`AbInitioModel`].
    g2_estimate: Vec<f64>,
}

impl<S: ShortVertex> FactorModel<S> {
    pub fn new(base: AbInitioModel, mut short: S) -> Self {
        let table = base.table.clone();
        // Modes below the cutoff must have a zero vertex (`Model::phonon_frequency_cutoff`).
        short.clear_modes_below_cutoff(&table);
        let mut model = Self { base, short, g2_estimate: vec![] };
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

    /// Short part + the long-range part of `VertexTable::full_indices_capped`.
    pub fn vertex_index(&self, k: usize, q: usize, nu: usize) -> Cf {
        let table = &self.base.table;
        let kp = table.wrap_add(k, q);
        let overlap: Cf =
            table.cbm(kp).iter().zip(table.cbm(k)).map(|(bra, ket)| bra.conj() * ket).sum();
        self.short.short(table, k, kp, q, nu) + overlap * table.long_ev[q * table.nmodes + nu]
    }
}

impl<S: ShortVertex> Model for FactorModel<S> {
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

// --- kernels ---------------------------------------------------------------

/// Raw SVD, native: g = Ry Σ_a E_νa(q) Σ_nm U_n*(k') U_m(k) Σ_{γ∈(n,m)} u_γ(k) v_γa(q).
pub struct NativeSvd {
    /// Components of the pair (n,m): `pair_offsets[n*nbnd + m]..` up to the next.
    pub pair_offsets: Vec<usize>,
    /// `[k][γ]`, singular value included.
    pub u: Vec<C32>,
    /// `[q][a][γ]`.
    pub v: Vec<C32>,
    /// `[q][ν][a]`, see [`phonon_eigenvectors`].
    pub evec: Vec<Cf>,
}

impl ShortVertex for NativeSvd {
    fn short(&self, base: &VertexTable, k: usize, kp: usize, q: usize, nu: usize) -> Cf {
        let (nm, rank) = (base.nmodes, *self.pair_offsets.last().unwrap());
        let (bra, ket) = (base.cbm(kp), base.cbm(k));
        let (u, e) = (row(&self.u, k, rank), row(&self.evec, q * nm + nu, nm));
        let mut out = Cf::new(0.0, 0.0);
        for (a, e) in e.iter().enumerate() {
            let v = row(&self.v, q * nm + a, rank);
            let mut cart = Cf::new(0.0, 0.0);
            for (pair, range) in self.pair_offsets.windows(2).enumerate() {
                let (n, m) = (pair / base.nbnd, pair % base.nbnd);
                let range = range[0]..range[1];
                cart += bra[n].conj() * ket[m] * dot_f32(&u[range.clone()], &v[range]);
            }
            out += e * cart;
        }
        out * RY_TO_EV
    }
    fn bytes(&self) -> usize {
        size_of_val(&self.u[..]) + size_of_val(&self.v[..]) + size_of_val(&self.evec[..])
    }
}

/// Raw Tucker, native: g = Ry Σ_a E_νa(q) Σ_nm U_n*(k') U_m(k) Σ_αβ C_αβ,anm u_α(k) v_β,at(a)(q).
pub struct NativeTucker {
    pub rank_e: usize,
    pub rank_p: usize,
    /// Core `[a][n][m][α][β]`.
    pub core: Vec<C32>,
    /// `[k][α]`.
    pub u: Vec<C32>,
    /// `[q][atom][β]`: the Wigner-Seitz weights of Rp depend on the atom of a.
    pub v: Vec<C32>,
    pub evec: Vec<Cf>,
}

impl ShortVertex for NativeTucker {
    fn short(&self, base: &VertexTable, k: usize, kp: usize, q: usize, nu: usize) -> Cf {
        let nm = base.nmodes;
        let (u, v) = (row(&self.u, k, self.rank_e), row(&self.v, q, nm / 3 * self.rank_p));
        let e = row(&self.evec, q * nm + nu, nm);
        contract_tucker(&self.core, u, v, e, base.cbm(kp), base.cbm(k))
    }
    fn bytes(&self) -> usize {
        size_of_val(&self.core[..])
            + size_of_val(&self.u[..])
            + size_of_val(&self.v[..])
            + size_of_val(&self.evec[..])
    }
}

/// The sum of [`NativeTucker`] for given u `[α]` and v `[atom][β]`.
pub(crate) fn contract_tucker(
    core: &[C32],
    u: &[C32],
    v: &[C32],
    e: &[Cf],
    bra: &[Cf],
    ket: &[Cf],
) -> Cf {
    let (nb, re, rp) = (bra.len(), u.len(), v.len() / (e.len() / 3));
    let mut out = Cf::new(0.0, 0.0);
    for (a, e) in e.iter().enumerate() {
        let v = row(v, a / 3, rp);
        let mut cart = Cf::new(0.0, 0.0);
        for (n, bra) in bra.iter().enumerate() {
            for (m, ket) in ket.iter().enumerate() {
                let block = row(core, (a * nb + n) * nb + m, re * rp);
                let sum: Cf = (u.iter().zip(block.chunks_exact(rp)))
                    .map(|(&u, c)| f64c(u) * dot_f32(c, v))
                    .sum();
                cart += bra.conj() * ket * sum;
            }
        }
        out += e * cart;
    }
    out * RY_TO_EV
}

/// Tucker with the core contracted once per electron momentum:
///   X_βan(k) = Σ_αm C_αβ,anm u_α(k) U_m(k),
///   g = Ry Σ_an U_n*(k') E_νa(q) Σ_β X_βan(k) v_β,at(a)(q).
/// The electron rank does not appear, so it can be kept at its full value; at
/// full phonon rank this is the uncompressed vertex. A fitted Tucker form has
/// the same shape.
pub struct PreTucker {
    pub rank_p: usize,
    /// `[k][n][a][β]`.
    pub x: Vec<C32>,
    /// `[q][atom][β]`.
    pub v: Vec<C32>,
    pub evec: Vec<Cf>,
}

impl ShortVertex for PreTucker {
    fn short(&self, base: &VertexTable, k: usize, kp: usize, q: usize, nu: usize) -> Cf {
        let (nm, rp) = (base.nmodes, self.rank_p);
        let e = row(&self.evec, q * nm + nu, nm);
        let x = row(&self.x, k, base.nbnd * nm * rp);
        let v = row(&self.v, q, nm / 3 * rp);
        let mut out = Cf::new(0.0, 0.0);
        for (bra, x) in base.cbm(kp).iter().zip(x.chunks_exact(nm * rp)) {
            let sum: Cf = (e.iter().zip(x.chunks_exact(rp)).enumerate())
                .map(|(a, (e, x))| e * dot_f32(x, row(v, a / 3, rp)))
                .sum();
            out += bra.conj() * sum;
        }
        out * RY_TO_EV
    }
    fn bytes(&self) -> usize {
        size_of_val(&self.x[..]) + size_of_val(&self.v[..]) + size_of_val(&self.evec[..])
    }
}

/// SVD form with one phonon table for all orbital pairs, fitted to the
/// contracted vertex (`notebooks/shared_fit.py`):
///   g = Σ_n U_n*(k') Σ_γ W_γn(k) V_γ(q,ν), V in eV.
pub struct SharedSvd {
    pub rank: usize,
    /// `[k][n][γ]`.
    pub w: Vec<C32>,
    /// `[q][ν][γ]`.
    pub v: Vec<C32>,
}

impl ShortVertex for SharedSvd {
    fn short(&self, base: &VertexTable, k: usize, kp: usize, q: usize, nu: usize) -> Cf {
        let v = row(&self.v, q * base.nmodes + nu, self.rank);
        let w = row(&self.w, k, base.nbnd * self.rank);
        (base.cbm(kp).iter().zip(w.chunks_exact(self.rank)))
            .map(|(bra, w)| bra.conj() * dot_f32(w, v))
            .sum()
    }
    fn bytes(&self) -> usize {
        size_of_val(&self.w[..]) + size_of_val(&self.v[..])
    }
}

/// Raw MCP, native (arXiv:2611.36608, Eq. 2), i, j orbitals:
///   g_ij,a(k,q) = Σ_γ A_γi*(k') B_γa(q) C_γj(k) + C_γi*(k') B_γa*(−q) A_γj(k),
/// contracted with U and E at every evaluation.
pub struct NativeMcp {
    pub rank: usize,
    /// `[k][γ][i]` pairs `(A, C)`: flat index `((k*rank + γ)*nbnd + i)*2`.
    pub electron: Vec<C32>,
    /// `[q][γ][a]`.
    pub phonon: Vec<C32>,
    pub evec: Vec<Cf>,
}

impl ShortVertex for NativeMcp {
    fn short(&self, base: &VertexTable, k: usize, kp: usize, q: usize, nu: usize) -> Cf {
        let (nm, width) = (base.nmodes, self.rank * base.nbnd * 2);
        let electron = |k| row(&self.electron, k, width);
        let phonon = |q| row(&self.phonon, q, self.rank * nm);
        Self::contract(
            [electron(k), electron(kp)],
            [phonon(q), phonon(base.neg(q))],
            [base.cbm(k), base.cbm(kp)],
            row(&self.evec, q * nm + nu, nm),
        )
    }
    fn bytes(&self) -> usize {
        size_of_val(&self.electron[..])
            + size_of_val(&self.phonon[..])
            + size_of_val(&self.evec[..])
    }
}

impl NativeMcp {
    /// The sum over components for given factors: electron `[γ][i]` pairs and
    /// band eigenvectors at k and k', phonon `[γ][a]` at q and −q.
    pub(crate) fn contract(
        electron: [&[C32]; 2],
        phonon: [&[C32]; 2],
        bands: [&[Cf]; 2],
        e: &[Cf],
    ) -> Cf {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected on this CPU.
            return unsafe { Self::contract_avx2(electron, phonon, bands, e) };
        }
        Self::contract_loop(electron, phonon, bands, e)
    }

    /// [`Self::contract_loop`] compiled for AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn contract_avx2(
        electron: [&[C32]; 2],
        phonon: [&[C32]; 2],
        bands: [&[Cf]; 2],
        e: &[Cf],
    ) -> Cf {
        Self::contract_loop(electron, phonon, bands, e)
    }

    #[inline(always)]
    fn contract_loop(
        [f_k, f_kp]: [&[C32]; 2],
        [b_q, b_mq]: [&[C32]; 2],
        [u_k, u_kp]: [&[Cf]; 2],
        e: &[Cf],
    ) -> Cf {
        let (nb, nm, zero) = (u_k.len(), e.len(), Cf::new(0.0, 0.0));
        // (Σ_i U_i A_γi, Σ_i U_i C_γi) at one electron momentum.
        let electron = |u: &[Cf], factors: &[C32]| {
            let (mut a, mut c) = (zero, zero);
            for (u, ac) in u.iter().zip(factors.as_chunks::<2>().0) {
                a += u * f64c(ac[0]);
                c += u * f64c(ac[1]);
            }
            (a, c)
        };
        let at_k = f_k.chunks_exact(nb * 2);
        let at_kp = f_kp.chunks_exact(nb * 2);
        let at_q = b_q.chunks_exact(nm);
        let at_mq = b_mq.chunks_exact(nm);
        let mut out = zero;
        for (((f_k, f_kp), b_q), b_mq) in at_k.zip(at_kp).zip(at_q).zip(at_mq) {
            let (a, c) = electron(u_k, f_k);
            let (a_kp, c_kp) = electron(u_kp, f_kp);
            let (mut b, mut bt) = (zero, zero);
            for ((e, &b_q), &b_mq) in e.iter().zip(b_q).zip(b_mq) {
                b += e * f64c(b_q);
                bt += e * f64c(b_mq).conj();
            }
            out += a_kp.conj() * b * c + c_kp.conj() * bt * a;
        }
        out * RY_TO_EV
    }
}

/// No compression, native: the double lattice sum of the module docs for every
/// evaluation, 4.3e7 products for LiF. For timing and as the reference of the
/// other kernels; far too slow for the sampler.
pub struct WannierSum<'a> {
    pub wigner: &'a Wigner,
    pub nrr_k: usize,
    /// `[Rp][a][Re][m][n]`, the order of [`EpmatWp`].
    pub tensor: Vec<C32>,
    pub evec: Vec<Cf>,
}

impl<'a> WannierSum<'a> {
    pub fn new(epmat: &EpmatWp, wigner: &'a Wigner, evec: Vec<Cf>) -> Self {
        let tensor = epmat.data.iter().map(|&z| f32c(z)).collect();
        Self { wigner, nrr_k: epmat.nrr_k, tensor, evec }
    }
}

impl ShortVertex for WannierSum<'_> {
    fn short(&self, base: &VertexTable, k: usize, kp: usize, q: usize, nu: usize) -> Cf {
        let (nb, nm) = (base.nbnd, base.nmodes);
        let (bra, ket, point) = (base.cbm(kp), base.cbm(k), base.point(k));
        let mut electron = Vec::with_capacity(self.nrr_k * nb * nb);
        for (re, &r) in self.wigner.k.irvec.iter().enumerate() {
            let p = phase(point, r);
            for m in 0..nb {
                for n in 0..nb {
                    let weight = inverse(self.wigner.k.ndegen(re, n, m));
                    electron.push(f32c(p * bra[n].conj() * ket[m] * weight));
                }
            }
        }
        let e = row(&self.evec, q * nm + nu, nm);
        let mut out = Cf::new(0.0, 0.0);
        for (rp, &r) in self.wigner.g.irvec.iter().enumerate() {
            let p = phase(base.point(q), r);
            for (a, e) in e.iter().enumerate() {
                let sum = dot_f32(row(&self.tensor, rp * nm + a, electron.len()), &electron);
                out += p * e * inverse(self.wigner.g.ndegen(rp, 0, a / 3)) * sum;
            }
        }
        out * RY_TO_EV
    }
    fn bytes(&self) -> usize {
        size_of_val(&self.tensor[..]) + size_of_val(&self.evec[..])
    }
}

// --- factors on a momentum grid --------------------------------------------

/// Tucker factors of the Wannier tensor with the two lattice-vector axes
/// compressed, written by `notebooks/tucker.py export`:
///   g(Re,Rp,a,n,m) ≈ Σ_αβ C_αβ,anm A(Re,α) B(Rp,β).
pub struct TuckerFactors {
    pub rank_e: usize,
    pub rank_p: usize,
    /// `[Re][α]`, `[Rp][β]`, `[α][β][a][n][m]`.
    pub a: Vec<Cf>,
    pub b: Vec<Cf>,
    pub core: Vec<Cf>,
}

const TUCKER_MAGIC: &[u8; 8] = b"RMCTUCK1";

impl TuckerFactors {
    /// Magic, then nrr_k, nrr_g, r_e, r_p, nmodes, nbnd as u64, then A, B and
    /// the core as complex f64, all little-endian.
    pub fn load(path: impl AsRef<Path>, epw: &EpwData) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        let bad = |what: &str| std::io::Error::other(format!("Tucker factor file: {what}"));
        if bytes.len() < 56 || &bytes[..8] != TUCKER_MAGIC {
            return Err(bad("not written by `notebooks/tucker.py export`"));
        }
        let (words, _) = bytes[8..].as_chunks::<8>();
        let [nre, nrp, rank_e, rank_p, nm, nb] =
            [0, 1, 2, 3, 4, 5].map(|i| u64::from_le_bytes(words[i]) as usize);
        if (nre, nrp, nm, nb) != (epw.nrr_k, epw.nrr_g, epw.nmodes, epw.nbnd) {
            return Err(bad("made for another tensor"));
        }
        let sizes = [nre * rank_e, nrp * rank_p, rank_e * rank_p * nm * nb * nb];
        if words.len() != 6 + 2 * sizes.iter().sum::<usize>() || !bytes.len().is_multiple_of(8) {
            return Err(bad("wrong length"));
        }
        let mut values = words[6..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|z| Cf::new(f64::from_le_bytes(z[0]), f64::from_le_bytes(z[1])));
        let [a, b, core] = sizes.map(|size| values.by_ref().take(size).collect());
        Ok(Self { rank_e, rank_p, a, b, core })
    }
}

/// Phonon eigenvectors with the zero-point amplitude, E_νa(q), `[q][ν][a]`,
/// zero for modes below the cutoff, in the mode basis of `base`
/// ([`modes_in_basis_of`]).
pub fn phonon_eigenvectors(
    epw: &EpwData,
    crystal: &Crystal,
    wigner: &Wigner,
    base: &VertexTable,
) -> Result<Vec<Cf>, String> {
    let rows: Result<Vec<Vec<Cf>>, String> = (0..base.len())
        .into_par_iter()
        .map(|q| modes_in_basis_of(epw, crystal, wigner, base, q))
        .collect();
    Ok(rows?.concat())
}

/// `[ν][a]` of [`phonon_eigenvectors`] at one momentum.
///
/// Modes of equal frequency are fixed only up to a unitary rotation (a single
/// mode up to a phase), and which one the eigensolver returns depends on the
/// last bits of its input. The short-range vertex made from these vectors is
/// added to the long-range vertex stored in `base`, so both must be in one
/// basis. Within every group of equal frequency the new vectors are therefore
/// rotated such that they give the stored long-range vertex. This rotation is
/// not unique for two modes or more, but any of them is right: the sampler sums
/// over the group, and Σ_ν g_ν(k)·g_ν(k')* does not change under a rotation of
/// short and long part together.
pub fn modes_in_basis_of(
    epw: &EpwData,
    crystal: &Crystal,
    wigner: &Wigner,
    base: &VertexTable,
    q: usize,
) -> Result<Vec<Cf>, String> {
    let (nm, point, cutoff) = (base.nmodes, base.point(q), base.phfreq_cutoff_ev);
    let phonons = interpolate_d_polar(epw, crystal, wigner, point);
    let long = g_long_cart(crystal, epw, point);
    let mut long = project_cartesian_branches(crystal, &phonons, &long, cutoff);
    let mut evec = quantized_eigenvectors(crystal, &phonons, cutoff);
    let new: Vec<f64> = phonons.omega_thz.iter().map(|w| w.abs() / RY_TO_THZ * RY_TO_EV).collect();
    if align_modes(
        row(&base.phonon_ev, q, nm),
        &new,
        row(&base.long_ev, q, nm),
        &mut long,
        &mut evec,
    ) {
        Ok(evec)
    } else {
        Err(format!(
            "phonon branches at q index {q} differ from the base table's; it was built from other \
             inputs or code"
        ))
    }
}

/// Rotate `long` `[ν]` and `evec` `[ν][a]` within each group of equal frequency
/// so that `long` becomes `target`. False if the frequencies differ or no
/// rotation does it.
fn align_modes(
    omega: &[f64],
    new_omega: &[f64],
    target: &[Cf],
    long: &mut [Cf],
    evec: &mut [Cf],
) -> bool {
    /// Modes closer than this (eV) count as one group.
    const GROUP: f64 = 1e-6;
    let nm = omega.len();
    if omega.iter().zip(new_omega).any(|(a, b)| (a - b).abs() > GROUP) {
        return false;
    }
    let norm = |v: &[Cf]| v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let mut start = 0;
    for end in 1..=nm {
        if end < nm && omega[end] - omega[end - 1] <= GROUP {
            continue;
        }
        let (a, b) = (&long[start..end], &target[start..end]);
        let (na, nb) = (norm(a), norm(b));
        // No long-range part: every basis is as good as the other.
        if na > 1e-12 && nb > 1e-12 {
            // A reflection that takes a/|a| to −e^{−iθ}·b/|b|, times −e^{iθ}; θ
            // makes the scalar product real and positive. With the other sign w
            // would vanish for a ∥ b, and rounding would be divided by |w|.
            let overlap: Cf = a.iter().zip(b).map(|(a, b)| a.conj() * b).sum();
            let turn = if overlap.norm() > 1e-14 * na * nb {
                overlap / overlap.norm()
            } else {
                Cf::new(1.0, 0.0)
            };
            let w: Vec<Cf> = a.iter().zip(b).map(|(a, b)| a / na + turn.conj() * b / nb).collect();
            let w2 = norm(&w).powi(2);
            let apply = |column: &mut [Cf]| {
                let along: Cf =
                    w.iter().zip(column.iter()).map(|(w, x)| w.conj() * x).sum::<Cf>() * 2.0 / w2;
                column.iter_mut().zip(&w).for_each(|(x, w)| *x = (along * w - *x) * turn);
            };
            apply(&mut long[start..end]);
            for a in 0..nm {
                let mut column: Vec<Cf> = (start..end).map(|nu| evec[nu * nm + a]).collect();
                apply(&mut column);
                (start..end).zip(column).for_each(|(nu, x)| evec[nu * nm + a] = x);
            }
        }
        start = end;
    }
    // The eigensolver may leave ~1e-6 of one mode in its neighbour. A mode that
    // does not couple then carries up to ~2e-8 eV in one table and 0 in another
    // (5 of the 1.7 million momenta at n = 120).
    long.iter().zip(target).all(|(new, old)| (new - old).norm() <= 1e-7 + 2e-6 * old.norm())
}

impl NativeSvd {
    pub fn build(svd: &EphSvd, wigner: &Wigner, base: &VertexTable, evec: Vec<Cf>) -> Self {
        let (nb, nm, rank) = (base.nbnd, base.nmodes, svd.rank());
        let mut pair = vec![(0, 0); rank];
        for n in 0..nb {
            for m in 0..nb {
                pair[svd.pair_range(n, m)].fill((n, m));
            }
        }
        let u = Split::from_fn(rank, svd.nrr_k, |g, re| {
            let (n, m) = pair[g];
            svd.s[g] * svd.u_at(g, re) * inverse(wigner.k.ndegen(re, n, m))
        });
        let v = Split::from_fn(nm * rank, svd.nrr_g, |i, rp| {
            let (a, g) = (i / rank, i % rank);
            svd.v_at(g, rp, a) * inverse(wigner.g.ndegen(rp, 0, a / 3))
        });
        Self {
            pair_offsets: svd.pair_offsets.clone(),
            u: fourier(base, &wigner.k, &u),
            v: fourier(base, &wigner.g, &v),
            evec,
        }
    }
}

/// v_β,at(q) = Σ_Rp e^{2πi q·Rp} B(Rp,β) / d_p(Rp,at), `[q][atom][β]`.
fn tucker_phonon(t: &TuckerFactors, wigner: &Wigner, base: &VertexTable) -> Vec<C32> {
    let rp = t.rank_p;
    let b = Split::from_fn(base.nmodes / 3 * rp, wigner.g.nr(), |i, r| {
        t.b[r * rp + i % rp] * inverse(wigner.g.ndegen(r, 0, i / rp))
    });
    fourier(base, &wigner.g, &b)
}

/// A(Re,α) / d_e(Re). One factor serves all orbital pairs, so the weights must
/// not depend on the pair.
fn tucker_electron(t: &TuckerFactors, wigner: &Wigner) -> Split {
    let grid = &wigner.k;
    for r in 0..grid.nr() {
        for pair in 0..grid.d1 * grid.d2 {
            assert_eq!(
                grid.ndegen(r, pair / grid.d2, pair % grid.d2),
                grid.ndegen(r, 0, 0),
                "the electron Wigner-Seitz weights depend on the orbital pair"
            );
        }
    }
    Split::from_fn(t.rank_e, grid.nr(), |alpha, r| {
        t.a[r * t.rank_e + alpha] * inverse(grid.ndegen(r, 0, 0))
    })
}

impl NativeTucker {
    pub fn build(t: &TuckerFactors, wigner: &Wigner, base: &VertexTable, evec: Vec<Cf>) -> Self {
        let (re, rp, block) = (t.rank_e, t.rank_p, base.nmodes * base.nbnd * base.nbnd);
        let mut core = Vec::with_capacity(t.core.len());
        for anm in 0..block {
            core.extend((0..re * rp).map(|ab| f32c(t.core[ab * block + anm])));
        }
        let u = fourier(base, &wigner.k, &tucker_electron(t, wigner));
        Self { rank_e: re, rank_p: rp, core, u, v: tucker_phonon(t, wigner, base), evec }
    }
}

impl PreTucker {
    pub fn build(t: &TuckerFactors, wigner: &Wigner, base: &VertexTable, evec: Vec<Cf>) -> Self {
        let (nb, nm, re, rp) = (base.nbnd, base.nmodes, t.rank_e, t.rank_p);
        let width = nb * nm * rp;
        // Rows (n,a,β,m), so that the four m of one entry of X are neighbours.
        let core = Split::from_fn(width * nb, re, |i, alpha| {
            let (m, beta, a, n) = (i % nb, i / nb % rp, i / nb / rp % nm, i / nb / rp / nm);
            t.core[(((alpha * rp + beta) * nm + a) * nb + n) * nb + m]
        });
        let electron = tucker_electron(t, wigner);
        let mut x = vec![Complex::new(0.0, 0.0); base.len() * width];
        x.par_chunks_mut(BLOCK * width).enumerate().for_each(|(block, rows)| {
            let ks = block * BLOCK..block * BLOCK + rows.len() / width;
            let contracted = core.mul(&electron.mul(&phases(base, &wigner.k, ks.clone())));
            for (column, (k, out)) in ks.zip(rows.chunks_exact_mut(width)).enumerate() {
                for (i, out) in out.iter_mut().enumerate() {
                    let sum = |m| contracted.get(i * nb + m, column) * base.cbm(k)[m];
                    *out = f32c((0..nb).map(sum).sum());
                }
            }
        });
        Self { rank_p: rp, x, v: tucker_phonon(t, wigner, base), evec }
    }
}

/// Momenta contracted together, as one matrix product per block.
const BLOCK: usize = 32;

/// A complex matrix as two real ones, for nalgebra's real matrix product
/// (vectorised; it has none for complex numbers).
struct Split {
    re: DMatrix<f64>,
    im: DMatrix<f64>,
}

impl Split {
    fn from_fn(rows: usize, columns: usize, f: impl Fn(usize, usize) -> Cf) -> Self {
        let z = DMatrix::from_fn(rows, columns, f);
        Self { re: z.map(|z| z.re), im: z.map(|z| z.im) }
    }
    fn mul(&self, other: &Split) -> Split {
        Split {
            re: &self.re * &other.re - &self.im * &other.im,
            im: &self.re * &other.im + &self.im * &other.re,
        }
    }
    fn get(&self, i: usize, j: usize) -> Cf {
        Cf::new(self.re[(i, j)], self.im[(i, j)])
    }
}

/// e^{2πi p·R}, rows R of `grid`, columns the momenta `points`.
fn phases(base: &VertexTable, grid: &WsGrid, points: Range<usize>) -> Split {
    let first = points.start;
    Split::from_fn(grid.nr(), points.len(), |r, p| phase(base.point(first + p), grid.irvec[r]))
}

/// Σ_R e^{2πi p·R} coef(i,R) for every grid momentum p, `[p][i]`.
fn fourier(base: &VertexTable, grid: &WsGrid, coef: &Split) -> Vec<C32> {
    let width = coef.re.nrows();
    let mut out = vec![Complex::new(0.0, 0.0); base.len() * width];
    out.par_chunks_mut(BLOCK * width).enumerate().for_each(|(block, rows)| {
        let first = block * BLOCK;
        let sums = coef.mul(&phases(base, grid, first..first + rows.len() / width));
        for (p, out) in rows.chunks_exact_mut(width).enumerate() {
            out.iter_mut().enumerate().for_each(|(i, out)| *out = f32c(sums.get(i, p)));
        }
    });
    out
}

/// 1/d for a Wigner-Seitz degeneracy; d = 0 means the vector does not contribute.
pub(crate) fn inverse(degeneracy: i32) -> f64 {
    if degeneracy > 0 { 1.0 / degeneracy as f64 } else { 0.0 }
}

#[inline(always)]
pub(crate) fn row<T>(values: &[T], index: usize, width: usize) -> &[T] {
    &values[index * width..][..width]
}

#[inline(always)]
fn f64c(z: C32) -> Cf {
    Cf::new(z.re as f64, z.im as f64)
}

pub(crate) fn f32c(z: Cf) -> C32 {
    Complex::new(z.re as f32, z.im as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::on_demand::{OnDemandMcp, OnDemandSvd, OnDemandTucker};
    use crate::vertex_table::{DEFAULT_PHFREQ_CUTOFF_EV, Tab};
    use rand::{RngExt, SeedableRng};

    const N: usize = 3;
    const NB: usize = 2;
    const NM: usize = 6;
    const NRE: usize = 5;
    const NRP: usize = 7;

    struct Setup {
        rng: rand::rngs::StdRng,
        wigner: Wigner,
        base: VertexTable,
        evec: Vec<Cf>,
    }

    impl Setup {
        fn new() -> Self {
            let mut rng = rand::rngs::StdRng::seed_from_u64(3);
            let nk = N.pow(3);
            let mut vectors = |count: usize| -> Vec<[i64; 3]> {
                (0..count).map(|_| [0; 3].map(|_: i64| rng.random_range(-2..=2))).collect()
            };
            let (re, rp) = (vectors(NRE), vectors(NRP));
            // Phonon weights differ between the two atoms, and one is zero.
            let weights = |nr: usize, d1: usize, d2: usize| -> Vec<i32> {
                (0..nr * d1 * d2).map(|i| ((i / (d1 * d2) + i % d2) % 4) as i32).collect()
            };
            let electron = (0..NRE).flat_map(|r| [r as i32 % 3 + 1; NB * NB]).collect();
            let wigner = Wigner {
                k: WsGrid::from_parts(re, NB, NB, electron),
                q: WsGrid::from_parts(vec![], 2, 2, vec![]),
                g: WsGrid::from_parts(rp, NB, 2, weights(NRP, NB, 2)),
            };
            let mut z = |count| random(&mut rng, count);
            let (cbm_evec, long_ev, evec) = (z(nk * NB), z(nk * NM), z(nk * NM * NM));
            let base = VertexTable {
                grid_n: N,
                nbnd: NB,
                nmodes: NM,
                pair_offsets: vec![0; NB * NB + 1],
                s: vec![],
                wtab: Tab::F32(vec![]),
                bra_band: vec![],
                vtab: Tab::F32(vec![]),
                cbm_evec,
                electron_ev: vec![0.0; nk],
                phonon_ev: vec![1.0; nk * NM],
                long_ev,
                phfreq_cutoff_ev: DEFAULT_PHFREQ_CUTOFF_EV,
            };
            Self { rng, wigner, base, evec }
        }

        /// The formula of the module docs, term by term in f64.
        fn direct(&self, epmat: &EpmatWp, k: usize, q: usize, nu: usize) -> Cf {
            let (base, kp) = (&self.base, self.base.wrap_add(k, q));
            let mut out = Cf::new(0.0, 0.0);
            for i in 0..NRE * NRP * NM * NB * NB {
                let (m, n, a) = (i % NB, i / NB % NB, i / (NB * NB) % NM);
                let (rp, re) = (i / (NB * NB * NM) % NRP, i / (NB * NB * NM * NRP));
                out += self.evec[(q * NM + nu) * NM + a]
                    * base.cbm(kp)[n].conj()
                    * base.cbm(k)[m]
                    * phase(base.point(k), self.wigner.k.irvec[re])
                    * phase(base.point(q), self.wigner.g.irvec[rp])
                    * inverse(self.wigner.k.ndegen(re, n, m))
                    * inverse(self.wigner.g.ndegen(rp, 0, a / 3))
                    * epmat.g(re, rp, a, n, m);
            }
            out * RY_TO_EV
        }

        fn assert_is(
            &self,
            kernel: &dyn ShortVertex,
            expected: impl Fn(usize, usize, usize) -> Cf,
        ) {
            // f32 tables: errors are relative to the largest value.
            let (mut error, mut largest) = (0.0_f64, 0.0_f64);
            for i in 0..self.base.len().pow(2) * NM {
                let (nu, q, k) = (i % NM, i / NM % self.base.len(), i / NM / self.base.len());
                let g = kernel.short(&self.base, k, self.base.wrap_add(k, q), q, nu);
                let expected = expected(k, q, nu);
                error = error.max((g - expected).norm());
                largest = largest.max(expected.norm());
            }
            assert!(error < 2e-6 * largest, "error {error}, largest value {largest}");
        }
    }

    fn random(rng: &mut rand::rngs::StdRng, count: usize) -> Vec<Cf> {
        (0..count)
            .map(|_| Cf::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
            .collect()
    }

    #[test]
    fn modes_of_equal_frequency_are_rotated_into_the_basis_of_the_table() {
        let mut s = Setup::new();
        let nm = 4;
        // Modes 1 and 2 have one frequency.
        let omega = [0.01, 0.05, 0.05 + 1e-9, 0.08];
        let cart = random(&mut s.rng, nm);
        let project = |evec: &[Cf]| -> Vec<Cf> {
            evec.chunks_exact(nm).map(|e| e.iter().zip(&cart).map(|(e, g)| e * g).sum()).collect()
        };
        let old = random(&mut s.rng, nm * nm);
        // Another basis: phases on modes 0 and 3, a unitary on 1 and 2.
        let (c, x) = (Cf::from_polar(0.6, 0.3), Cf::from_polar(0.8, 1.1));
        let mut new = old.clone();
        for a in 0..nm {
            let (p, r) = (old[nm + a], old[2 * nm + a]);
            (new[nm + a], new[2 * nm + a]) = (c * p + x * r, -x.conj() * p + c.conj() * r);
            new[a] *= Cf::cis(2.0);
            new[3 * nm + a] *= Cf::cis(-1.0);
        }
        let (target, mut long) = (project(&old), project(&new));
        assert!((long[1] - target[1]).norm() > 0.1);
        assert!(align_modes(&omega, &omega, &target, &mut long, &mut new));
        // Vectors and long part belong together again, and Σ_ν E_ν E_ν† of the
        // pair is what it was.
        assert!(project(&new).iter().zip(&target).all(|(a, b)| (a - b).norm() < 1e-12));
        for ab in 0..nm * nm {
            let pair = |e: &[Cf]| -> Cf {
                (1..3).map(|nu| e[nu * nm + ab / nm] * e[nu * nm + ab % nm].conj()).sum()
            };
            assert!((pair(&new) - pair(&old)).norm() < 1e-12);
        }
        // Bases that differ only by rounding stay equal to rounding.
        for angle in [0.0, 1e-13, 1e-12, 1e-10, 1e-7] {
            let mut near = old.clone();
            for a in 0..nm {
                let (p, r) = (old[nm + a], old[2 * nm + a]);
                (near[nm + a], near[2 * nm + a]) = (p + angle * r, r - angle * p);
            }
            let mut long = project(&near);
            assert!(align_modes(&omega, &omega, &target, &mut long, &mut near));
            for (a, b) in long.iter().chain(&project(&near)).zip(target.iter().cycle()) {
                assert!((a - b).norm() < 1e-13 + 10.0 * angle * angle, "angle {angle}: {a} {b}");
            }
        }
        // Another frequency or another strength is an error.
        let shifted = omega.map(|w| w + 1e-4);
        assert!(!align_modes(&omega, &shifted, &target, &mut long.clone(), &mut new.clone()));
        let stronger: Vec<Cf> = target.iter().map(|z| z * 1.01).collect();
        assert!(!align_modes(&omega, &omega, &stronger, &mut long, &mut new));
    }

    #[test]
    fn uncompressed_and_svd_kernels_are_the_wannier_sum() {
        let mut s = Setup::new();
        let data = random(&mut s.rng, NB * NB * NRE * NM * NRP);
        let epmat = EpmatWp { nbnd: NB, nrr_k: NRE, nmodes: NM, nrr_g: NRP, data };
        let direct = |k, q, nu| s.direct(&epmat, k, q, nu);
        s.assert_is(&WannierSum::new(&epmat, &s.wigner, s.evec.clone()), direct);
        // Every singular value kept: the same vertex.
        let svd = EphSvd::compress(&epmat, 1e-13, NRE);
        s.assert_is(&NativeSvd::build(&svd, &s.wigner, &s.base, s.evec.clone()), direct);
        s.assert_is(&OnDemandSvd::build(&svd, &s.wigner, s.evec.clone()), direct);
        let slices = EphSvd::compress_slices(&epmat, 1e-13, NRE);
        let kernel = OnDemandSvd::build(&slices, &s.wigner, s.evec.clone());
        assert!(kernel.components.iter().all(|(.., displacements)| displacements.len() == 1));
        s.assert_is(&kernel, direct);
    }

    #[test]
    fn both_tucker_kernels_are_the_wannier_sum_of_the_rebuilt_tensor() {
        let mut s = Setup::new();
        let (rank_e, rank_p) = (3, 4);
        let t = TuckerFactors {
            rank_e,
            rank_p,
            a: random(&mut s.rng, NRE * rank_e),
            b: random(&mut s.rng, NRP * rank_p),
            core: random(&mut s.rng, rank_e * rank_p * NM * NB * NB),
        };
        let mut data = Vec::new();
        for i in 0..NB * NB * NRE * NM * NRP {
            let (n, m, re) = (i % NB, i / NB % NB, i / (NB * NB) % NRE);
            let (a, rp) = (i / (NB * NB * NRE) % NM, i / (NB * NB * NRE * NM));
            data.push(
                (0..rank_e * rank_p)
                    .map(|ab| {
                        t.core[((ab * NM + a) * NB + n) * NB + m]
                            * t.a[re * rank_e + ab / rank_p]
                            * t.b[rp * rank_p + ab % rank_p]
                    })
                    .sum(),
            );
        }
        let epmat = EpmatWp { nbnd: NB, nrr_k: NRE, nmodes: NM, nrr_g: NRP, data };
        let direct = |k, q, nu| s.direct(&epmat, k, q, nu);
        s.assert_is(&NativeTucker::build(&t, &s.wigner, &s.base, s.evec.clone()), direct);
        s.assert_is(&PreTucker::build(&t, &s.wigner, &s.base, s.evec.clone()), direct);
        s.assert_is(&OnDemandTucker::build(&t, &s.wigner, &s.base, s.evec.clone()), direct);
    }

    #[test]
    fn mcp_and_shared_svd_kernels_match_their_formulas() {
        let mut s = Setup::new();
        let (nk, rank) = (s.base.len(), 5);
        let electron = random(&mut s.rng, nk * rank * NB * 2);
        let phonon = random(&mut s.rng, nk * rank * NM);
        let narrow = |z: &[Cf]| z.iter().map(|&z| f32c(z)).collect::<Vec<_>>();
        let native = NativeMcp {
            rank,
            electron: narrow(&electron),
            phonon: narrow(&phonon),
            evec: s.evec.clone(),
        };
        let (base, evec) = (&s.base, &s.evec);
        s.assert_is(&native, |k, q, nu| {
            let (kp, mq, mut out) = (base.wrap_add(k, q), base.neg(q), Cf::new(0.0, 0.0));
            let f = |p, g, i, ac| electron[((p * rank + g) * NB + i) * 2 + ac];
            for x in 0..rank * NM * NB * NB {
                let (j, i, a, g) = (x % NB, x / NB % NB, x / (NB * NB) % NM, x / (NB * NB * NM));
                let b = |q| phonon[(q * rank + g) * NM + a];
                out += evec[(q * NM + nu) * NM + a]
                    * base.cbm(kp)[i].conj()
                    * base.cbm(k)[j]
                    * (f(kp, g, i, 0).conj() * b(q) * f(k, g, j, 1)
                        + f(kp, g, i, 1).conj() * b(mq).conj() * f(k, g, j, 0));
            }
            out * RY_TO_EV
        });

        // The contracted table of the same factors is the optimised evaluation.
        let mut table = crate::mcp::McpTable {
            grid_n: N,
            nmodes: NM,
            rank,
            etab: vec![Complex::new(0.0, 0.0); nk * rank * 2],
            ptab: vec![Complex::new(0.0, 0.0); nk * NM * rank * 2],
        };
        for p in 0..nk {
            for g in 0..rank {
                for ac in 0..2 {
                    table.etab[(p * rank + g) * 2 + ac] = f32c(
                        (0..NB)
                            .map(|i| base.cbm(p)[i] * electron[((p * rank + g) * NB + i) * 2 + ac])
                            .sum(),
                    );
                }
                for nu in 0..NM {
                    let sum = |f: &dyn Fn(usize) -> Cf| -> C32 {
                        f32c(
                            (0..NM).map(|a| evec[(p * NM + nu) * NM + a] * f(a)).sum::<Cf>()
                                * RY_TO_EV,
                        )
                    };
                    let at = ((p * NM + nu) * rank + g) * 2;
                    table.ptab[at] = sum(&|a| phonon[(p * rank + g) * NM + a]);
                    table.ptab[at + 1] = sum(&|a| phonon[(base.neg(p) * rank + g) * NM + a].conj());
                }
            }
        }
        s.assert_is(&native, |k, q, nu| table.short(k, base.wrap_add(k, q), q, nu));

        let (w, v) = (random(&mut s.rng, nk * NB * rank), random(&mut s.rng, nk * NM * rank));
        let shared = SharedSvd { rank, w: narrow(&w), v: narrow(&v) };
        let base = &s.base;
        s.assert_is(&shared, |k, q, nu| {
            (0..NB * rank)
                .map(|i| {
                    base.cbm(base.wrap_add(k, q))[i / rank].conj()
                        * w[k * NB * rank + i]
                        * v[(q * NM + nu) * rank + i % rank]
                })
                .sum()
        });
    }
    #[test]
    fn a_raw_mcp_fit_gives_the_same_vertex_native_and_contracted() {
        use crate::mcp::{RawMcp, SmoothFit};
        let mut s = Setup::new();
        let (rank, vectors) = (3, vec![[0, 0, 0], [1, 0, -1], [0, 2, 1]]);
        let count = vectors.len() * rank;
        let (alpha, zeta) = (random(&mut s.rng, count * NB), random(&mut s.rng, count * NB));
        let beta = random(&mut s.rng, count * NM);
        let sum = |p: usize, coef: &[Cf], inner: usize, x: usize, gamma: usize| -> Cf {
            (vectors.iter().enumerate())
                .map(|(r, &v)| phase(s.base.point(p), v) * coef[(r * inner + x) * rank + gamma])
                .sum()
        };
        let direct = |k: usize, q: usize, nu: usize| -> Cf {
            let (base, kp, mq) = (&s.base, s.base.wrap_add(k, q), s.base.neg(q));
            let u = |p, coef: &[Cf], g| -> Cf {
                (0..NB).map(|i| base.cbm(p)[i] * sum(p, coef, NB, i, g)).sum()
            };
            let b = |f: &dyn Fn(usize) -> Cf| -> Cf {
                (0..NM).map(|a| s.evec[(q * NM + nu) * NM + a] * f(a)).sum()
            };
            (0..rank)
                .map(|g| {
                    u(kp, &alpha, g).conj() * b(&|a| sum(q, &beta, NM, a, g)) * u(k, &zeta, g)
                        + u(kp, &zeta, g).conj()
                            * b(&|a| sum(mq, &beta, NM, a, g).conj())
                            * u(k, &alpha, g)
                })
                .sum()
        };
        let electron = SmoothFit {
            rank,
            nbnd: NB,
            vectors: vectors.clone(),
            alpha: alpha.clone(),
            zeta: zeta.clone(),
        };
        let fit = RawMcp { electron, nmodes: NM, beta: beta.clone() };
        s.assert_is(&fit.native(&s.base, s.evec.clone()), direct);
        s.assert_is(&OnDemandMcp::build(&fit, s.evec.clone()), direct);
        s.assert_is(&fit.table(&s.base, &s.evec), direct);
    }
}
