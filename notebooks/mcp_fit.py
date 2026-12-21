"""Fit MCP factors of rank R to the short-range vertex g_S(k,q,ν) of the CBM band.

Model (the form `src/mcp.rs` evaluates):

    g(k,q,ν) = Σ_γ conj(a_γ(k+q)) b_γ(q,ν) c_γ(k) + conj(c_γ(k+q)) b̃_γ(q,ν) a_γ(k)

Electron factors, two parametrisations:

  free    a_γ(k), c_γ(k) are free numbers on the grid of the fit. Such factors
          exist on that grid only.
  smooth  a_γ(k) = Σ_i U_i(k) A_γ(i,k),  A_γ(i,k) = Σ_R exp(2πi k·R) α_γ(i,R)
          (same for c with its own coefficients). U(k) is the CBM eigenvector
          the table contracted g_S with, i an orbital, R the lattice vectors
          with |R|² <= SHELLS·a²/4. A_γ is a short Fourier series, so it is
          defined at every k and the factors can be put on any grid.

Phonon factors b, b̃ are never parametrised: for given a and c the squared
error is quadratic in them and separates over q, so they are the exact
least-squares solution at each q (variable projection). On a new grid they are
solved again from the vertex on that grid.

Loss: Σ |g − g_S|² / Σ |g_S|² over q ≠ 0 (Γ is never sampled), no weights,
minimised over the electron parameters by L-BFGS. The result depends on the
random start.

    mcp_fit.py fit   <g.bin> <evec.bin> <fit.npz> <rank>
    mcp_fit.py apply <fit.npz> <g.bin> <evec.bin> [<factors.bin>]
    mcp_fit.py export <fit.npz> <fit.bin>
    mcp_fit.py check

`<g.bin> <evec.bin>` come from `GRID_N=<n> cargo run --release --example
mcp_accuracy -- dump <g.bin> <evec.bin>`; the grid is read off the file size.
`apply` puts a fit on the grid of the given dump (any grid for a smooth fit),
prints the relative Frobenius error there, and writes `<factors.bin>` for
`McpTable::load_raw`. `export` writes the parameters of a smooth fit for the
`mcp-table` subcommand of the Rust binary, which builds the table on a
production grid without a vertex dump. `check` is the self-test.

Environment: SHELLS (smooth fit with that cutoff; unset = free), ITERS (L-BFGS
iterations, default 300), SEED (default 0), START (a `<fit.npz>` of the same
rank and support to continue from, e.g. a fit on a coarser grid), STRIDE (`apply`: also solve b from
every STRIDE-th k per axis only and report the error over all k; default 1).

PyTorch and Numba are not in the notebook environment; run with a throwaway one:

    uv run --no-project --with torch --with numpy --with numba \
        --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
        python notebooks/mcp_fit.py ...
"""

import os
import sys
import time

import numpy as np
import torch
from numba import njit, prange

NMODES, NBND = 6, 4
RIDGE = 1e-10  # relative to the mean diagonal of the normal matrix
CHUNK = 2**25  # elements of one [q chunk, k, R] work array
# ponytail: LiF only. Metric a_i·a_j of the fcc primitive vectors of
# crystal.fmt in units of a²/4; read crystal.fmt if another lattice comes up.
METRIC = np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]])

torch.set_default_dtype(torch.float64)


def grid_points(n):
    """Integer coordinates [k, 3]; flat index = (i·n + j)·n + l as in VertexTable."""
    idx = np.arange(n**3)
    return np.stack([idx // n**2, idx // n % n, idx % n], axis=-1)


def kplus_index(n, sign=1):
    """kp[q, k] = flat index of k+q (of k−q for sign = −1)."""
    ijk = grid_points(n)
    s = (ijk[None, :, :] + sign * ijk[:, None, :]) % n
    return torch.from_numpy((s[..., 0] * n + s[..., 1]) * n + s[..., 2])


def load(g_path, evec_path):
    """n, g_S as [q, k, ν], U as [k, orbital]."""
    g = np.fromfile(g_path, dtype=np.complex128)
    nk = round((g.size / NMODES) ** 0.5)
    n = round(nk ** (1 / 3))
    assert n**3 == nk and nk * nk * NMODES == g.size, "not a g_S dump"
    u = np.fromfile(evec_path, dtype=np.complex128).reshape(nk, NBND)
    g = torch.from_numpy(g.reshape(nk, nk, NMODES)).transpose(0, 1).contiguous()
    return n, g, torch.from_numpy(u)


def support(shells):
    """Lattice vectors R (integer coordinates) with R·METRIC·R <= shells."""
    m = int(shells**0.5) + 1  # the smallest eigenvalue of METRIC is 1
    r = np.stack(np.meshgrid(*[np.arange(-m, m + 1)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    return r[np.einsum("ri,ij,rj->r", r, METRIC, r) <= shells]


def basis(n, u, vectors):
    """M[k, (R, i)] = exp(2πi k·R) U_i(k), so that a = M α."""
    assert len({tuple(v) for v in vectors % n}) == len(vectors), "support aliases on this grid"
    phase = np.exp(2j * np.pi * (grid_points(n) @ vectors.T) / n)
    return (torch.from_numpy(phase)[:, :, None] * u[:, None, :]).reshape(n**3, -1)


def corr(f, h, n):
    """Σ_k f[k+q] h[k] for every q, by FFT; f and h are [k, ...]."""
    shape = (n, n, n) + f.shape[1:]
    dim = (0, 1, 2)
    out = torch.fft.ifftn(torch.fft.fftn(f.reshape(shape), dim=dim)
                          * torch.fft.ifftn(h.reshape(shape), dim=dim), dim=dim)
    return out.reshape(f.shape) * n**3


def gram(a, c, n):
    """Normal matrix [q, 2R, 2R] of the design x = [conj(a(k+q)) c(k), conj(c(k+q)) a(k)].

    Every entry is a sum over k of (function of k+q)·(function of k).
    """
    def outer(x, y):
        return x[:, :, None] * y[:, None, :].conj()

    g11 = corr(outer(a, a), outer(c, c).conj(), n)
    g22 = corr(outer(c, c), outer(a, a).conj(), n)
    g12 = corr(outer(a, c), outer(c, a).conj(), n)
    return torch.cat([torch.cat([g11, g12], dim=2), torch.cat([g12.mH, g22], dim=2)], dim=1)


def q_chunks(nk, rank):
    step = max(1, CHUNK // (nk * rank))
    return [slice(q, min(q + step, nk)) for q in range(0, nk, step)]


def design_conj(a, c, kp, qs, ks=slice(None)):
    """conj(x) for the q in `qs` and the k in `ks`: two arrays [q, k, R]."""
    index = kp[qs, ks]

    def shifted(x):  # x(k+q); index_select because its gradient is far faster than x[index]'s
        return x.index_select(0, index.reshape(-1)).view(*index.shape, -1)

    return shifted(a) * c[ks].conj(), shifted(c) * a[ks].conj()


# The two sums over all (k, q, γ) are the whole cost of a fit. As PyTorch
# array expressions they run on one core through large temporaries; as plain
# parallel loops they are several times faster.
@njit(parallel=True, fastmath=True)
def _rhs(a, c, g, kp, out):
    rank = a.shape[1]
    for q in prange(len(a)):
        for k in range(len(a)):
            p = kp[q, k]
            for gamma in range(rank):
                x1 = a[p, gamma] * np.conj(c[k, gamma])
                x2 = c[p, gamma] * np.conj(a[k, gamma])
                for nu in range(g.shape[2]):
                    out[q, gamma, nu] += x1 * g[q, k, nu]
                    out[q, rank + gamma, nu] += x2 * g[q, k, nu]


@njit(parallel=True, fastmath=True)
def _rhs_grad(a, c, g, d, kp, km, ga, gc):
    """Gradient of Re Σ conj(d)·rhs in PyTorch's convention (∂/∂Re + i ∂/∂Im).

    With w(q,k,γ) = Σ_ν g(q,k,ν) conj(d(q,γ,ν)) (w1 for the first R rows of
    d, w2 for the rest) the sum is Re Σ a(k+q) conj(c(k)) w1 + c(k+q) conj(a(k)) w2.
    Row p of a gradient collects the terms with k = p and those with k+q = p.
    """
    rank = a.shape[1]
    for p in prange(len(a)):
        for q in range(len(a)):
            up, down = kp[q, p], km[q, p]  # p+q, p−q
            for gamma in range(rank):
                w1 = w2 = v1 = v2 = 0j
                for nu in range(g.shape[2]):
                    w1 += g[q, p, nu] * np.conj(d[q, gamma, nu])
                    w2 += g[q, p, nu] * np.conj(d[q, rank + gamma, nu])
                    v1 += g[q, down, nu] * np.conj(d[q, gamma, nu])
                    v2 += g[q, down, nu] * np.conj(d[q, rank + gamma, nu])
                ga[p, gamma] += c[up, gamma] * w2 + c[down, gamma] * np.conj(v1)
                gc[p, gamma] += a[up, gamma] * w1 + a[down, gamma] * np.conj(v2)


def rhs(a, c, g, kp):
    """Σ_k conj(x) g_S, [q, 2R, ν]."""
    out = np.zeros((len(a), 2 * a.shape[1], g.shape[2]), dtype=np.complex128)
    _rhs(a.detach().numpy(), c.detach().numpy(), g.numpy(), kp.numpy(), out)
    return torch.from_numpy(out)


def solve(gm, r):
    scale = gm.diagonal(dim1=-2, dim2=-1).real.mean()
    return torch.linalg.solve(gm + RIDGE * scale * torch.eye(gm.shape[-1], dtype=gm.dtype), r)


def residual(gm, r, d, norm_q):
    """Σ_{k,ν} |x d − g_S|² per q, for any d."""
    return (norm_q - 2 * (d.conj() * r).sum(dim=(1, 2)).real
            + torch.einsum("qgn,qgh,qhn->q", d.conj(), gm, d).real)


def relative_error(resid, norm_q):
    # q = 0 is index 0; an exact fit can round to just below zero.
    return max((resid[1:].sum() / norm_q[1:].sum()).item(), 0.0)


def loss_and_grad(a, c, g, kp, km, n, norm_q):
    """Loss with b, b̃ projected out; leaves its gradient in the graph of a and c.

    The gradient is that of the squared error at fixed d = (b, b̃): d is the
    minimiser, so its own variation does not contribute (envelope theorem).
    """
    total = norm_q[1:].sum()
    with torch.no_grad():
        gm, r = gram(a, c, n), rhs(a, c, g, kp)
        d = solve(gm, r)
        loss = residual(gm, r, d, norm_q)[1:].sum() / total
        d[0] = 0  # q = 0 is not in the loss
    al, cl = a.detach().requires_grad_(), c.detach().requires_grad_()
    (torch.einsum("qgn,qgh,qhn->", d.conj(), gram(al, cl, n), d).real / total).backward()
    ga, gc = np.zeros(a.shape, dtype=np.complex128), np.zeros(c.shape, dtype=np.complex128)
    _rhs_grad(a.detach().numpy(), c.detach().numpy(), g.numpy(), d.numpy(), kp.numpy(),
              km.numpy(), ga, gc)
    al.grad -= 2 * torch.from_numpy(ga) / total
    cl.grad -= 2 * torch.from_numpy(gc) / total
    torch.autograd.backward([a, c], [al.grad, cl.grad])
    return loss


def fit(n, g, u, rank, vectors, seed, iters, warm=None):
    kp, km = kplus_index(n), kplus_index(n, -1)
    norm_q = (g.abs() ** 2).sum(dim=(1, 2))
    gen = torch.Generator().manual_seed(seed)
    if vectors is None:
        m, start = None, torch.ones(n**3)
    else:
        m = basis(n, u, vectors)
        # Start from factors that are already smooth: coefficients decay with |R|.
        decay = np.exp(-np.einsum("ri,ij,rj->r", vectors, METRIC, vectors) / 4)
        start = torch.from_numpy(np.repeat(decay, NBND))
    alpha, zeta = [(torch.randn(len(start), rank, dtype=torch.complex128, generator=gen)
                    * start[:, None]) for _ in range(2)]
    if warm is not None:  # continue an earlier fit, e.g. one from a coarser grid
        assert warm["alpha"].shape == alpha.shape, "START has another rank or support"
        alpha, zeta = torch.from_numpy(warm["alpha"]), torch.from_numpy(warm["zeta"])
    alpha.requires_grad_(), zeta.requires_grad_()
    opt = torch.optim.LBFGS([alpha, zeta], max_iter=iters, history_size=30,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-12,
                            tolerance_change=1e-14)
    calls, begin = 0, time.time()

    def closure():
        nonlocal calls
        opt.zero_grad()
        a, c = (alpha, zeta) if m is None else (m @ alpha, m @ zeta)
        loss = loss_and_grad(a, c, g, kp, km, n, norm_q)
        calls += 1
        if calls % 25 == 0:
            print(f"  evaluation {calls}: squared error {loss.item():.4e}, "
                  f"{time.time() - begin:.0f} s", flush=True)
        return loss

    opt.step(closure)
    return alpha.detach(), zeta.detach()


def apply(alpha, zeta, vectors, n, g, u, stride):
    """Factors on the grid of g; returns (a, c, d, error, error with b from a k subgrid)."""
    kp = kplus_index(n)
    norm_q = (g.abs() ** 2).sum(dim=(1, 2))
    if vectors is None:
        assert len(alpha) == n**3, "a free fit lives on its own grid only"
        a, c = alpha, zeta
    else:
        m = basis(n, u, vectors)
        a, c = m @ alpha, m @ zeta
    gm, r = gram(a, c, n), rhs(a, c, g, kp)
    d = solve(gm, r)
    error = relative_error(residual(gm, r, d, norm_q), norm_q) ** 0.5
    error_sub = None
    if stride > 1:
        ks = torch.from_numpy(np.flatnonzero((grid_points(n) % stride == 0).all(axis=1)))
        d_sub = []
        for qs in q_chunks(len(a), a.shape[1]):
            xc = torch.cat(design_conj(a, c, kp, qs, ks), dim=2)  # [q, k, 2R]
            d_sub.append(solve(xc.transpose(1, 2) @ xc.conj(), xc.transpose(1, 2) @ g[qs][:, ks]))
        error_sub = relative_error(residual(gm, r, torch.cat(d_sub), norm_q), norm_q) ** 0.5
    return a, c, d, error, error_sub


def check():
    """FFT normal matrix, projected loss and envelope gradient against brute force."""
    n, rank = 4, 2
    nk = n**3
    gen = torch.Generator().manual_seed(1)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.complex128, generator=gen)

    g, u = rand(nk, nk, NMODES), rand(nk, NBND)
    kp, norm_q = kplus_index(n), (g.abs() ** 2).sum(dim=(1, 2))
    m = basis(n, u, support(2))
    assert m.shape[1] == 13 * NBND
    alpha, zeta = rand(m.shape[1], rank).requires_grad_(), rand(m.shape[1], rank).requires_grad_()

    def brute(a, c):
        x = torch.cat([y.conj() for y in design_conj(a, c, kp, slice(None))], dim=2)  # [q, k, 2R]
        d = torch.linalg.solve(x.mH @ x, x.mH @ g)
        return ((x @ d - g).abs() ** 2).sum(dim=(1, 2)), x

    a, c = m @ alpha, m @ zeta
    resid, x = brute(a, c)
    assert torch.allclose(gram(a, c, n), x.mH @ x)
    reference = resid[1:].sum() / norm_q[1:].sum()
    reference.backward()
    expected = alpha.grad.clone(), zeta.grad.clone()
    alpha.grad, zeta.grad = None, None
    loss = loss_and_grad(m @ alpha, m @ zeta, g, kp, kplus_index(n, -1), n, norm_q)
    assert torch.allclose(loss, reference.detach())
    assert torch.allclose(alpha.grad, expected[0], atol=1e-9)
    assert torch.allclose(zeta.grad, expected[1], atol=1e-9)
    # A vertex that is exactly of the model's form is reproduced, also by a k subgrid.
    d = rand(nk, 2 * rank, NMODES)
    _, _, _, error, error_sub = apply(alpha.detach(), zeta.detach(), support(2), n,
                                      x.detach() @ d, u, 2)
    assert error_sub is not None and max(error, error_sub) < 1e-6, (error, error_sub)
    print("ok")


def main():
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "check":
        check()
    elif mode == "fit":
        n, g, u = load(args[0], args[1])
        rank, seed = int(args[3]), int(os.environ.get("SEED", 0))
        shells = os.environ.get("SHELLS")
        vectors = support(int(shells)) if shells else None
        print(f"grid {n}, rank {rank}, seed {seed}, "
              + ("free factors" if vectors is None else f"{len(vectors)} lattice vectors"),
              flush=True)
        warm = np.load(os.environ["START"]) if "START" in os.environ else None
        alpha, zeta = fit(n, g, u, rank, vectors, seed, int(os.environ.get("ITERS", 300)), warm)
        np.savez(args[2], alpha=alpha.numpy(), zeta=zeta.numpy(),
                 vectors=np.zeros((0, 3), dtype=int) if vectors is None else vectors)
        error = apply(alpha, zeta, vectors, n, g, u, 1)[3]
        print(f"frobenius {error:.4e} on the fit grid {n}", flush=True)
    elif mode == "apply":
        saved = np.load(args[0])
        vectors = saved["vectors"] if len(saved["vectors"]) else None
        n, g, u = load(args[1], args[2])
        stride = int(os.environ.get("STRIDE", 1))
        with torch.no_grad():
            a, c, d, error, error_sub = apply(torch.from_numpy(saved["alpha"]),
                                              torch.from_numpy(saved["zeta"]), vectors, n, g, u,
                                              stride)
        print(f"frobenius {error:.4e} on grid {n}"
              + (f", {error_sub:.4e} with b from every {stride}th k" if stride > 1 else ""))
        if len(args) > 3:
            rank = a.shape[1]
            parts = [a, c, d[:, :rank].transpose(1, 2), d[:, rank:].transpose(1, 2)]  # b: [q, ν, γ]
            np.concatenate([p.contiguous().numpy().ravel() for p in parts]).astype("<c16").tofile(
                args[3])
    elif mode == "export":
        # The file `SmoothFit::load` (src/mcp.rs) reads; `mcp-table` builds a table from it.
        saved = np.load(args[0])
        vectors, alpha = saved["vectors"], saved["alpha"]
        assert len(vectors), "a free fit lives on its own grid only"
        with open(args[1], "wb") as out:
            out.write(b"RMCMCPF1")
            out.write(np.array([alpha.shape[1], len(vectors), NBND], dtype="<u8").tobytes())
            out.write(vectors.astype("<i8").tobytes())
            out.write(alpha.astype("<c16").tobytes() + saved["zeta"].astype("<c16").tobytes())
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
