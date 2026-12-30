"""MCP of the uncompressed tensor in the orbital and displacement basis ("raw MCP").

The method of Luo, Seshan, Le, Bernardi (arXiv:2611.36608), as far as the paper
describes it, next to the fit of the contracted vertex in `mcp_fit.py`:

    g_nm,κα(k,q) ≈ Σ_γ conj(A_γ(n,k+q)) B_γ(κα,q) C_γ(m,k)
                     + conj(C_γ(n,k+q)) B̃_γ(κα,q) A_γ(m,k)

n, m: final and initial orbital, κα: atomic displacement. A and C are free
numbers on the coarse 8³ grid. Loss: Σ |error|² over all orbital pairs, phonon
branches ν, k and q ≠ 0, relative to Σ |g|², with weights 1 (g_ν = Σ_κα E_ν,κα g_κα,
E the phonon eigenvectors with the zero-point amplitude).

Our own reading, because the supplement of the paper is not public:
- short-range tensor (the polar long-range part was subtracted before);
- weights 1, no constraint for the acoustic phonons;
- B, B̃ are not descended on but solved exactly for given A and C. The minimum
  is the same. The minimiser does not depend on the weights of the branches, so
  B is obtained directly in the displacement basis, where it is smooth in q;
- L-BFGS;
- finer grids: Fourier interpolation of A, B, B̃ and C from 8³.

    mcp_raw.py fit   <dataset> <fit.npz> <rank>
    mcp_raw.py apply <fit.npz> <dataset> <grid> [<factors.bin>]
    mcp_raw.py export <fit.npz> <fit.rmcraw>
    mcp_raw.py check [<dataset>]

`<dataset>` is `datasets/LiF`: the Wannier tensor, and the dumps
`mcp-fits/{g,evec,phonon}-n<grid>.bin` of `examples/mcp_accuracy.rs dump`.
`apply` puts the factors on a grid, contracts them with the eigenvectors, prints
the relative Frobenius error of the contracted vertex there and writes it for
`McpTable::load_raw` (`mcp_accuracy eval`, `ironmc cpu run <n> --mcp`). `export`
writes the Fourier series of A, B and C, from which `ironmc cpu run <n> --mcp`
makes the table of any grid itself, contracted or (`--native`) not. `check`
is the self-test; with a dataset it also compares the tensor built here with the
dumped vertex on 8³.

Environment: ITERS (L-BFGS iterations, default 400), SEED (default 0), START (a
<fit.npz> of `fit` to continue instead of random factors), PENALTY (λ of the
extra loss λ·Σ_γ |term γ|² / |g|², default 0; it keeps terms from growing and
cancelling each other, which breaks the interpolation). Same
throwaway Python environment as `mcp_fit.py`.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from mcp_fit import (METRIC, NBND, NMODES, corr, grid_points, kplus_index, load, relative_error,
                     residual, solve)
from numba import njit, prange
from shared_fit import load_phonon
from tucker import read_tensor

RY_TO_EV = 13.605698066
COARSE = 8


# --- the uncompressed tensor on a grid ---------------------------------------


def read_wigner(path):
    """R_e with the degeneracies [R_e, n, m], R_p with the degeneracies [R_p, orbital, atom]."""
    numbers = Path(path).read_text().split()
    nrr_k, nrr_q, nrr_g, nbnd, nat = map(int, numbers[:5])
    at, blocks = 5, []
    for nr, d1, d2 in [(nrr_k, nbnd, nbnd), (nrr_q, nat, nat), (nrr_g, nbnd, nat)]:
        block = np.array(numbers[at:at + nr * (4 + d1 * d2)], dtype=float).reshape(nr, -1)
        at += block.size
        blocks.append((block[:, :3].astype(int), block[:, 4:].reshape(nr, d1, d2)))
    assert at == len(numbers), "not a wigner.fmt file"
    return blocks[0], blocks[2]


def inverse(degeneracy):
    return np.divide(1, degeneracy, out=np.zeros_like(degeneracy), where=degeneracy > 0)


def tensor_on_grid(dataset, n):
    """g_nm,κα(k,q) in eV per displacement as [q, k, n, m, κα]."""
    (r_e, d_e), (r_p, d_p) = read_wigner(Path(dataset) / "wigner.fmt")
    # ponytail: LiF only, as in src/reconstruct.rs: d_p is the same for all orbitals.
    assert (d_p == d_p[:, :1]).all()
    d_p = np.repeat(d_p[:, 0], 3, axis=1)  # [R_p, κα]
    g = read_tensor(dataset)  # [R_e, R_p, κα, n, m]
    g = g * inverse(d_e)[:, None, None] * inverse(d_p)[None, :, :, None, None]
    ijk = grid_points(n)
    g = np.exp(2j * np.pi * (ijk @ r_e.T) / n) @ g.reshape(len(r_e), -1)
    g = g.reshape(n**3, len(r_p), -1).transpose(1, 0, 2).reshape(len(r_p), -1)
    g = np.exp(2j * np.pi * (ijk @ r_p.T) / n) @ g
    g = g.reshape(n**3, n**3, NMODES, NBND, NBND).transpose(0, 1, 3, 4, 2)
    return torch.from_numpy(np.ascontiguousarray(g)) * RY_TO_EV


def to_branches(g, e):
    """[q, ..., κα] to [q, ..., ν]."""
    return (g.reshape(len(g), -1, NMODES) @ e.transpose(1, 2)).view(g.shape)


def contract(g, u, kp):
    """Σ_nm conj(U_n(k+q)) g_nm U_m(k), [q, k, ...]."""
    return torch.einsum("qkn,qknmv,km->qkv", u[kp].conj(), g, u)


# --- least squares ------------------------------------------------------------
# As in mcp_fit.py, with the factors [k, orbital, γ] instead of [k, γ].


def gram(a, c, n):
    """Normal matrix [q, 2R, 2R] of x = [conj(A(n,k+q)) C(m,k), conj(C(n,k+q)) A(m,k)]."""
    def outer(x, y):
        return torch.einsum("kng,knd->kgd", x, y.conj())

    g11 = corr(outer(a, a), outer(c, c).conj(), n)
    g22 = corr(outer(c, c), outer(a, a).conj(), n)
    g12 = corr(outer(a, c), outer(c, a).conj(), n)
    return torch.cat([torch.cat([g11, g12], dim=2), torch.cat([g12.mH, g22], dim=2)], dim=1)


@njit(parallel=True, fastmath=True)
def _rhs(a, c, g, kp, out):
    nk, nb, rank = a.shape
    for q in prange(nk):
        t1, t2 = np.empty(rank, np.complex128), np.empty(rank, np.complex128)
        for k in range(nk):
            p = kp[q, k]
            for nu in range(g.shape[4]):
                for i in range(nb):
                    t1[:] = 0
                    t2[:] = 0
                    for j in range(nb):
                        z = g[q, k, i, j, nu]
                        for y in range(rank):
                            t1[y] += np.conj(c[k, j, y]) * z
                            t2[y] += np.conj(a[k, j, y]) * z
                    for y in range(rank):
                        out[q, nu, y] += a[p, i, y] * t1[y]
                        out[q, nu, rank + y] += c[p, i, y] * t2[y]


@njit(parallel=True, fastmath=True)
def _rhs_grad(a, c, g, d, kp, ga, gc):
    """Gradient of Re Σ conj(d)·rhs in PyTorch's convention; d is [q, ν, 2R].

    ga, gc are [block, k, orbital, γ]: every block of q has its own copy, summed
    by the caller, so that no two threads write to the same number.
    """
    nk, nb, rank = a.shape
    blocks = len(ga)
    for block in prange(blocks):
        w1, w2 = np.empty(rank, np.complex128), np.empty(rank, np.complex128)
        for q in range(block, nk, blocks):
            for k in range(nk):
                p = kp[q, k]
                for i in range(nb):
                    for j in range(nb):
                        w1[:] = 0
                        w2[:] = 0
                        for nu in range(g.shape[4]):
                            z = g[q, k, i, j, nu]
                            for y in range(rank):
                                w1[y] += z * np.conj(d[q, nu, y])
                                w2[y] += z * np.conj(d[q, nu, rank + y])
                        for y in range(rank):
                            ga[block, p, i, y] += c[k, j, y] * np.conj(w1[y])
                            gc[block, k, j, y] += a[p, i, y] * w1[y]
                            gc[block, p, i, y] += a[k, j, y] * np.conj(w2[y])
                            ga[block, k, j, y] += c[p, i, y] * w2[y]


def rhs(a, c, g, kp):
    """Σ_k,nm conj(x) g, [q, 2R, last axis of g]."""
    out = np.zeros((len(a), g.shape[4], 2 * a.shape[2]), dtype=np.complex128)
    _rhs(a.detach().numpy(), c.detach().numpy(), g.numpy(), kp.numpy(), out)
    return torch.from_numpy(out).transpose(1, 2).contiguous()


def penalised(gm, penalty):
    """Normal matrix of the loss plus penalty·Σ_γ |term γ|², summed like the loss."""
    return gm + penalty * torch.diag_embed(gm.diagonal(dim1=-2, dim2=-1))


def loss_and_grad(a, c, g, kp, n, norm_q, penalty=0.0):
    """Loss with B, B̃ projected out; sets a.grad and c.grad (envelope theorem)."""
    total = norm_q[1:].sum()
    with torch.no_grad():
        gm, r = penalised(gram(a, c, n), penalty), rhs(a, c, g, kp)
        d = solve(gm, r)
        loss = residual(gm, r, d, norm_q)[1:].sum() / total
        d[0] = 0  # q = 0 is not in the loss
    a.grad = c.grad = None
    (torch.einsum("qgn,qgh,qhn->", d.conj(), penalised(gram(a, c, n), penalty), d).real / total).backward()
    ga, gc = (np.zeros((torch.get_num_threads(), *a.shape), dtype=np.complex128) for _ in range(2))
    _rhs_grad(a.detach().numpy(), c.detach().numpy(), g.numpy(),
              d.transpose(1, 2).contiguous().numpy(), kp.numpy(), ga, gc)
    a.grad -= 2 * torch.from_numpy(ga.sum(axis=0)) / total
    c.grad -= 2 * torch.from_numpy(gc.sum(axis=0)) / total
    return loss


def fit(n, g, rank, seed, iters, start=None, penalty=0.0):
    """A, C as [k, orbital, γ]; g is [q, k, n, m, ν]. `start`: a finished fit to continue."""
    kp, norm_q = kplus_index(n), (g.abs() ** 2).sum(dim=(1, 2, 3, 4))
    gen = torch.Generator().manual_seed(seed)
    a, c = [torch.randn(n**3, NBND, rank, dtype=torch.complex128, generator=gen).requires_grad_()
            for _ in range(2)]
    if start:
        a, c = [torch.from_numpy(np.load(start)[name]).requires_grad_() for name in "ac"]
        assert a.shape == (n**3, NBND, rank), f"{start} has another rank"
    calls, begin = 0, time.time()

    def closure():
        nonlocal calls
        loss = loss_and_grad(a, c, g, kp, n, norm_q, penalty)
        calls += 1
        if calls % 25 == 0:
            print(f"  evaluation {calls}: squared error {loss.item():.4e}, "
                  f"{time.time() - begin:.0f} s", flush=True)
        return loss

    done, last = 0, float("inf")
    while True:
        opt = torch.optim.LBFGS([a, c], max_iter=iters - done, history_size=30,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-12,
                                tolerance_change=1e-14)
        opt.step(closure)
        done += opt.state[a]["n_iter"]
        # Only a continued fit starts L-BFGS again when it stops early, until
        # that gains less than 1e-4 of the error.
        loss = loss_and_grad(a, c, g, kp, n, norm_q, penalty).item() if start else 0.0
        if start:
            print(f"  L-BFGS stopped after {done} iterations: squared error {loss:.4e}", flush=True)
        if not start or done >= iters or loss > last * (1 - 1e-4):
            return a.detach(), c.detach()
        last = loss


# --- finer grids ----------------------------------------------------------------


def shortest_images(n):
    """For every lattice vector of the n³ supercell its shortest images: (index, R, 1/number)."""
    base = (grid_points(n) + n // 2) % n - n // 2
    shift = n * np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    images = base[:, None] + shift
    length = np.einsum("rsi,ij,rsj->rs", images, METRIC, images)
    index, which = np.nonzero(length == length.min(axis=1, keepdims=True))
    return index, images[index, which], 1 / np.bincount(index)[index]


def fourier_series(x, n):
    """R and x_R with x[k, ...] = Σ_R exp(i2π k·R) x_R on the n³ grid, R the shortest images."""
    index, r, weight = shortest_images(n)
    ijk, base = grid_points(n), (grid_points(n) + n // 2) % n - n // 2
    series = np.exp(-2j * np.pi * (base @ ijk.T) / n) @ x.reshape(len(x), -1) / n**3
    return r, (weight[:, None] * series[index]).reshape(-1, *x.shape[1:])


def interpolate(x, n, fine):
    """Fourier interpolation of x[k, ...] from the n³ to the fine³ grid."""
    r, series = fourier_series(x, n)
    return np.tensordot(np.exp(2j * np.pi * (grid_points(fine) @ r.T) / fine), series, axes=1)


def centre(a, c, d, n):
    """Put the largest Fourier coefficient of A and C at R = 0, for every γ.

    The fit leaves the phase exp(i2π k·R) of A and C open (B and B̃ take up
    exp(i2π q·R)). It does not change the vertex on the n³ grid, but the
    interpolated one.
    """
    rank, ijk = a.shape[2], grid_points(n)
    wave = np.exp(2j * np.pi * (ijk @ ijk.T) / n)  # [k, R]
    both = np.concatenate([a, c], axis=1)
    size = (np.abs(np.tensordot(wave.conj(), both, axes=(0, 0))) ** 2).sum(axis=1)  # [R, γ]
    shift = wave[:, size.argmax(axis=0)]  # [k, γ]
    d = d.copy()
    d[:, :rank] *= shift[:, :, None].conj()
    d[:, rank:] *= shift[:, :, None].conj()
    # conj(A(k+q)) C(k) gains exp(i2π q·R), as does conj(C(k+q)) A(k): B and B̃ lose it.
    return a * shift[:, None].conj(), c * shift[:, None].conj(), d


def contracted_factors(a, c, d, u, e, n, fine):
    """The arrays of `McpTable::load_raw` on the fine grid: a, c [k, γ] and b, b̃ [q, ν, γ]."""
    if fine != n:
        a, c, d = (interpolate(x, n, fine) for x in centre(a, c, d, n))
    rank = a.shape[2]
    b = np.einsum("qva,qga->qvg", e, d)
    return (np.einsum("ki,kig->kg", u, a), np.einsum("ki,kig->kg", u, c),
            b[:, :, :rank], b[:, :, rank:])


def hermitian_part(d, n):
    """B [q, γ, κα] with B̃(q) = conj(B(-q)), and how far the solved B̃ is from that.

    The tensor is Hermitian, so the exact minimum has the property.
    """
    rank = d.shape[1] // 2
    minus = kplus_index(n, -1)[:, 0].numpy()  # flat index of -q
    b, other = d[:, :rank], d[minus, rank:].conj()
    return (b + other) / 2, np.linalg.norm(b - other) / np.linalg.norm(b)


def contracted_error(factors, g, kp):
    """Relative Frobenius error over q ≠ 0 of the contracted vertex g [q, k, ν]."""
    a, c, b, bt = map(torch.from_numpy, factors)
    err = 0.0
    for q in range(1, len(g)):
        fitted = ((a[kp[q]].conj() * c) @ b[q].T + (c[kp[q]].conj() * a) @ bt[q].T)
        err += ((fitted - g[q]).abs() ** 2).sum().item()
    return (err / (g[1:].abs() ** 2).sum().item()) ** 0.5


# --- commands -------------------------------------------------------------------


def dumps(dataset, n):
    """The contracted vertex [q, k, ν], U [k, orbital] and E [q, ν, κα] on the n³ grid."""
    folder = Path(dataset) / "mcp-fits"
    size, g, u = load(folder / f"g-n{n}.bin", folder / f"evec-n{n}.bin")
    assert size == n
    return g, u, load_phonon(folder / f"phonon-n{n}.bin", n)


def check(dataset=None):
    """Loss and gradient against brute force, the interpolation, the contracted factors."""
    n, rank = 4, 2
    nk, kp = n**3, kplus_index(n)
    gen = torch.Generator().manual_seed(1)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.complex128, generator=gen)

    g, e, u = rand(nk, nk, NBND, NBND, NMODES), rand(nk, NMODES, NMODES), rand(nk, NBND)
    norm_q = (g.abs() ** 2).sum(dim=(1, 2, 3, 4))
    a, c = rand(nk, NBND, rank).requires_grad_(), rand(nk, NBND, rank).requires_grad_()

    def design(a, c):  # [q, (k, n, m), 2R]
        x = torch.cat([torch.einsum("qkng,kmg->qknmg", y[kp].conj(), z)
                       for y, z in [(a, c), (c, a)]], dim=4)
        return x.reshape(nk, -1, 2 * rank)

    x, flat = design(a, c), g.reshape(nk, -1, NMODES)
    d = torch.linalg.solve(x.mH @ x, x.mH @ flat)
    reference = ((x @ d - flat).abs() ** 2)[1:].sum() / norm_q[1:].sum()
    reference.backward()
    expected = a.grad.clone(), c.grad.clone()
    assert torch.allclose(loss_and_grad(a, c, g, kp, n, norm_q), reference.detach())
    assert torch.allclose(a.grad, expected[0], atol=1e-9)
    assert torch.allclose(c.grad, expected[1], atol=1e-9)

    a.grad = c.grad = None
    x = design(a, c)
    size = (x.abs() ** 2).sum(dim=1)  # [q, term]
    d = torch.linalg.solve(x.mH @ x + 0.1 * torch.diag_embed(size.to(x.dtype)), x.mH @ flat)
    d = d.detach()  # the derivative with respect to d vanishes
    reference = ((((x @ d - flat).abs() ** 2)[1:].sum()
                  + 0.1 * (size[:, :, None] * d.abs() ** 2)[1:].sum()) / norm_q[1:].sum())
    reference.backward()
    expected = a.grad.clone(), c.grad.clone()
    assert torch.allclose(loss_and_grad(a, c, g, kp, n, norm_q, 0.1), reference.detach())
    assert torch.allclose(a.grad, expected[0], atol=1e-9)
    assert torch.allclose(c.grad, expected[1], atol=1e-9)

    # A tensor of the model's form with factors of short range: fitted B exact on
    # the coarse grid, and all factors exact on a finer one, whatever their phase.
    r = np.array([[0, 0, 0], [1, 0, 0], [0, -1, 1]])
    series = {name: rand(3, *shape).numpy() for name, shape in
              [("a", (NBND, rank)), ("c", (NBND, rank)), ("d", (2 * rank, NMODES))]}
    series["a"][0] *= 20  # so that the largest coefficient sits at R = 0

    def on(name, size):
        return np.tensordot(np.exp(2j * np.pi * (grid_points(size) @ r.T) / size),
                            series[name], axes=(1, 0))

    def vertex(size):
        x = torch.cat([torch.einsum("qkng,kmg->qknmg", y[kplus_index(size)].conj(), z) for y, z in
                       [(torch.from_numpy(on("a", size)), torch.from_numpy(on("c", size))),
                        (torch.from_numpy(on("c", size)), torch.from_numpy(on("a", size)))]], dim=4)
        return torch.einsum("qknmg,qgv->qknmv", x, torch.from_numpy(on("d", size)))

    phase = np.exp(2j * np.pi * (grid_points(n) @ np.array([1, 2, 3])) / n)[:, None, None]
    a, c = on("a", n) * phase, on("c", n) * phase
    at, ct = torch.from_numpy(a), torch.from_numpy(c)
    d = solve(gram(at, ct, n), rhs(at, ct, vertex(n), kp)).numpy()
    for size in (n, 6):
        e, u = rand(size**3, NMODES, NMODES), rand(size**3, NBND)
        exact = contract(to_branches(vertex(size), e), u, kplus_index(size))
        error = contracted_error(contracted_factors(a, c, d, u.numpy(), e.numpy(), n, size),
                                 exact, kplus_index(size))
        assert error < 1e-6, (size, error)

    if dataset is not None:
        g, u, e = dumps(dataset, COARSE)
        mine = contract(to_branches(tensor_on_grid(dataset, COARSE), e), u, kplus_index(COARSE))
        error = ((mine - g)[1:].norm() / g[1:].norm()).item()
        print(f"contracted tensor against the dumped vertex on {COARSE}^3: {error:.1e}")
        assert error < 1e-6  # the dump comes from a table in single precision
    print("ok")


def main():
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "check":
        check(*args)
    elif mode == "fit":
        dataset, out, rank = args[0], args[1], int(args[2])
        seed, iters = int(os.environ.get("SEED", 0)), int(os.environ.get("ITERS", 400))
        penalty = float(os.environ.get("PENALTY", 0))
        n = COARSE
        _, u, e = dumps(dataset, n)
        cart = tensor_on_grid(dataset, n)
        g = to_branches(cart, e)
        share = rank * (2 * NBND + NMODES) * n**3 / g.numel()
        print(f"raw MCP, grid {n}, rank {rank}, seed {seed}, data fraction {share:.2%}, "
              f"penalty {penalty:g}", flush=True)
        a, c = fit(n, g, rank, seed, iters, os.environ.get("START"), penalty)
        kp, norm_q = kplus_index(n), (g.abs() ** 2).sum(dim=(1, 2, 3, 4))
        gm, r = gram(a, c, n), rhs(a, c, g, kp)
        full = penalised(gm, penalty)
        db = solve(full, r)
        error = relative_error(residual(gm, r, db, norm_q), norm_q)
        size = (gm.diagonal(dim1=1, dim2=2).real * (db.abs() ** 2).sum(2))[1:].sum(0)
        print(f"largest term over the vertex: {(size.max() / norm_q[1:].sum()).sqrt().item():.2f}")
        d = solve(full, rhs(a, c, cart, kp))
        np.savez(out, a=a.numpy(), c=c.numpy(), d=d.numpy())
        print(f"squared error {error:.4e} of the tensor (all orbitals) on the fit grid {n}")
    elif mode == "apply":
        saved, dataset, n = np.load(args[0]), args[1], int(args[2])
        g, u, e = dumps(dataset, n)
        factors = contracted_factors(saved["a"], saved["c"], saved["d"], u.numpy(), e.numpy(),
                                     COARSE, n)
        print(f"frobenius {contracted_error(factors, g, kplus_index(n)):.4e} "
              f"of the contracted vertex on grid {n}")
        if len(args) > 3:
            np.concatenate([x.ravel() for x in factors]).astype("<c16").tofile(args[3])
    elif mode == "export":
        # The file `RawMcp::load` (src/mcp.rs) reads.
        saved = np.load(args[0])
        a, c, d = centre(saved["a"], saved["c"], saved["d"], COARSE)
        b, deviation = hermitian_part(d, COARSE)
        print(f"B(q) and conj(B(-q)) of the fit differ by {deviation:.1e}")
        assert deviation < 1e-3, "the phonon factors are not Hermitian"
        r = fourier_series(a, COARSE)[0]
        with open(args[1], "wb") as out:
            out.write(b"RMCMCPR1")
            out.write(np.array([a.shape[2], len(r), NBND, NMODES], "<u8").tobytes())
            out.write(r.astype("<i8").tobytes())
            for x in (a, c, b.transpose(0, 2, 1)):  # [R, orbital or κα, γ]
                out.write(fourier_series(x, COARSE)[1].astype("<c16").tobytes())
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
