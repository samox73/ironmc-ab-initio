"""Fit the SVD form and the Tucker form to the short-range vertex g_S(k,q,ν) of the CBM band.

The counterpart of `mcp_fit.py` for the two other representations: same target,
same loss, same lattice vectors, so that the three forms can be compared.

    svd     g(k,q,ν) = Σ_γ V_γ(q,ν) Σ_n conj(U_n(k+q)) W_γn(k)
    tucker  g(k,q,ν) = Σ_βan conj(U_n(k+q)) E_νa(q) v_β,atom(a)(q) X_βan(k)

U(k): CBM eigenvector, n: orbital, E_νa(q): phonon eigenvector with the
zero-point amplitude, a: atomic displacement. `svd` has one phonon table for
all orbital pairs, 10·R complex numbers per grid point. `tucker` is the
precontracted Tucker form with phonon rank r, 26·r numbers per grid point.

Electron factors: W_γn(k) = Σ_m U_m(k) Σ_R exp(2πi k·R) ω_γn(R,m), a short
Fourier series over the lattice vectors with |R|² <= SHELLS·a²/4, so the fit
can be put on any grid (X likewise). Phonon factors: the exact least-squares
solution at each q for given electron factors. Loss: Σ|g − g_S|² / Σ|g_S|² over
q ≠ 0, minimised over ω by L-BFGS.

Start: singular vectors of the vertex on the fit grid, projected on the Fourier
series. No random numbers.

    shared_fit.py fit   <svd|tucker> <g.bin> <evec.bin> <phonon.bin> <fit.npz> <rank>
    shared_fit.py apply <fit.npz> <g.bin> <evec.bin> <phonon.bin> [<fitted g.bin>]
    shared_fit.py export <fit.npz> <fit.rmcsfit>
    shared_fit.py check

The three inputs come from `GRID_N=<n> cargo run --release --example
mcp_accuracy -- dump <g.bin> <evec.bin> <phonon.bin>`. `apply` prints the
relative Frobenius error on the grid of the dump and writes the fitted vertex
in the format of `<g.bin>`, for `ironmc cpu run <n> --vertex <fitted g.bin>`.

`export` writes the parameters for the `mcp-table` subcommand of the Rust
binary, which builds the table on a production grid without a vertex dump.

`fit` keeps its state in `<fit.npz>.partial` and continues from it if it was killed.

Environment: SHELLS (default 24 = 249 lattice vectors), ITERS (default 300).
Same throwaway Python environment as `mcp_fit.py`.
MALLOC_MMAP_THRESHOLD_=4294967296 MALLOC_TRIM_THRESHOLD_=17179869184 in the
environment keeps the large work arrays allocated and halves the time of a fit.
"""

import os
import sys
import tempfile
import time

import numpy as np
import torch
from mcp_fit import NBND, NMODES, basis, kplus_index, load, relative_error, solve, support

CHUNK = 2**24  # elements of one [q chunk, k, columns] work array
ATOM = torch.arange(NMODES) // 3  # atom of a displacement
ON_ATOM = torch.nn.functional.one_hot(ATOM).to(torch.complex128)  # [a, atom]


def load_phonon(path, n):
    """E as [q, ν, a]."""
    return torch.from_numpy(np.fromfile(path, dtype=np.complex128).reshape(n**3, NMODES, NMODES))


def columns(form, rank):
    """Columns of the electron table: γ, or (β, a) with a fastest."""
    return rank if form == "svd" else rank * NMODES


def phonon_factors(form, y, g, e):
    """Exact solution at each q, as D[q, column, ν] with g ≈ y D. y: [q, k, column]."""
    yh = y.mH.resolve_conj().contiguous()
    gm, r = yh @ y, yh @ g
    if form == "svd":
        return solve(gm, r)
    nq, rank = len(y), y.shape[2] // NMODES
    metric = torch.einsum("qva,qvb->qab", e.conj(), e)
    gm = torch.einsum("qxayb,qab,ai,bj->qxiyj", gm.view(nq, rank, NMODES, rank, NMODES), metric,
                      ON_ATOM, ON_ATOM).reshape(nq, 2 * rank, 2 * rank)
    r = torch.einsum("qxav,qva,ai->qxi", r.view(nq, rank, NMODES, NMODES), e.conj(), ON_ATOM)
    v = solve(gm, r.reshape(nq, -1, 1)).view(nq, rank, 2)
    return torch.einsum("qxa,qva->qxav", v[:, :, ATOM], e).reshape(nq, -1, NMODES)


def sweep(form, w, g, u, e, kp, each):
    """Call each(q slice, fitted g [q, k, ν]) for all q; w is [k, column, n]."""
    nk = len(g)
    step = max(1, CHUNK // (nk * w.shape[1]))
    for lo in range(0, nk, step):
        qs = slice(lo, min(lo + step, nk))
        bra = u[kp[qs]].conj()  # [q, k, n]
        # contiguous: the matrix products below are up to 5 times slower without.
        y = torch.bmm(bra.transpose(0, 1), w.transpose(1, 2)).transpose(0, 1).contiguous()
        with torch.no_grad():
            d = phonon_factors(form, y, g[qs], e[qs])
        each(qs, y @ d)


def loss_and_grad(form, w, g, u, e, kp, norm_q):
    """Loss with the phonon factors projected out; its gradient goes to w.grad.

    The phonon factors are the minimiser, so their own variation does not
    contribute to the gradient (envelope theorem).
    """
    total, out = norm_q[1:].sum(), 0.0

    def each(qs, fitted):
        nonlocal out
        err = ((fitted - g[qs]).abs() ** 2).sum(dim=(1, 2)) / total
        part = err[1:].sum() if qs.start == 0 else err.sum()  # q = 0 is not in the loss
        if part.requires_grad:
            part.backward()
        out += part.item()

    sweep(form, w, g, u, e, kp, each)
    return out


def start(form, rank, g, u, e, kp):
    """Electron table [k, column, n] from singular vectors of the vertex, q ≠ 0."""
    nk = len(g)
    if form == "svd":  # matrix (k,n) × (q,ν) of U_n(k+q) g(k,q,ν)
        t = torch.einsum("qkn,qkv->knqv", u[kp[1:]], g[1:]).reshape(nk * NBND, -1)
        vectors = torch.linalg.eigh(t @ t.mH)[1].flip(1)[:, :rank]
        return vectors.view(nk, NBND, rank).transpose(1, 2)
    # matrix (k,a,n) × q of U_n(k+q) g(k,q,a), the vertex in the displacement basis
    cart = g[1:] @ torch.linalg.inv(e[1:].transpose(1, 2))
    t = torch.einsum("qkn,qka->kanq", u[kp[1:]], cart).reshape(-1, nk - 1)
    right = torch.linalg.eigh(t.mH @ t)[1].flip(1)[:, :rank]
    x = (t @ right).view(nk, NMODES, NBND, rank)
    return x.permute(0, 3, 1, 2).reshape(nk, rank * NMODES, NBND)


def fit(form, n, g, u, e, rank, vectors, iters, partial=None):
    """Coefficients ω; the state goes to the file `partial` and a killed fit continues from it."""
    kp, norm_q = kplus_index(n), (g.abs() ** 2).sum(dim=(1, 2))
    shape = (n**3, columns(form, rank), NBND)
    # Orthonormal basis of the Fourier series: a better conditioned search.
    ortho, tri = torch.linalg.qr(basis(n, u, vectors))
    if partial and os.path.exists(partial):
        print(f"continuing from {partial}", flush=True)
        theta = tri @ torch.from_numpy(np.load(partial))
    else:
        w = start(form, rank, g, u, e, kp)
        w = w / w.abs().pow(2).sum(dim=(0, 2), keepdim=True).sqrt()
        theta = ortho.mH @ w.reshape(n**3, -1)
    theta.requires_grad_()

    def coefficients():
        return torch.linalg.solve_triangular(tri, theta.detach(), upper=True)

    opt = torch.optim.LBFGS([theta], max_iter=iters, history_size=30,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-12,
                            tolerance_change=1e-14)
    calls, begin = 0, time.time()

    def closure():
        nonlocal calls
        table = (ortho @ theta.detach()).view(shape).requires_grad_()
        loss = loss_and_grad(form, table, g, u, e, kp, norm_q)
        theta.grad = ortho.mH @ table.grad.reshape(n**3, -1)
        if calls % 25 == 0:
            print(f"  evaluation {calls}: squared error {loss:.4e}, {time.time() - begin:.0f} s",
                  flush=True)
            if partial and calls:
                np.save(partial + ".tmp.npy", coefficients().numpy())
                os.replace(partial + ".tmp.npy", partial)
        calls += 1
        return torch.tensor(loss)

    opt.step(closure)
    return coefficients()


def apply(form, coef, vectors, n, g, u, e):
    """Fitted vertex [q, k, ν] on the grid of g and its relative Frobenius error."""
    kp, norm_q = kplus_index(n), (g.abs() ** 2).sum(dim=(1, 2))
    w = (basis(n, u, vectors) @ coef).view(n**3, -1, NBND)
    fitted, resid = torch.empty_like(g), torch.empty_like(norm_q)

    def each(qs, part):
        fitted[qs] = part
        resid[qs] = ((part - g[qs]).abs() ** 2).sum(dim=(1, 2))

    sweep(form, w, g, u, e, kp, each)
    return fitted, relative_error(resid, norm_q) ** 0.5


def check():
    """Both forms on 4³: solution and gradient by brute force, exact recovery."""
    n, rank = 4, 2
    nk, gen = n**3, torch.Generator().manual_seed(1)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.complex128, generator=gen)

    g, u, e = rand(nk, nk, NMODES), rand(nk, NBND), rand(nk, NMODES, NMODES)
    kp, vectors = kplus_index(n), support(2)
    norm_q = (g.abs() ** 2).sum(dim=(1, 2))
    for form in ("svd", "tucker"):
        cols = columns(form, rank)
        w = rand(nk, cols, NBND).requires_grad_()

        def brute(w):
            """Per q: least squares on the written-out design matrix [(k,ν), unknown]."""
            out = 0.0
            for q in range(1, nk):
                y = torch.einsum("kn,kcn->kc", u[kp[q]].conj(), w)
                if form == "svd":
                    x = torch.einsum("kc,vw->kvcw", y, torch.eye(NMODES, dtype=y.dtype))
                else:
                    x = torch.einsum("kxa,va,ai->kvxi", y.view(nk, rank, NMODES), e[q], ON_ATOM)
                x, b = x.reshape(nk * NMODES, -1), g[q].reshape(-1)
                out = out + (b - x @ torch.linalg.solve(x.mH @ x, x.mH @ b)).abs().pow(2).sum()
            return out / norm_q[1:].sum()

        expected = brute(w)
        expected.backward()
        expected_grad, w.grad = w.grad.clone(), None
        loss = loss_and_grad(form, w, g, u, e, kp, norm_q)
        assert abs(loss - expected.item()) < 1e-9, (form, loss, expected.item())
        assert torch.allclose(w.grad, expected_grad, atol=1e-9), form
        # A vertex that is exactly of the form is reproduced, and `fit` stays there.
        coef = rand(len(vectors) * NBND, cols * NBND)
        model, _ = apply(form, coef, vectors, n, g, u, e)
        assert apply(form, coef, vectors, n, model, u, e)[1] < 1e-6, form
        begin = apply(form, fit(form, n, model, u, e, rank, vectors, 1), vectors, n, model, u, e)[1]
        end = apply(form, fit(form, n, model, u, e, rank, vectors, 200), vectors, n, model, u, e)[1]
        assert end < 0.5 * begin or end < 1e-6, (form, begin, end)
        # A killed fit continues from its saved state, not from the start.
        with tempfile.TemporaryDirectory() as tmp:
            state = os.path.join(tmp, "fit.partial")
            for expected in (False, True):
                assert os.path.exists(state) == expected
                coef = fit(form, n, g, u, e, rank, vectors, 40 if not expected else 1, state)
                errors = [apply(form, x, vectors, n, g, u, e)[1]
                          for x in (coef, fit(form, n, g, u, e, rank, vectors, 1))]
            assert errors[0] < errors[1], (form, errors)
    print("ok")


def main():
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "check":
        check()
    elif mode == "fit":
        form, rank = args[0], int(args[5])
        assert form in ("svd", "tucker"), form
        n, g, u = load(args[1], args[2])
        e = load_phonon(args[3], n)
        vectors = support(int(os.environ.get("SHELLS", 24)))
        numbers = 10 * rank if form == "svd" else 26 * rank
        print(f"{form}, grid {n}, rank {rank}, {numbers} numbers per point, "
              f"{len(vectors)} lattice vectors", flush=True)
        partial = args[4] + ".partial"
        coef = fit(form, n, g, u, e, rank, vectors, int(os.environ.get("ITERS", 300)), partial)
        np.savez(args[4], form=form, coef=coef.numpy(), vectors=vectors)
        if os.path.exists(partial):
            os.remove(partial)
        error = apply(form, coef, vectors, n, g, u, e)[1]
        print(f"frobenius {error:.4e} on the fit grid {n}", flush=True)
    elif mode == "apply":
        saved = np.load(args[0])
        n, g, u = load(args[1], args[2])
        fitted, error = apply(str(saved["form"]), torch.from_numpy(saved["coef"]),
                              saved["vectors"], n, g, u, load_phonon(args[3], n))
        print(f"frobenius {error:.4e} on grid {n}")
        if len(args) > 4:
            fitted.transpose(0, 1).contiguous().numpy().tofile(args[4])
    elif mode == "export":
        # The file `SharedFit::load` (src/fitted.rs) reads: coef[(R, m), (column, n)].
        saved = np.load(args[0])
        form, coef, vectors = str(saved["form"]), saved["coef"], saved["vectors"]
        rank = coef.shape[1] // NBND // columns(form, 1)
        with open(args[1], "wb") as out:
            out.write(b"RMCSHRF1")
            out.write(np.array([form == "tucker", rank, len(vectors), NBND], "<u8").tobytes())
            out.write(vectors.astype("<i8").tobytes() + coef.astype("<c16").tobytes())
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
