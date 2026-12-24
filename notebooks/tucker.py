"""Tucker decomposition of the e-ph Wannier tensor with raw NumPy.

    g(R_e, R_p, a, n, m) ≈ Σ_αβ core(α, β, a, n, m) A(R_e, α) B(R_p, β)

R_e, R_p: electron and phonon lattice vectors, a: atomic displacement, n, m:
final and initial orbital. Only the two lattice-vector axes are compressed,
with ranks r_e and r_p; the other three hardly compress. The tensor is taken
as stored: Rydberg, no Wigner-Seitz degeneracies, no weights.

Algorithm: HOOI (alternating update of A and B, each the leading eigenvectors
of a Gram matrix), started from the truncated HOSVD, until the squared
relative error changes by less than 1e-10. No randomness, but the result is not
always unique: crystal symmetry makes singular values equal in groups, and a
rank that cuts through a group has to pick some of the equal directions. HOOI
then has several stationary points (seen at r = 10: 0.19180 to 0.19197). `fit`
warns about such ranks, `spectrum` lists the ones that end between groups.

    tucker.py fit     <dataset> <out.npz> <r_e> <r_p>
    tucker.py check   <in.npz> <dataset>
    tucker.py rebuild <in.npz> <dataset> <new dataset>
    tucker.py export  <in.npz> <out.rmctuck>
    tucker.py spectrum <dataset> [<out.npz>]
    tucker.py selftest

<dataset> is a directory like datasets/LiF: epwdata.fmt, crystal.fmt,
wigner.fmt and the tensor as out/LiF.epmatwp. `check` recomputes the error from
the rebuilt tensor and compares it with the stored one. `rebuild` writes the
approximation as a dense tensor into a new dataset directory, with links to the
.fmt files, so that `ironmc tables build <n> --dataset <new dataset>` makes a
vertex table of it. `export` writes the factors for the Tucker kernels of the
engine (`ironmc cpu run <n> --tucker <out.rmctuck>`, src/factors.rs).

File format (.npz): `core` (r_e, r_p, r_a, r_n, r_m), `factor_0` … `factor_4`
(axis length, rank; the identity for an axis that is not compressed), `ranks`,
`rel_error_sq` = ‖ĝ − g‖² / ‖g‖². The tensor is the core times all five
factors, without complex conjugation (TensorLy's `tucker_to_tensor`).
"""

import os
import sys
from pathlib import Path

import numpy as np

TOL, MAX_SWEEPS = 1e-10, 100
GAP = 1e-2  # neighbouring squared singular values closer than this (relative) are one group
FMT = ("epwdata.fmt", "crystal.fmt", "wigner.fmt")
TENSOR = Path("out/LiF.epmatwp")


def read_tensor(dataset):
    """g[R_e, R_p, a, n, m]. The file is Fortran (n, m, R_e, a, R_p), n fastest."""
    with open(Path(dataset) / "epwdata.fmt") as f:
        tokens = []
        while len(tokens) < 6:
            tokens += f.readline().split()
    nbnd, nrr_k, nmodes, _nrr_q, nrr_g = map(int, tokens[1:6])
    g = np.fromfile(Path(dataset) / TENSOR, dtype="<c16")
    return g.reshape(nrr_g, nmodes, nrr_k, nbnd, nbnd).transpose(2, 0, 1, 4, 3)


def write_tensor(path, g):
    g.transpose(1, 2, 0, 4, 3).astype("<c16").tofile(path)


def leading(x, r):
    """The r leading left singular vectors of x (rows: the axis to compress)."""
    x = x.reshape(len(x), -1)
    return np.linalg.eigh(x @ x.conj().T)[1][:, ::-1][:, :r]


def spectrum(g, axis):
    """Squared singular values of one axis over ‖g‖², largest first."""
    x = np.moveaxis(g, axis, 0).reshape(g.shape[axis], -1)
    w = np.linalg.eigvalsh(x @ x.conj().T)[::-1]
    return w.clip(0) / w.sum()


def splits_group(w, r):
    # Values at the noise level (beyond the numerical rank) do not count.
    return r < len(w) and w[r - 1] > 1e-14 and w[r - 1] - w[r] < GAP * w[r - 1]


def project(factor, g, axis):
    """factor† applied to one axis of g; the axis keeps its place."""
    return np.moveaxis(np.tensordot(factor.conj().T, g, (1, axis)), 0, axis)


def hooi(g, r_e, r_p):
    norm2 = np.linalg.norm(g) ** 2
    a, b = leading(g, r_e), leading(np.moveaxis(g, 1, 0), r_p)
    errors = []
    while True:
        # A and B have orthonormal columns, so ‖ĝ − g‖² = ‖g‖² − ‖core‖².
        half = project(a, g, 0)
        core = project(b, half, 1)
        errors.append(1 - np.linalg.norm(core) ** 2 / norm2)
        if len(errors) > 1 and errors[-2] - errors[-1] < TOL:
            return core, a, b, errors
        if len(errors) > MAX_SWEEPS:
            raise RuntimeError(f"HOOI not converged after {MAX_SWEEPS} sweeps: {errors[-3:]}")
        b = leading(np.moveaxis(half, 1, 0), r_p)
        a = leading(project(b, g, 1), r_e)


def rebuild(z):
    g = z["core"]
    for axis in range(5):
        g = np.moveaxis(np.tensordot(z[f"factor_{axis}"], g, (1, axis)), 0, axis)
    return g


def rel_error_sq(approx, g):
    return np.linalg.norm(approx - g) ** 2 / np.linalg.norm(g) ** 2


def selftest():
    rng = np.random.default_rng(0)
    c = lambda *s: rng.normal(size=s) + 1j * rng.normal(size=s)
    # A tensor of exact ranks (3, 4) plus noise.
    exact = np.einsum("xy...,ex,py->ep...", c(3, 4, 6, 2, 2), c(9, 3), c(11, 4))
    g = exact + 0.05 * c(*exact.shape)
    for r_e, r_p in [(3, 4), (2, 3), (9, 11)]:
        core, a, b, errors = hooi(g, r_e, r_p)
        z = {"core": core, "factor_0": a, "factor_1": b}
        z |= {f"factor_{i}": np.eye(n) for i, n in [(2, 6), (3, 2), (4, 2)]}
        assert abs(rel_error_sq(rebuild(z), g) - errors[-1]) < 1e-12
        # Between the larger tail and the sum of both tails.
        tails = [
            (np.linalg.svd(np.moveaxis(g, ax, 0).reshape(n, -1))[1][r:] ** 2).sum()
            / np.linalg.norm(g) ** 2
            for ax, n, r in [(0, 9, r_e), (1, 11, r_p)]
        ]
        assert max(tails) - 1e-12 <= errors[-1] <= sum(tails) + 1e-12
    assert np.allclose(core.shape[:2], (9, 11)) and abs(errors[-1]) < 1e-12
    w = np.array([0.5, 0.25, 0.2499, 0.0001])
    assert [splits_group(w, r) for r in (1, 2, 3, 4)] == [False, True, False, False]
    print("selftest passed")


def main(args):
    match args:
        case ["selftest"]:
            selftest()
        case ["fit", dataset, out, r_e, r_p]:
            g = read_tensor(dataset)
            r_e, r_p = int(r_e), int(r_p)
            if not (0 < r_e <= g.shape[0] and 0 < r_p <= g.shape[1]):
                raise SystemExit(f"ranks must be in 1..{g.shape[0]} and 1..{g.shape[1]}")
            for axis, r, name in [(0, r_e, "r_e"), (1, r_p, "r_p")]:
                if splits_group(spectrum(g, axis), r):
                    print(f"warning: {name} = {r} cuts through a group of equal singular values")
            core, a, b, errors = hooi(g, r_e, r_p)
            np.savez(
                out, core=core, factor_0=a, factor_1=b,
                factor_2=np.eye(6, dtype=complex), factor_3=np.eye(4, dtype=complex),
                factor_4=np.eye(4, dtype=complex),
                ranks=np.array(core.shape), rel_error_sq=errors[-1],
            )
            numbers = core.size + a.size + b.size
            print(f"r_e {r_e} r_p {r_p}: squared relative error {errors[0]:.6e} (HOSVD) -> "
                  f"{errors[-1]:.6e} after {len(errors) - 1} sweeps, {numbers} numbers stored")
        case ["spectrum", dataset, *out]:
            g = read_tensor(dataset)
            w_e, w_p = spectrum(g, 0), spectrum(g, 1)
            for name, w in [("R_e", w_e), ("R_p", w_p)]:
                print(f"{name}: numerical rank {(w > 1e-14).sum()}; rank between groups: tail")
                clean = [r for r in range(1, 256) if not splits_group(w, r)]
                print("  " + ", ".join(f"{r}: {w[r:].sum():.4f}" for r in clean))
            if out:
                np.savez(out[0], w_e=w_e, w_p=w_p)
        case ["check", path, dataset]:
            z = np.load(path)
            stored, found = float(z["rel_error_sq"]), rel_error_sq(rebuild(z), read_tensor(dataset))
            print(f"ranks {z['ranks'].tolist()}: squared relative error stored {stored:.8e}, "
                  f"recomputed {found:.8e}")
            if abs(stored - found) > 1e-8:
                raise SystemExit("the stored error does not match the factors: "
                                 "check axis order and complex conjugation")
        case ["rebuild", path, dataset, new]:
            new, dataset = Path(new).resolve(), Path(dataset).resolve()
            if new == dataset:
                raise SystemExit("the new dataset must be another directory")
            (new / "out").mkdir(parents=True, exist_ok=True)
            for name in FMT:
                (new / name).unlink(missing_ok=True)
                (new / name).symlink_to(os.path.relpath(dataset / name, new))
            write_tensor(new / TENSOR, rebuild(np.load(path)))
            print(f"wrote {new / TENSOR}")
        case ["export", path, out]:
            z = np.load(path)
            core = z["core"]  # the factors of the axes that are not compressed go into the core
            for axis in (2, 3, 4):
                core = np.moveaxis(np.tensordot(z[f"factor_{axis}"], core, (1, axis)), 0, axis)
            a, b = z["factor_0"], z["factor_1"]
            (nrr_k, r_e), (nrr_g, r_p) = a.shape, b.shape
            with open(out, "wb") as f:
                f.write(b"RMCTUCK1")
                f.write(np.array([nrr_k, nrr_g, r_e, r_p, core.shape[2], core.shape[3]], "<u8").tobytes())
                for x in (a, b, core):
                    f.write(np.ascontiguousarray(x, "<c16").tobytes())
            print(f"wrote {out}")
        case _:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
