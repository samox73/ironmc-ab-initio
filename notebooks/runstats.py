"""Statistics of one DiagMC run: summary, warmup, blocking, trimming.

The analysis behind notebooks/statistics.ipynb and `ironmc calc diagnostics`.
Methods and formulas are documented at the end of the notebook.

    uv run python notebooks/runstats.py runs/diagnostics/n20-tau240/results [--target 5e-5]

Inputs, all from one run's results/ directory: batches.h5 (one row per batch),
merged.json, and optionally diagnostics-rank*.h5 (per-chain log-binned trace
and blocking moments). Energies in eV; cycle = steps_per_cycle MC steps.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
from scipy.stats import chi2, t as student_t

N_MIN = 8  # blocking levels with fewer values than this in any chain are dropped
RHAT_THRESHOLD = 1.01
DRIFT_Z = 3.0  # |early - late| / error above which a drift is called significant
OBSERVABLES = {"e0": "e0_thermo", "sign": "sign", "order": "mean_order"}
TRACE_FIELDS = {"order": ("order", "count"), "sign": ("re_phase", "count"), "e0": ("a", "b")}


# ---------------------------------------------------------------- loading


def load_export(path):
    with h5py.File(path) as f:
        out = {key: f["labels"][key][:] for key in f["labels"]}
        out |= {key: f["batches"][key][:] for key in f["batches"]}
        out["config"] = json.loads(f.attrs["config"])
        out["first_fit_bin"] = int(f.attrs["first_fit_bin"])
    return out


def load_diagnostics(paths):
    # One dict per (rank, leg) file, sorted, each with `offset`: the number of
    # cycles its chains completed in earlier legs (leg-local cycle -> run cycle).
    legs = []
    for path in paths:
        with h5py.File(path) as f:
            leg = {key: f["blocking"][key][:] for key in f["blocking"]}
            leg |= {key: int(f.attrs[key]) for key in ("rank", "leg", "warmup_cycles", "steps_per_cycle")}
            # Blocking moments cover legs first..=leg (files without the attribute: their own leg).
            leg["blocking_first_leg"] = int(f.attrs.get("blocking_first_leg", leg["leg"]))
            leg |= {"chain": f["chain"][:], "cycles": f["cycles"][:]}
            leg |= {"trace": f["trace/sums"][:], "start": f["trace/start"][:]}
            leg["fields"] = [name.decode() for name in f["trace"].attrs["fields"]]
            leg["observables"] = [name.decode() for name in f["blocking"].attrs["observables"]]
        legs.append(leg)
    legs.sort(key=lambda leg: (leg["rank"], leg["leg"]))
    # A file whose accumulators were continued supersedes the files of the legs it covers:
    # walking back from a rank's last leg, keep a file and skip to the leg before its first.
    wanted = {}
    for leg in reversed(legs):
        leg["blocking_live"] = leg["leg"] <= wanted.get(leg["rank"], leg["leg"])
        if leg["blocking_live"]:
            wanted[leg["rank"]] = leg["blocking_first_leg"] - 1
    done = {}
    for leg in legs:
        leg["offset"] = np.array([done.get(chain, 0) for chain in leg["chain"]])
        for chain, cycles in zip(leg["chain"], leg["cycles"].sum(axis=1)):
            done[chain] = done.get(chain, 0) + int(cycles)
    return legs


def load(run):
    """Everything the analysis needs from one results/ directory."""
    run = Path(run)
    export = load_export(run / "batches.h5")
    ffb = export["first_fit_bin"]
    steps_per_cycle = max(export["config"]["steps_per_cycle"], 1)
    return SimpleNamespace(
        run=run,
        export=export,
        # Runs made before the diagnostics existed have none: the trace and
        # blocking parts are then skipped, the batch-based ones still run.
        legs=load_diagnostics(sorted(run.glob("diagnostics-rank*.h5"))),
        merged=json.loads((run / "merged.json").read_text()),
        steps_per_cycle=steps_per_cycle,
        warmup=-(-export["config"]["warmup_steps"] // steps_per_cycle),
        count=export["count"].astype(float),
        order=export["order_sum"],
        phase=export["phase_sum"][:, 0],
        a=export["eloc_hist"][:, ffb:, 0].sum(axis=1),
        b=export["hist"][:, ffb:, 0].sum(axis=1),
    )


# ---------------------------------------------------------------- batch estimators


def ratio_jackknife(a, b):
    # (ΣA/ΣB, delete-one jackknife error); non-finite replicates are dropped.
    with np.errstate(divide="ignore", invalid="ignore"):
        leave_one = (a.sum() - a) / (b.sum() - b)
    leave_one = leave_one[np.isfinite(leave_one)]
    m = len(leave_one)
    return a.sum() / b.sum(), np.sqrt((m - 1) / m * ((leave_one - leave_one.mean()) ** 2).sum())


def estimators(r, keep=None):
    # Replicate = one (chain, batch index), summed over legs as `merge` does: a
    # chain's batches in consecutive legs are correlated, not independent.
    keep = (r.count > 0) if keep is None else keep & (r.count > 0)
    key = r.export["chain"] * (r.export["batch"].max() + 1) + r.export["batch"]
    _, g = np.unique(key[keep], return_inverse=True)
    count, order, phase, a, b = (np.bincount(g, weights=x[keep]) for x in (r.count, r.order, r.phase, r.a, r.b))
    sem = lambda x: x.std(ddof=1) / np.sqrt(len(x))
    return {
        "e0": ratio_jackknife(a, b),
        "sign": (phase.sum() / count.sum(), sem(phase / count)),
        "order": (order.sum() / count.sum(), sem(order / count)),
    }


def chain_batches(r):
    # Non-empty batches ordered by (chain, leg, batch): row indices, each chain's
    # first position in them, and each chain's batch count. A leg fills only the
    # batches its cycles reach, so empty ones are skipped.
    rows = np.flatnonzero(r.count > 0)
    rows = rows[np.lexsort((r.export["batch"][rows], r.export["leg"][rows], r.export["chain"][rows]))]
    _, first, per_chain = np.unique(r.export["chain"][rows], return_index=True, return_counts=True)
    return rows, first, per_chain


def batch_position(r):
    # Index of each non-empty batch within its chain (-1 for empty ones), and
    # the number of non-empty batches of the batch's chain.
    rows, first, per_chain = chain_batches(r)
    position = np.full(len(r.count), -1)
    total = np.zeros(len(r.count), dtype=int)
    position[rows] = np.arange(len(rows)) - np.repeat(first, per_chain)
    total[rows] = np.repeat(per_chain, per_chain)
    return position, total, per_chain


def drift(r):
    """Late minus early half of every chain's measured batches: {name: (diff, error)}.

    Each chain's non-empty batches (ordered by leg, then batch) are split in two
    by position; the difference of the two ensemble means gets a delete-one-chain
    jackknife error, which needs only the independence of chains. Chains with a
    single batch (deadline-truncated CPU chains) are left out; `chains` in the
    result is the number used. None when fewer than two chains qualify.
    """
    position, total, _ = batch_position(r)
    late = position >= total // 2
    _, c = np.unique(r.export["chain"], return_inverse=True)
    used = np.bincount(c, weights=total >= 2) > 0
    if used.sum() < 2:
        return None
    halves = []
    for keep in ((position >= 0) & ~late, late):
        halves.append([np.bincount(c, weights=x * keep)[used] for x in (r.count, r.order, r.phase, r.a, r.b)])
    out = {"chains": int(used.sum())}
    for name, (num, den) in {"e0": (3, 4), "sign": (2, 0), "order": (1, 0)}.items():
        full = lambda h: h[num].sum() / h[den].sum()
        without = lambda h: (h[num].sum() - h[num]) / (h[den].sum() - h[den])  # one value per dropped chain
        leave_one = without(halves[1]) - without(halves[0])
        m = len(leave_one)
        out[name] = (full(halves[1]) - full(halves[0]), np.sqrt((m - 1) / m * ((leave_one - leave_one.mean()) ** 2).sum()))
    return out


# ---------------------------------------------------------------- trace and warmup


def trace_blocks(legs):
    # Pool (chain, block) cells on a run-global log grid. Returns per-group arrays.
    keys, sums, chain = [], [], []
    for leg in legs:
        if leg["trace"].shape[1] == 0:
            continue
        key = leg["offset"][:, None] + leg["start"][None, :].astype(np.int64)
        filled = leg["trace"][:, :, 0] > 0
        keys.append(key[filled])
        sums.append(leg["trace"][filled])
        chain.append(np.broadcast_to(leg["chain"][:, None], key.shape)[filled])
    keys, sums, chain = np.concatenate(keys), np.concatenate(sums), np.concatenate(chain)
    # Each leg restarts its log binning, so a later leg begins with many tiny
    # cells. Re-bin on a run-global log grid (8 per octave, by cell start) and
    # sum each chain's cells per bin.
    bins = np.floor(8 * np.log2(keys + 1.0)).astype(np.int64)
    pairs, cell = np.unique(np.stack([bins, chain.astype(np.int64)], axis=1), axis=0, return_inverse=True)
    cell = cell.ravel()
    sums = np.stack([np.bincount(cell, weights=sums[:, i]) for i in range(sums.shape[1])], axis=1)
    first = np.full(len(pairs), np.iinfo(np.int64).max)
    np.minimum.at(first, cell, keys)
    chain = pairs[:, 1]
    bins, group = np.unique(pairs[:, 0], return_inverse=True)
    start = np.full(len(bins), np.iinfo(np.int64).max)
    np.minimum.at(start, group, first)
    f = {name: i for i, name in enumerate(legs[0]["fields"])}
    chains = np.bincount(group).astype(float)
    total = np.stack([np.bincount(group, weights=sums[:, i]) for i in range(sums.shape[1])], axis=1)

    def scatter(values):  # mean over chains and its standard error, per group
        mean = np.bincount(group, weights=values) / chains
        var = np.bincount(group, weights=(values - mean[group]) ** 2) / np.maximum(chains - 1, 1)
        return mean, np.sqrt(var / chains)

    count = sums[:, f["count"]]
    with np.errstate(divide="ignore", invalid="ignore"):
        leave_one = (total[group, f["a"]] - sums[:, f["a"]]) / (total[group, f["b"]] - sums[:, f["b"]])
        e0 = total[:, f["a"]] / total[:, f["b"]]
    ok = np.isfinite(leave_one)
    m = np.bincount(group, weights=ok)
    lo_mean = np.bincount(group, weights=np.where(ok, leave_one, 0.0)) / np.maximum(m, 1)
    lo_sq = np.bincount(group, weights=np.where(ok, (leave_one - lo_mean[group]) ** 2, 0.0))
    e0_err = np.where(m > 1, np.sqrt((m - 1) / np.maximum(m, 1) * lo_sq), np.nan)
    return {
        "start": start,
        "cells": (group, sums, chain, f),
        "mid": start + 0.5 * total[:, f["count"]] / chains,
        "weight": total[:, f["count"]],
        "chains": chains,
        "order": scatter(sums[:, f["order"]] / count),
        "sign": scatter(sums[:, f["re_phase"]] / count),
        "e0": (e0, e0_err),
    }


def warmup_test(blocks, num, den):
    # z_t per trace block before the reference region, and that region's first cycle.
    group, sums, chain, f = blocks["cells"]
    start, weight = blocks["start"], blocks["weight"]
    reference_from = start[np.searchsorted(np.cumsum(weight), 0.5 * weight.sum())]
    _, c = np.unique(chain, return_inverse=True)
    in_ref = start[group] >= reference_from
    with np.errstate(divide="ignore", invalid="ignore"):
        ref = (np.bincount(c, weights=sums[:, f[num]] * in_ref) / np.bincount(c, weights=sums[:, f[den]] * in_ref))[c]
    use = np.isfinite(ref) & ~in_ref
    g, d = group[use], sums[use, f[num]] - ref[use] * sums[use, f[den]]
    size = len(start)
    chains = np.bincount(g, minlength=size).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = d / (np.bincount(g, weights=sums[use, f[den]], minlength=size) / chains)[g]
        mean = np.bincount(g, weights=d, minlength=size) / chains
        var = np.bincount(g, weights=(d - mean[g]) ** 2, minlength=size) / (chains - 1)
        z = mean / np.sqrt(var / chains)
    tested = (chains >= 4) & np.isfinite(z)
    critical = np.full(size, np.inf)
    critical[tested] = student_t.isf(0.005 / tested.sum(), chains[tested] - 1)
    return z, tested, critical, reference_from


def warmup_verdicts(r, blocks=None):
    """{name: dict(z, tested, critical, reference_from, flagged, needed)}; `needed` is
    the end cycle of the last flagged block (None when no block is flagged)."""
    blocks = blocks or trace_blocks(r.legs)
    ends = np.append(blocks["start"][1:], blocks["start"][-1])
    out = {}
    for name, (num, den) in TRACE_FIELDS.items():
        z, tested, critical, reference_from = warmup_test(blocks, num, den)
        flagged = tested & (np.abs(z) > critical)
        needed = int(ends[np.flatnonzero(flagged)[-1]]) if flagged.any() else None
        out[name] = dict(z=z, tested=tested, critical=critical, reference_from=int(reference_from), flagged=flagged, needed=needed)
    return out


# ---------------------------------------------------------------- blocking


def chain_levels(legs):
    # Stack per-leg blocking moments to (legs, chains, levels, ...) arrays, zero-padded.
    chains = np.unique(np.concatenate([leg["chain"] for leg in legs]))
    n_legs = max(leg["leg"] for leg in legs) + 1
    levels = max(leg["n"].shape[1] for leg in legs)
    shape, d = (n_legs, len(chains), levels), legs[0]["sum"].shape[-1]
    out = {"n": np.zeros(shape)}
    out |= {key: np.zeros(shape + (d,)) for key in ("sum", "first", "last")}
    out |= {key: np.zeros(shape + (d, d)) for key in ("outer", "lag")}
    for leg in legs:
        if not leg["blocking_live"]:
            continue
        rows, k = np.searchsorted(chains, leg["chain"]), leg["n"].shape[1]
        for key, target in out.items():
            target[leg["leg"], rows, :k] = leg[key]
    return out


def blocking(moments, w):
    # Per-chain and pooled blocking curves of z = w·x. Returns a dict of (levels,) arrays.
    n_leg = moments["n"]                                # (legs, chains, levels)
    n = n_leg.sum(axis=0)                               # (chains, levels)
    usable = (n >= N_MIN).all(axis=0)
    levels = int(np.argmin(usable)) if not usable.all() else usable.size
    n_leg, n = n_leg[:, :, :levels], n[:, :levels]
    project = lambda key: moments[key][:, :, :levels] @ w
    s, first, last = project("sum"), project("first"), project("last")
    q = np.einsum("lckij,i,j->lck", moments["outer"][:, :, :levels], w, w)
    lag = np.einsum("lckij,i,j->lck", moments["lag"][:, :, :levels], w, w)
    mean = s.sum(axis=0) / n
    var = q.sum(axis=0) / n - mean**2
    pairs = np.where(n_leg > 0, n_leg - 1, 0)
    gamma = (lag - mean * (s - last) - mean * (s - first) + pairs * mean**2).sum(axis=0) / n
    share = n[:, 0] / n[:, 0].sum()                     # N_c / N
    pooled = lambda eps2: np.sqrt((share[:, None] ** 2 * eps2).sum(axis=0))
    m = np.cumsum((n * (gamma / var) ** 2).sum(axis=0)[::-1])[::-1]
    dof = len(share) * (levels - np.arange(levels))
    passed = m < chi2.ppf(0.99, dof)
    return {
        "eps": pooled(var / (n - 1)),
        "eps_jonsson": pooled(var / n),
        "plateau": int(np.argmax(passed)) if passed.any() else None,
        "n_min": n.min(axis=0),
    }


def blocking_results(r):
    """Blocking curves per observable, plus for the Jonsson level (when one exists):
    `error` (of the diagnostics chains), `tau_int` in cycles, and `ensemble_error`,
    the error scaled to all chains of the run (comparable with the jackknife)."""
    moments = chain_levels(r.legs)
    total = moments["sum"][:, :, 0].sum(axis=(0, 1))        # level 0: Σ (n, Re φ, A, B)
    cycles = moments["n"][:, :, 0].sum()
    e0_hat, b_bar = total[2] / total[3], total[3] / cycles
    projections = {
        "e0": np.array([0.0, 0.0, 1.0, -e0_hat]) / b_bar,
        "sign": np.array([0.0, 1.0, 0.0, 0.0]),
        "order": np.array([1.0, 0.0, 0.0, 0.0]),
    }
    # Diagnostics may cover a subset of chains (GPU runs): scale to the whole run.
    scale = np.sqrt(cycles * r.steps_per_cycle / r.merged["steps_done"])
    results = {}
    for name, w in projections.items():
        w = np.pad(w, (0, len(total) - 4))                  # sub-counts, if recorded
        result = results[name] = blocking(moments, w)
        j = result["plateau"]
        if j is not None:
            result["error"] = result["eps_jonsson"][j]
            result["tau_int"] = result["error"] ** 2 / (2 * result["eps"][0] ** 2)
            result["ensemble_error"] = result["error"] * scale
    return results


# ---------------------------------------------------------------- sub-counts


def subcounts(r, last=5):
    """Which arcs carry the order's slow mode. Per group of arcs and block length B = 2^k
    (the `last` longest usable levels): g = B·Var(block mean)/Var(one cycle), which
    flattens at 2 τ_int once blocks are longer than the group's slowest mode, and the
    group's share of the order's block variance, Cov(n_group, n)/Var(n) at that B.
    A group whose g and share keep growing while the others are flat is the slow mode."""
    names = r.legs[0]["observables"]
    if len(names) == 4:
        print("no sub-counts in this run's diagnostics")
        return
    m = chain_levels(r.legs)
    n = m["n"].sum(axis=0)                                  # (chains, levels)
    usable = (n >= N_MIN).all(axis=0)
    levels = int(np.argmin(usable)) if not usable.all() else usable.size
    n = n[:, :levels, None]
    mean = m["sum"].sum(axis=0)[:, :levels] / n             # per chain
    cov = m["outer"].sum(axis=0)[:, :levels] / n[..., None] - mean[..., :, None] * mean[..., None, :]
    cov = cov.mean(axis=0)                                  # (levels, d, d), chains pooled
    # Groups: the recorded components plus the duration classes they imply.
    groups = {name: np.eye(len(names))[i] for i, name in enumerate(names) if i == 0 or i >= 4}
    e = lambda name: np.eye(len(names))[names.index(name)]
    groups["n_short"] = e("order") - e("n_gt_tau16")
    groups["n_medium"] = e("n_gt_tau16") - e("n_gt_tau4")
    ks = range(max(levels - last, 0), levels)
    head = "".join(f"{f'2^{k}':>10s}" for k in ks)
    width = len(head)
    print(f"{'':31s}{'g = B·Var_B/Var_1, block length B':<{width}s}   share of the order's block variance")
    print(f"{'':12s}{'mean':>8s} {'sd':>7s}   {head}   {head} {'slow part':>10s}")
    # B·Cov still gained over the last doubling of B: modes faster than the blocks have saturated
    # and drop out, so this is the covariance of the slow part alone.
    slow = 2.0 ** (levels - 1) * cov[-1] - 2.0 ** (levels - 2) * cov[-2]
    order = groups["order"]
    for name, w in groups.items():
        var = np.einsum("kij,i,j->k", cov, w, w)
        share = np.einsum("kij,i,j->k", cov, w, order) / np.einsum("kij,i,j->k", cov, order, order)
        g = "".join(f"{2.0**k * var[k] / var[0]:10.0f}" if var[0] > 0 else f"{'-':>10s}" for k in ks)
        sh = "".join(f"{share[k]:10.3f}" for k in ks)
        print(f"{name:12s}{mean.mean(axis=0)[0] @ w:8.2f} {np.sqrt(var[0]):7.2f}   {g}   {sh} {(w @ slow @ order) / (order @ slow @ order):10.3f}")
    print("short: duration < τ/16, medium: τ/16 … τ/4, n_gt_tau4: longer; n_mid: arcs covering τ/2; n_nu<i>: phonon branch i.")
    print("Shares of short + medium + n_gt_tau4 sum to 1, and so do the branches'. slow part: share of the growth of")
    print("B·Var_B(order) over the last doubling of B, i.e. of the modes slower than the blocks.")


# ---------------------------------------------------------------- R-hat


def rhat(r):
    """Rank-normalized split-R-hat per observable, or None when no draws exist.

    Draws are per-chain batch means: the exported batches if every chain has at
    least 8, otherwise the 8 sub-blocks of the last complete trace octave in the
    measured range of the last leg of the last rank.
    """
    import arviz as az  # slow import, and only this function needs it

    rows, first, per_chain = chain_batches(r)
    source = "exported batches"
    if per_chain.min() >= 8:
        draws = per_chain.min()
        index = np.stack([rows[f + n - draws : f + n] for f, n in zip(first, per_chain)])
        with np.errstate(divide="ignore", invalid="ignore"):
            x = {"e0": (r.a / r.b)[index], "sign": (r.phase / r.count)[index], "order": (r.order / r.count)[index]}
    elif r.legs:
        leg = [leg for leg in r.legs if leg["rank"] == r.legs[-1]["rank"]][-1]
        source = "trace sub-blocks (one rank)"
        f = {name: i for i, name in enumerate(leg["fields"])}
        width = np.diff(leg["start"].astype(np.int64))
        x = None
        for octave in range(len(width) // 8 - 1, 2, -1):
            cells = slice(8 * octave, 8 * octave + 8)
            sums = leg["trace"][:, cells]
            complete = (sums[:, :, f["count"]] == width[cells]).all()
            if complete and (leg["offset"] + leg["start"][8 * octave] >= r.warmup).all():
                x = {name: sums[:, :, f[num]] / sums[:, :, f[den]] for name, (num, den) in TRACE_FIELDS.items()}
                break
        if x is None:
            return None
    else:
        return None
    chains, draws = x["order"].shape
    out = {"source": source, "shape": (chains, draws), "null_scatter": np.sqrt(2 / (2 * chains - 1)) / draws}
    out["values"] = {name: float(az.rhat(v, method="rank")) for name, v in x.items() if np.isfinite(v).all()}
    return out


# ---------------------------------------------------------------- summary


def summary(r, target=None):
    """One screen: estimates with chain-level errors, and whether the run needs more.

    `target` is the wanted E0 error in eV (optional).
    """
    est = estimators(r)
    chains = len(np.unique(r.export["chain"]))
    measured = r.count.sum() / chains
    print(f"{r.run}")
    print(f"{chains} chains, warmup {r.warmup} cycles, measured {measured:.0f} cycles per chain, "
          f"{int(r.export['leg'].max()) + 1} legs, {len({c for leg in r.legs for c in leg['chain']})} chains with diagnostics")
    stale = False
    for name, key in OBSERVABLES.items():
        ref = r.merged[key]
        assert abs(est[name][0] - ref["mean"]) <= 1e-12 * max(1.0, abs(ref["mean"])), f"{name}: batches.h5 and merged.json disagree"
        stale |= abs(est[name][1] - ref["stderr"]) > 1e-9 * abs(ref["stderr"])
    if stale:
        print("note: merged.json has other error bars than the per-chain leg grouping gives (written before it): re-run merge")

    d = drift(r)
    block = blocking_results(r) if r.legs else {}
    warm = warmup_verdicts(r) if r.legs else {}
    print()
    print(f"{'':6s}{'estimate':>16s} {'± error':>10s}   {'late − early':>13s} {'z':>6s}   {'blocking/jk':>11s} {'τ_int':>8s}   {'stationary from':>15s}")
    for name in OBSERVABLES:
        mean, err = est[name]
        row = f"{name:6s}{mean:+16.9f} {err:10.2e}   "
        row += f"{d[name][0]:+13.2e} {d[name][0] / d[name][1]:+6.1f}   " if d else f"{'—':>13s} {'—':>6s}   "
        b = block.get(name, {})
        row += f"{b['ensemble_error'] / err:11.2f} {b['tau_int']:8.0f}   " if "error" in b else f"{'no plateau' if block else '—':>11s} {'—':>8s}   "
        w = warm.get(name)
        row += f"{'—':>15s}" if w is None else f"{'cycle 0' if w['needed'] is None else f'cycle {w['needed']}':>15s}"
        print(row)
    print()
    print("error: jackknife over chains (legs summed). late − early: second minus first half of each chain's measured batches,")
    print(f"z = difference / its chain-level error. blocking/jk ≈ 1: plateau reached, τ_int (cycles) valid; < 1: blocks too short,")
    print(f"τ_int is a lower bound. stationary from: paired warmup test (configured warmup: cycle {r.warmup}).")
    print()

    # The verdict is about E0; sign and order are context.
    mean, err = est["e0"]
    if d is None:
        print("E0 drift: not testable (one measured batch per chain; needs a second leg or n_batches ≥ 2)")
    else:
        z = d["e0"][0] / d["e0"][1]
        subset = f" ({d['chains']} of {chains} chains have two measured batches)" if d["chains"] < chains else ""
        if abs(z) > DRIFT_Z:
            print(f"E0 drift: SIGNIFICANT ({z:+.1f} σ){subset}. More cycles do not fix this: the early part biases the mean — lengthen the warmup.")
        else:
            print(f"E0 drift: not significant ({z:+.1f} σ, resolution ± {d['e0'][1]:.1e} eV){subset}")
    if target is not None:
        if err <= target:
            print(f"E0 error: {err:.2e} ≤ target {target:.2e} eV — enough cycles")
        else:
            print(f"E0 error: {err:.2e} > target {target:.2e} eV — needs ≈ {(err / target) ** 2:.1f} × the measured cycles")
    b = block.get("e0", {})
    if block and "error" not in b:
        print("E0 blocking: no plateau — τ_int unknown; the error bar above does not depend on it")
    # The jackknife error is itself uncertain by 1/sqrt(2(C-1)); allow two of those.
    elif "error" in b and b["ensemble_error"] / err < 1 - 2 * max(0.05, 1 / np.sqrt(2 * (chains - 1))):
        print(f"E0 blocking: not on the plateau yet (ratio {b['ensemble_error'] / err:.2f}) — the error bar above stands; longer legs are needed only to measure τ_int")


# ---------------------------------------------------------------- plots


def plot_trace(r):
    """Ensemble mean per trace block over the whole run (warmup included)."""
    import matplotlib.pyplot as plt

    blocks = trace_blocks(r.legs)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
    labels = {"order": r"$\langle n\rangle$", "sign": r"$\langle\mathrm{Re}\,\varphi\rangle$", "e0": r"$E_0$ (eV)"}
    for ax, (name, label) in zip(axes, labels.items()):
        mean, err = blocks[name]
        ax.errorbar(blocks["mid"], mean, err, fmt=".", ms=3, lw=0.8)
        ax.axvline(r.warmup, color="k", ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_title(label)
        ax.set_xlabel("cycle (dashed: end of warmup)")
    # E0 of the earliest blocks is dominated by the initial state: zoom on the measured range.
    measured = blocks["start"] >= r.warmup
    if measured.any():
        e0, e0_err = blocks["e0"]
        centre = r.merged["e0_thermo"]["mean"]
        spread = np.nanpercentile(np.abs(e0[measured] - centre) + np.nan_to_num(e0_err[measured]), 90)
        axes[2].set_ylim(centre - 1.5 * spread, centre + 1.5 * spread)
        axes[2].axhline(centre, color="C1", lw=0.8)
    fig.tight_layout()


def plot_warmup(r):
    """z_t of the paired warmup test per trace block, with its critical value."""
    import matplotlib.pyplot as plt

    blocks = trace_blocks(r.legs)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
    for ax, (name, v) in zip(axes, warmup_verdicts(r, blocks).items()):
        tested, critical = v["tested"], v["critical"]
        ax.plot(blocks["mid"][tested], v["z"][tested], ".", ms=3)
        ax.plot(blocks["mid"][tested], critical[tested], "k:", lw=0.8)
        ax.plot(blocks["mid"][tested], -critical[tested], "k:", lw=0.8)
        ax.axvline(r.warmup, color="k", ls="--", lw=0.8)
        ax.set_ylim(-3 * critical[tested].min(), 3 * critical[tested].min())
        ax.set_xscale("log")
        ax.set_title(f"$z_t$ ({name}): {v['flagged'].sum()} of {tested.sum()} blocks flagged")
        ax.set_xlabel("cycle (dashed: end of warmup, dotted: critical value)")
    fig.tight_layout()


def plot_blocking(r):
    """ε_k against blocking level; orange: Jonsson's level; dashed: chain jackknife."""
    import matplotlib.pyplot as plt

    results, est = blocking_results(r), estimators(r)
    # The jackknife error of all chains, scaled to the diagnostics chains.
    cycles = chain_levels(r.legs)["n"][:, :, 0].sum()
    scale = np.sqrt(r.merged["steps_done"] / (cycles * r.steps_per_cycle))
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
    for ax, (name, result) in zip(axes, results.items()):
        ax.plot(result["eps"], "o-", ms=3)
        ax.axhline(est[name][1] * scale, color="k", ls="--", lw=0.8)
        if result["plateau"] is not None:
            ax.axvline(result["plateau"], color="C1", lw=0.8)
        ax.set_title(name)
        ax.set_xlabel("blocking level $k$ (block = $2^k$ cycles)")
        ax.set_ylabel(r"$\varepsilon_k$")
    fig.tight_layout()


def plot_trimming(r):
    """Estimates after dropping the first t non-empty batches of every chain."""
    import matplotlib.pyplot as plt

    position, _, per_chain = batch_position(r)
    trims = np.arange(0, max(per_chain.min() - 1, 1))
    curves = {name: np.array([estimators(r, position >= t)[name] for t in trims]) for name in OBSERVABLES}
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
    for ax, (name, curve) in zip(axes, curves.items()):
        ax.errorbar(trims, curve[:, 0], curve[:, 1], fmt="o-", ms=3, lw=0.8)
        ax.set_title(name)
        ax.set_xlabel("batches dropped per chain")
    fig.tight_layout()


if __name__ == "__main__":
    args = sys.argv[1:]
    target = float(args.pop(args.index("--target") + 1)) if "--target" in args else None
    args = [a for a in args if a != "--target"]
    if len(args) != 1:
        sys.exit("usage: runstats.py <run results dir> [--target <E0 error in eV>]")
    summary(load(args[0]), target)
