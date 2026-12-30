# Reproducing the LiF diagrammatic Monte Carlo results

Two source archives belong together: `ironmc.tar.gz` (Monte Carlo framework) and `ironmc-ab-initio.tar.gz` (LiF application with every calculation, its configuration and its small outputs). `MANIFEST.json` has the commits, `calculations.tsv` the code version compiled into the binary of every result file, `SHA256SUMS` the checksums.

## 1. Set up

Linux on x86-64. Tested with the Rust version named in `MANIFEST.json`; both archives contain a `Cargo.lock`. Python 3.12 or newer for the analysis. The command-line module `nu/ironmc` needs [Nushell](https://www.nushell.sh).

```sh
sha256sum --check SHA256SUMS
tar -xzf ironmc.tar.gz && tar -xzf ironmc-ab-initio.tar.gz   # must lie side by side
cd ironmc-ab-initio
cargo build --release --locked
```

Always build in release mode. The binary records the commits of the two archives.

## 2. Checks that need nothing else

```sh
cargo test --release --locked --lib
cargo test --release --locked --test datasets_lif      # skips the tensor if it is absent
python3 notebooks/bias.py calcs/systematics/compare-grid
```

The last command prints the ground-state energy of every compressed vertex against the uncompressed one from the stored results. Expected at n = 120, in meV: uncompressed -377.868 ± 0.065; `slice20` (slice-wise SVD, rank 20) -380.241 ± 0.060, difference -2.373 ± 0.088; `tucker-e75-p75` +3.120 ± 0.092. These are averages of stored numbers, so every digit must agree.

## 3. A calculation from the start

This needs the Wannier-space electron-phonon tensor `datasets/LiF/out/LiF.epmatwp` (687 MB, SHA-256 `11c87ba9a2bcd825bc48fa9fb70171e1adbc1ff80f7de22b940889e37f0ade8a`), which is not in the source archive.

Small check, about three minutes on 12 cores:

```nu
use nu/ironmc
ironmc tables build 8 --slices 20 --out datasets/LiF/table-n8-slice20-f32.rmcvtab
ironmc cpu run 8 --svd --lookup --table datasets/LiF/table-n8-slice20-f32.rmcvtab --config zenodo/small.yaml --out-dir runs/n8-slice20
```

Expected: `e0_thermo` -0.12322 ± 0.00018 eV. The uncompressed vertex gives -0.12300 ± 0.00001 eV on this grid (`calcs/systematics/compare-raw/n8-full*`). With the same seed, number of chains and code the trajectory is the same; otherwise the result must agree within three combined standard errors.

A stored calculation, about 40 minutes on 24 cores, expected -0.17584 ± 0.00003 eV:

```nu
ironmc tables build 12 --slices 20 --out datasets/LiF/table-n12-slice20-f32.rmcvtab
ironmc cpu run 12 --svd --lookup --table datasets/LiF/table-n12-slice20-f32.rmcvtab --config calcs/systematics/compare-slices/n12-slice20/config.yaml --out-dir runs/n12-slice20
```

Every directory below `calcs/` has the command in `calc.yaml` (`run`) and the configuration in `config.yaml`.

## 4. What is not included

- `datasets/LiF/out/LiF.epmatwp`: made with Quantum ESPRESSO and EPW from the inputs in `datasets/LiF/`. The inputs name the pseudopotential files; the files are not included.
- Vertex tables (`*.rmcvtab`, `*.rmcmcp`, up to 186 GB): built from the tensor with the commands in `calcs/tables/`.
- Tucker factors: `notebooks/tucker.py fit` makes them from the tensor. The runs `n20-tucker-x*` use factors computed by another code; these files are not included.
- MCP fits of the full tensor (`*.npz`, `*.rmcraw`): `ironmc fits raw-mcp` (needs PyTorch and numba). The minimisation starts from seeded random numbers, but parallel sums are not bitwise reproducible, so a repeated fit can end elsewhere.
- Per-batch data (`batches.h5`) and job logs.

## 5. Code versions

The calculations were made while the code was developed, so `calculations.tsv` lists several commits. `-dirty` marks files that were not committed when the binary was built. The archives hold one later version. It reads all inputs and result files, but a repeated run can differ in the last digits from one made with an older commit.
