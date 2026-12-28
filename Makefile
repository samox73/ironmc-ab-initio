# ironmc-ab-initio: cluster downloads, mounts, and builds.
#
#   make download     fetch the big outputs of calcs/ (*.h5, *.npz, job logs) from VSC-5
#   make upload-epw   send the EPW e-ph tensor (datasets/LiF/out/*.epmatwp) to VSC-5
#   make upload-mcp   send the inputs of the MCP accuracy test on the 12³ grid to VSC-5
#   make upload-compare  send the vertices of calcs/systematics/compare (12³ grid) to VSC-5
#   make upload-compare-replica  the same for the cluster `replica` (/data/recker/rmc/ironmc-ab-initio)
#   make download-replica        fetch what `make download` does, from replica
#   make mount-vsc    sshfs-mount VSC-5's runs/ archive at ./runs-vsc (unmount-vsc to undo)
#   make build-vsc    release build tuned for the VSC-5 zen3 nodes
#
# Code, configs and calculations (calcs/, with their small outputs) travel by
# git in both directions: commit and push here, `git pull` on the cluster, and
# the reverse for what the cluster produced. The cluster holds both checkouts
# side by side: $DATA/ironmc-ab-initio (this repo) next to $DATA/ironmc (the
# framework, ../ironmc here). Only what git ignores moves with the targets below.

# Recipes are nushell. Make expands $(VAR) before nu sees the line, so any $
# meant for nushell (variables, $"...") must be written $$ to survive make.
# .ONESHELL runs each recipe as one nu script, so `let` bindings persist across
# lines; --no-config-file skips loading the user's env.nu/config.nu.
SHELL := nu
.SHELLFLAGS := --no-config-file -c
.ONESHELL:

VSC_HOST           := samuel_soap@vsc5.vsc.ac.at
VSC_PORT           := 27
VSC_SSHFS_OPTIONS  := ServerAliveInterval=15,ServerAliveCountMax=3
REPLICA            := recker@replica.mpi.univie.ac.at
REPLICA_REPO       := /data/recker/rmc/ironmc-ab-initio

.DEFAULT_GOAL := download

.PHONY: download upload-epw upload-mcp upload-compare upload-compare-replica download-replica mount-vsc unmount-vsc build-vsc

# The gitignored outputs worth having locally: batches.h5 and the diagnostics
# files (the notebooks' input), the parameters of fits (*.npz) and the job logs. Dumps and checkpoints (*.bin)
# stay on the cluster. Tracked files are never transferred here — they arrive
# by `git pull` — so a download cannot disagree with git.
download:
	@let data = (ssh -S none -p $(VSC_PORT) $(VSC_HOST) printenv DATA | str trim)
	if ($$data | is-empty) { error make { msg: "DATA is empty on $(VSC_HOST) — is it set?" } }
	rsync -avP --prune-empty-dirs -e 'ssh -S none -p $(VSC_PORT)' "--include=*/" "--include=*.h5" "--include=*.out" "--include=*.npz" "--exclude=*" $$"$(VSC_HOST):($$data)/ironmc-ab-initio/calcs" ./

# The one input git does not carry and the cluster cannot rebuild cheaply: the
# EPW e-ph tensor the vertex-table builds read (epwdata.fmt, crystal.fmt and
# wigner.fmt are tracked). Needed once per dataset.
upload-epw:
	@let data = (ssh -S none -p $(VSC_PORT) $(VSC_HOST) printenv DATA | str trim)
	if ($$data | is-empty) { error make { msg: "DATA is empty on $(VSC_HOST) — is it set?" } }
	let dest = $$"($$data)/ironmc-ab-initio/datasets/LiF/out"
	ssh -S none -p $(VSC_PORT) $(VSC_HOST) mkdir -p $$dest
	rsync -avP -e 'ssh -S none -p $(VSC_PORT)' ...(glob datasets/LiF/out/*.epmatwp) $$"$(VSC_HOST):($$dest)/"

# Inputs of calcs/systematics/mcp (0.9 GB): the uncompressed and the SVD-800
# table on the 12³ grid (`examples/mcp_accuracy.rs` builds them) and the fitted
# MCP factor files (`notebooks/mcp_fit.py apply`). All gitignored. `/./` marks
# where the path kept on the cluster starts (rsync --relative).
MCP_FILES := mcp-accuracy-n12-full-f32.rmcvtab mcp-accuracy-n12-r800-f32.rmcvtab \
             mcp-fits/at12-fitn12-s24-r32.bin mcp-fits/at12-fitn12-s16-r64.bin
upload-mcp:
	@let data = (ssh -S none -p $(VSC_PORT) $(VSC_HOST) printenv DATA | str trim)
	if ($$data | is-empty) { error make { msg: "DATA is empty on $(VSC_HOST) — is it set?" } }
	let dest = $$"($$data)/ironmc-ab-initio/datasets/LiF"
	ssh -S none -p $(VSC_PORT) $(VSC_HOST) mkdir -p $$dest
	rsync -avP --relative -e 'ssh -S none -p $(VSC_PORT)' ...("$(MCP_FILES)" | split row " " | each {|f| $$"datasets/LiF/./($$f)" }) $$"$(VSC_HOST):($$dest)/"

# Vertices of calcs/systematics/compare on the 12³ grid (about 5 GB): tables of
# the Tucker tensors (`notebooks/tucker.py`) and of the SVD budgets, fitted
# vertices (`notebooks/shared_fit.py apply`), MCP fits, and the vertex dump that
# `ironmc fits compare` reads. rsync sends only what is new.
COMPARE_FILES := tucker/*/table-n12-*.rmcvtab tucker/svd-n12-*.rmcvtab shared-fits/*-g12.bin mcp-fits/at12-fitn12-s24-*.bin mcp-fits/{g,evec,phonon}-n12.bin
upload-compare:
	@let data = (ssh -S none -p $(VSC_PORT) $(VSC_HOST) printenv DATA | str trim)
	if ($$data | is-empty) { error make { msg: "DATA is empty on $(VSC_HOST) — is it set?" } }
	let dest = $$"($$data)/ironmc-ab-initio/datasets/LiF"
	let files = ("$(COMPARE_FILES)" | split row " ") | each {|p| glob $$"datasets/LiF/($$p)" } | flatten | path relative-to ("datasets/LiF" | path expand)
	ssh -S none -p $(VSC_PORT) $(VSC_HOST) mkdir -p $$dest
	rsync -avP --relative -e 'ssh -S none -p $(VSC_PORT)' ...($$files | each {|f| $$"datasets/LiF/./($$f)" }) $$"$(VSC_HOST):($$dest)/"

# replica also needs the EPW tensor, the two tables that `make upload-mcp` sent to
# VSC-5, the 8³ grid of the raw MCP fits, and the Tucker factors that runs on
# large grids are made from (`notebooks/tucker.py export`; e512-p512 is uncompressed).
REPLICA_FILES := $(COMPARE_FILES) out/LiF.epmatwp mcp-accuracy-n12-full-f32.rmcvtab \
                 mcp-accuracy-n12-r800-f32.rmcvtab mcp-accuracy-n8-full-f32.rmcvtab \
                 mcp-fits/{g,evec,phonon}-n8.bin tucker/LiF-tucker-{e19-p19,e31-p31,e512-p512,e53-p53,e75-p75,e96-p96,e150-p150,e200-p200,x050,x100,x150,x200}.rmctuck \
                 shared-fits/svd-n12-s24-r16.npz
upload-compare-replica:
	@let files = ("$(REPLICA_FILES)" | split row " ") | each {|p| glob $$"datasets/LiF/($$p)" } | flatten | path relative-to ("datasets/LiF" | path expand)
	ssh $(REPLICA) test -d $(REPLICA_REPO)/datasets/LiF
	rsync -avP --relative ...($$files | each {|f| $$"datasets/LiF/./($$f)" }) "$(REPLICA):$(REPLICA_REPO)/datasets/LiF/"

download-replica:
	@rsync -avP --prune-empty-dirs "--include=*/" "--include=*.h5" "--include=*.out" "--include=*.npz" "--exclude=*" "$(REPLICA):$(REPLICA_REPO)/calcs" ./

# The cluster's runs/ archive mounts at ./runs-vsc, beside the local ./runs.
mount-vsc:
	@def mounted [p] { (mountpoint -q $$p | complete).exit_code == 0 }
	let data = (ssh -p $(VSC_PORT) $(VSC_HOST) printenv DATA | str trim)
	if ($$data | is-empty) { error make { msg: "DATA is empty on $(VSC_HOST) — is it set?" } }
	mkdir "$(CURDIR)/runs-vsc"
	ssh -p $(VSC_PORT) $(VSC_HOST) mkdir -p $$"($$data)/ironmc-ab-initio/runs"
	if not (mounted "$(CURDIR)/runs-vsc") { sshfs -p $(VSC_PORT) -o $(VSC_SSHFS_OPTIONS) $$"$(VSC_HOST):($$data)/ironmc-ab-initio/runs" "$(CURDIR)/runs-vsc" }

unmount-vsc:
	@def mounted [p] { (mountpoint -q $$p | complete).exit_code == 0 }
	if (mounted "$(CURDIR)/runs-vsc") { fusermount3 -u "$(CURDIR)/runs-vsc" }

build-vsc:
	@RUSTFLAGS="-C target-cpu=znver3" cargo build --release
