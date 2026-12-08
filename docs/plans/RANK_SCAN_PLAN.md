# Rank scan: executor plan

Task list for an agent with the GPU data host: the Wan snapshot, CUDA, and the
full-sweep archive `out/full-sweep-wan-20261101/`. Results so far and the scope
of every number are in [`out/rank-scan/README.md`](../../out/rank-scan/README.md).
Everything already there was produced on a 4-core CPU container without the
archive, fp32: weights for all layers; activations for p03 (steps 1, 5, 10,
15, 20) and p00 (steps 1, 10, 20), every layer; raw tensors for layer 15 on
p03 (plus layers 0–3 and 26–29 at step 10) and layers 0, 1, 15, 28, 29 on p00.

**Priority order after the CPU results:** task 4b (positional-head census) is
now the most informative measurement; task 5 (PCA latents) already failed its
decision rule at the layers probed on CPU and only needs confirming.

## Rules (from `AGENTS.md` and the user)

- **Do not average.** Report one matrix per number. Summaries are ranges
  (min – max, naming the extreme cell) or counts of cells; never a mean over
  layers, heads, pairs, prompts, steps or tokens.
- For every result state: which tensor, pairs vs whole head vs whole layer,
  which prompt(s), which denoising step(s), which layers/heads, CFG branch,
  pre- or post-RoPE, centered or not, and that SVD rows are all 10,800 video
  tokens of one forward.
- Energy rank (r90/r99) is not approximation quality. Any claim that a rank
  "works" needs the attention-output error from task 5, then generation.
- Keep credentials, hostnames and connection settings out of git. Full spectra
  (`out/rank-scan/*.pt`, `out/rank-scan/acts*/`) stay untracked; commit
  figures, `*-cells.npz`, `*-summary.json`, tables and the write-up.

## Setup

```sh
git fetch origin claude/hopeful-turing-fs5564 && git checkout claude/hopeful-turing-fs5564
pip install torch diffusers transformers safetensors sentencepiece protobuf ftfy matplotlib numpy
export WAN_SNAPSHOT=<path to the Wan-AI/Wan2.1-T2V-1.3B-Diffusers snapshot, revision 0fad780a534b6463e45facd96134c9f345acfa5b>
```

All scripts are run from the repository root as `python scripts/<name>.py`
(they import each other from `scripts/`).

## Task 1 — Reproduce the weight scan (6 min CPU, sanity only)

```sh
python scripts/rank_weights.py --snapshot "$WAN_SNAPSHOT" --out out/rank-scan/weights-wan.pt
python scripts/rank_report.py weights
git diff --stat out/rank-scan/figures/weights-summary.json
```

**Accept** if `weights-summary.json` is unchanged (same snapshot, fp64 linear
algebra; last-digit float differences are acceptable, different integer ranks
are not). Report any difference before continuing.

## Task 2 — Q/K spectra from the existing archive (no forward pass)

`scripts/rank_activations.py` has only been tested on a synthetic file in the
archive layout, never on the real archive. Validate it first on one layer.

```sh
python scripts/rank_activations.py --archive out/full-sweep-wan-20261101 --prompts p03 --steps 1 --layers 15
```

**Accept** if, for prompt p03 / step 1 / layer 15, the pair MRL in the new file
matches the archive's own verified metric for all 12 heads × 64 pairs:

```python
import json, torch
new = torch.load("out/rank-scan/acts-archive/p03/step-001/layer-015.pt")
old = json.load(open("out/full-sweep-wan-20261101/p03/step-001/layer-015.json"))
for name in ("q", "k"):
    diff = (new["pair"][name]["mrl"] - torch.tensor(old[f"{name}_pair_mrl_pre"])).abs().max()
    print(name, float(diff))   # expect < 1e-4
```

If that passes, run everything (CPU, about 16 s per layer on 4 cores):

```sh
python scripts/rank_activations.py --archive out/full-sweep-wan-20261101 --prompts p00 p01 p02 p03 --steps 1 5 10 15 20
for p in p00 p01 p02 p03; do
  for s in 1 5 10 15 20; do python scripts/rank_report.py acts --acts out/rank-scan/acts-archive --out out/rank-scan/figures-archive --prompt $p --step $s --figures core; done
  python scripts/rank_report.py steps  --out out/rank-scan/figures-archive --prompt $p --steps 1 5 10 15 20
  python scripts/rank_report.py tables --out out/rank-scan/figures-archive --prompt $p --steps 1 5 10 15 20
done
```

**Deliver**: the four `acts-<prompt>-tables.md` files. **Answer**, per prompt
and per step, without pooling prompts: (a) does the post-RoPE cross-head
collapse stay confined to the high-frequency third (the "≤ 4 of 24" counts are
0 in every middle/low third for p03 steps 1 and 5 on the CPU run)? (b) how do
the head-level K/Q r90 ranges move from step 1 to step 20?

Note the archive is bf16 and Q/K only: spectrum tails below about 1e-5 of the
total energy are rounding noise, and V, the attention input and the head
outputs are not available from it (task 3).

## Task 3 — New GPU capture with V, attention input and head outputs

`scripts/rank_capture.py` has only been run with `--device cpu --dtype float32`.
The GPU/bf16 path is untested. Its built-in check recomputes every head's
attention output from the captured Q/K/V at layers 0, 15, 29 of each captured
step and aborts above `--validate-tolerance` (default 1e-3 relative).

```sh
python scripts/rank_capture.py encode --device cuda --prompts p00 p01 p02 p03
python scripts/rank_capture.py run --device cuda --dtype bfloat16 --prompts p00 p01 p02 p03 \
    --steps 1 5 10 15 20 --save-raw $(seq 0 29)
```

`--save-raw` applies to every captured step and writes about 230 MB per layer
per step (fp16): all 30 layers × 5 steps × 4 prompts is about 140 GB. If that
is too much, keep all 30 layers but capture steps 1, 10, 20 only (85 GB), or
two prompts. Task 4b needs every layer.

**Accept** if (i) every printed validation error is ≤ 1e-3, and (ii) with the
CUDA generator and bf16 this run follows the archive's protocol, so the saved
raw Q/K for p03 / step 1 / layer 15 should agree with the archive's
`layer-015.pt` (`q`, `k` are `[12, 10800, 128]` there and `[10800, 1536]` here:
compare after `permute(1, 0, 2).reshape(10800, 1536)`; raw files are fp16, so
expect agreement to fp16 rounding, about 1e-3 relative). If (ii) fails, report
the mismatch size; do not silently continue, because it means the two captures
are different trajectories.

Then render (full figure set for steps 1 and 20, core for the rest) and build
tables exactly as in task 2 with `--acts out/rank-scan/acts --out
out/rank-scan/figures`. This overwrites the CPU p03 figures; keep a copy first
(`cp -r out/rank-scan/figures out/rank-scan/figures-cpu-fp32`) and report
whether the p03 tables agree between the CPU fp32 and GPU bf16 runs.

**Answer**: the `[K ; V]` layer-level and V head-level rows of the tables for
all four prompts and five steps. On CPU, p03, heads with V r90 ≤ 64 fell from
266 (step 1) to 147 (step 5) of 360; does V keep losing low rank?

## Task 4 — Position-only vs content, more layers

```sh
for s in 1 5 10 15 20; do for l in $(seq 0 29); do
  python scripts/rank_center_probe.py --prompt p03 --step $s --layer $l
done; done
```

Writes `figures/center-probe-<prompt>-step<SSS>-layer<LLL>.json`, one row per
head. **Answer**: in which layers and steps does the position-only term
`R(p)c` hold a large share of K energy in few directions, and is the rotated
content always higher-rank than the pre-RoPE content (true for all 12 heads of
layer 15 at steps 1 and 5 on CPU)?

## Task 4b — Census of positional and fixed-offset heads (all layers)

CPU finding to extend (README §3.6; p00 at steps 1, 10, 20 on layers 0, 1,
28, 29, and p03 at step 10 on layers 0–3 and 26–29, where it reproduced): heads
whose QK weight form is rank 1–2 behave as content-free operators. Layer 28 H8
copies the token above, H11 the token below, layer 29 H9 the same site one
frame earlier: for every query that has that neighbour, a hard gather of V
reproduces the head's output to ≤ 0.0003 relative error at steps 10 and 20.

```sh
for p in p00 p01 p02 p03; do for s in 1 10 20; do for l in $(seq 0 29); do
  python scripts/rank_position_probe.py --calib $p:$s --test $p:$s --layer $l
  python scripts/rank_kernel_probe.py   --spec  $p:$s --layer $l
done; done; done
# does one video's position-only kernel serve another?
for l in $(seq 0 29); do python scripts/rank_position_probe.py --calib p03:10 --test p00:10 --layer $l; done
```

Both scripts run attention on CPU one head at a time (about 1–2 minutes per
layer on 4 idle cores). Do not run them alongside a CPU capture: on the 4-core
container that slowed the capture several-fold.

**Accept** (reproduces the CPU run): p00 step 10, layer 28, in
`figures/kernel-L028-p00-s10.md` — H8 modal offset (0, −1, 0), 10440 of 10440
queries, hard-gather error 0.0000; H11 (0, 1, 0), 10440 of 10440, 0.0000; and
layer 29 H9 (−1, 0, 0), 9900 of 9900, 0.0000. With bf16 capture expect the
same counts and errors below 1e-3.

**Answer**, per prompt and step, never pooled: (a) the list of (layer, head)
with position-only output error < 0.05 and < 0.15, next to the uniform
attention error and the weight-level QK r90 (first row of the README §3.6
tables); (b) the list of heads whose hard-gather error is < 0.01 for the
queries that have the neighbour, with the offset; (c) whether those lists are
the same four prompts and three steps; (d) for the cross-prompt run, whether
position-only error with another video's centers stays within 0.02 of the
in-sample value. If (a)/(b) stay at a handful of heads, this is a mechanism
note, not a speed-up: say so.

## Task 5 — Go/no-go: does a low-rank [K ; V] latent preserve attention output?

This is the measurement that decides whether the direction is worth more work.

```sh
# in-sample, held-out step, held-out prompt
python scripts/rank_truncation_probe.py --calib p03:5 --test p03:5 --layer 15
python scripts/rank_truncation_probe.py --calib p03:1 --test p03:5 --layer 15
python scripts/rank_truncation_probe.py --calib p00:10 --test p03:10 --layer 15
```

Run the three forms for every raw layer of task 3 (0, 5, 10, 15, 20, 25, 29)
and steps 1, 10, 20. Each run writes a `.md` table and a `.json`: one relative
error per head (‖ẑ − z‖_F / ‖z‖_F over all 10,800 tokens, every query against
every key) for ranks 64 … 1024 of 3072, for compressing K and V together, K
only, and V only. The token mean is kept exactly, so the position-only part of
K is not approximated. The script runs attention on CPU one head at a time
(about 10 minutes per run on 4 cores); moving `attend` to CUDA is a safe
speed-up.

CPU reference point, layer 15, p03, statistics and test both from step 5
(in-sample, the easiest case): K+V error per head is 0.078 – 0.166 at rank 256,
0.037 – 0.076 at rank 512, 0.011 – 0.029 at rank 1024.
With statistics from step 1 tested on step 5 it is 0.500 – 0.794, 0.361 –
0.568 and 0.162 – 0.290, driven by V (README §3.4). Step 1 is a pure-noise
input, so also calibrate on a mid-trajectory step.
**Held-out prompt, already run on CPU:** layer 15, latent from p03 step 10
tested on p00 step 10: 0.518 – 0.805 at rank 256, 0.346 – 0.572 at rank 512,
0.148 – 0.249 at rank 1024 (in-sample on p00: 0.016 – 0.030 at 1024). Held-out
step on p00 (step 10 → 20) at layers 0, 1, 28, 29: worst head 0.58, 0.56,
0.69, 0.89 at rank 1024. The decision rule below is therefore already failed
at every layer probed; this task is confirmation on the remaining layers and
prompts, not an open question.

**Answer**, per layer and step, without pooling heads: the smallest rank at
which the *worst* head is under 5% and under 1% error, for in-sample, held-out
step and held-out prompt. **Decision rule to report against**: if most layers
need more than about 1024 of 3072 for the worst head to stay under 5% on a
held-out prompt, plain PCA latents are not a viable MLA-style conversion
without retraining, and the next thing to try is an output-aware factorization
(fit the latent to minimise attention-output error rather than K/V energy)
rather than generation runs.

Two known improvements over this plain joint PCA are listed in
[`out/rank-scan/RELATED-WORK.md`](../../out/rank-scan/RELATED-WORK.md) and should be
tried before concluding "no": rescale K against V before the joint PCA (the
"K only" and "v only" rows show which side dominates the error), and fit the
latent to the Q·Kᵀ product instead of to K. Neither is implemented here. Read
VideoMLA (arXiv 2605.30351) first: it targets the same model with a trained
MLA and reports that no training-free conversion worked for them.

Only if task 5 finds a rank with small held-out error in every probed layer:
implement the truncation as a forward hook on all 30 layers and both CFG
branches, generate the four sweep prompts at that rank, and compare with the
baseline videos before any VBench run. That code does not exist yet.

## Task 6 — Write-up

Extend `out/rank-scan/README.md` §3 with one table row per step and prompt
(paste from the generated `*-tables.md`), add the task 4 and task 5 tables,
and update §4 "What it does not establish". Update the PR description. State
plainly which accept checks passed, which failed, and which were not run.

## Known gaps in the tooling

- `rank_activations.py`: synthetic-layout test only (task 2 validates it).
- `rank_capture.py`: GPU and bf16 paths never executed (task 3 validates them).
- `rank_report.py steps/tables` assume all listed steps were rendered with
  `acts` first.
- `rank_center_probe.py`, `rank_truncation_probe.py`, `rank_position_probe.py`
  and `rank_kernel_probe.py` rebuild the RoPE angles
  from the formula for a 12×30×30 grid; the reconstruction reproduces the main
  scan's layer-15 head ranks exactly, but pass `--grid` for any other size.
- `rank_kernel_probe.py` picks one modal offset per head; a head that mixes
  several fixed offsets is reported as a poor single-offset fit.
- The probes use 2 threads each by default and stall a concurrent CPU capture.
- Cross-attention activations and the unconditional CFG branch are not
  captured by any script here.
