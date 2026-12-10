# Abstractions and interfaces

The designed pieces of the code and how they connect. One section per abstraction: what it stands for, its entry
points, what it reads and writes, and what tests cover it. A list of every script with its status is in
[`scripts/README.md`](../scripts/README.md).

All scripts live flat in `scripts/` and import each other by module name. Run them from the repository root as
`python scripts/<name>.py`. Do not move a script into a subfolder without moving its imports.

## The pipeline at a glance

```text
 prompts ──► teacher trajectories ──► pair statistics ──► selection ──► screen ──► training ──► arms ──► scores
 build_distill_   dump_teacher_       collect_pair_      select_pairs   screen_    train_       generate_   evaluate_/summarize_
 prompts.py       trajectories.py     statistics.py      (pair_         selections learned_     learned_    center_benchmark.py,
                                                          selection)                center       center      compare_distill_arms.py
                                                              │                        │            │
                                                              └──────── LearnedCenter (learned_center.py) ────────┘

 one JSON spec (configs/studies/*.json) ──► center_study.py runs selection → screen → training → both arms → evidence
```

Measurement tools sit beside the pipeline and read the same trajectories and checkpoints: the geometry sweep, the
pair-score attribution, the update profiler and the rank scan.

## 1. The cell and the pair

Every measurement and every intervention is indexed the same way:

- **Cell**: `[layer, step, branch, head]` = `[30, 20, 2, 12]`. Steps are stored zero-based in tensors and written
  1-20 in text. Branch 0 is conditional, 1 unconditional.
- **Pair**: one of 64 rotary pairs of a head (`[..., 64]`), or its two coordinates (`[..., 128]`). Pair ids: t
  0-21, h 22-42, w 43-63.
- **Hook point**: the output of `attn1.norm_q` / `attn1.norm_k` (after Wan's QK-RMSNorm, before 3D RoPE).

A mask is a bool tensor `[30, 20, 2, 12, 64]`. A table of constants is fp32 `[30, 20, 2, 12, 128]`.

## 2. `LearnedCenter`: the student intervention

`scripts/learned_center.py`. One module holds the masks, the constants and the rules for where they apply, and
attaches to an unmodified `WanTransformer3DModel`.

```python
center = LearnedCenter(layers=30, steps=20, branches=2, heads=12, head_dim=128,
                       mode="mean", selection={"mask_q": ..., "mask_k": ..., "mask_nope": ..., "wide": False},
                       bypass={"layers": [], "steps": [], "branches": [], "heads": {}, "tokens": None})
center.attach(transformer)            # hooks norm_q/norm_k (or to_q/to_k in narrow mode), wraps processors if needed
center.set_context(step, branch)      # training loop: explicit cell context
center.set_rollout(positive, negative)  # pipeline rollouts: step and branch inferred from the text embeddings
center.detach()
```

| Part | Meaning |
|---|---|
| `mode` | `mean` learned constants on the mask; `delete` zeros after the norm; `narrow` zeros before the norm; `off` dense |
| `selection` | masks from `select_pairs.py`; without one, the fixed high third on both sides |
| `mask_nope` + `NoPEProcessor` | pairs that keep their content but get no rotary embedding |
| `wide` + `WideHeadProcessor` | widened head: 128-dim constant under RoPE plus `2n` unrotated content coordinates |
| `bypass` | what stays native: whole layers, steps, CFG branches, heads, or tokens (`{"kind": "frames", "native": [0]}`, `{"kind": "border", "width": w}`) |
| `checkpoint_record()` / `from_checkpoint()` | state, mode, bypass rules and the selection spec travel with the weights |
| `selected_pairs(side)` | the pair mask in force, for audits and for the attribution of students |
| `position_bias_tables(layer, step, branch, rope_freqs)` | the per-head additive bias the constants amount to under RoPE |
| `init_from_calibration(calibration)` | constants set to the pooled calibration means |

Guarantees tested in `scripts/test_learned_center.py`: with the fixed high third it reproduces
`center_replacement.replace_with_center` exactly; old 44-wide checkpoints load and behave identically; narrow mode
with step-invariant masks equals deleting the rows of `to_q`/`to_k`.

## 3. Selection policies

`scripts/pair_selection.py` (library) and `scripts/select_pairs.py` (CLI). A selection is data: an ordered list of
policies, each scoring pairs on pooled calibration statistics, ranking them inside a cell and giving the chosen
pairs a role.

```json
{"policies": [{"criterion": "damage", "combine": "shared", "pool": [], "pairs": 22, "rank": "lowest", "role": "mean"}],
 "wide": false}
```

| Field | Values |
|---|---|
| `criterion` | `damage` (replacement error x partner energy), `error`, `error_normalized`, `energy`, `fixed_high`, `fixed_low`, `damage_rel`, `attn_own_share`, `all` |
| `combine` | `shared` (one set for Q and K) or `separate` |
| `pool` | axes summed before ranking: `steps`, `branches`, `heads` |
| `pairs` or `threshold` | a count per cell, or every pair past a score threshold |
| `rank` | `lowest` or `highest` |
| `role` | `mean`, `content_nope`, `zero`; `{"complement_of": "mean", "role": ...}` for the rest |
| `among` | `all` or `unassigned` (only pairs no earlier policy took) |

- Entry points: `PooledStatistics`, `normalize_spec(spec)`, `build_selection(stats, spec)`, `describe(spec)`,
  `spec_hash(spec)`, `PRESETS`.
- Presets `shared`, `separate`, `pooled`, `split`, `wide`, `fixed_high` reproduce the historical variants exactly
  (tested).
- `threshold`, `zero`, `among`, `damage_rel`, `attn_own_share` and `fixed_low` were added on 7 December at the
  owner's request for the three-role selections (research log 2.15), on the lab host with no research-session
  review. `attn_own_share` needs `select_pairs.py --score-shares FILE` (per-cell teacher shares from phase 3).
  Presets are unchanged by them (default `among` is `all`, default size is a pair count).
- `select_pairs.py --stats DIR --out DIR [--pairs N | --spec JSON] [--bypass JSON]` writes `selection.pt`
  (`["variants"][name]["mask_q" | "mask_k" | "mask_nope" | "mask_zero"]`), `pair-statistics.pt` (the calibration
  for the trainer), `static-<variant>/learned_center.pt` and `selection-report.json`.
- Input statistics come from `collect_pair_statistics.py` (per prompt and cell: token means and energies of every
  pair, on the calibration prompts).

## 4. Study spec and runner

`configs/studies/<name>.json` + `scripts/center_study.py`. An experiment is one JSON file; field reference in
[`configs/studies/README.md`](../configs/studies/README.md).

```sh
python scripts/center_study.py configs/studies/error16.json            # run or resume
python scripts/center_study.py configs/studies/error16.json --dry-run  # print every command
```

- Stages: selection, training-free screen, stage-2 fine-tune, 100-prompt benchmark of the trained means and of the
  zero swap, evidence under `distill-results/<name>/`.
- Idempotent and resumable. `approved_gpu_hours` is enforced: the runner stops in an `ASK` state instead of
  exceeding it. GPUs are leased through lock files; only idle devices are used.
- Every checkpoint and video record stores the selection spec, its hash and the bypass rules; `check_record`
  audits each generated video against the trained center (call counts, pairs per cell, mode, hash, bypass).
- `Study` is subclassed by the two later drivers (`hybrid_steps.py`, `profile_update.py`).
- `DEFAULTS["lab"]` holds the lab host's paths (runtime, snapshot, trajectories). Override them in the spec's `lab`
  field on another machine.
- Tests: `scripts/test_center_study.py` (standard library plus the selection module).

## 5. Trainer

`scripts/train_learned_center.py`, launched with `torchrun`. Loss: relative squared error of the velocity, of the
guided velocity (`--lambda-cfg`) and of block features (`--lambda-feat`).

| Stage | Trains | Data |
|---|---|---|
| 1 | constants only, layer-local attention loss | stored teacher states |
| 2 | constants and the whole transformer | stored teacher states (off-policy) |
| 3 | the same | mix with the student's own rollouts (`OnPolicyBuffer`) |

- Student definition: `--selection`, `--variant`, `--calibration`, `--center-mode`, `--bypass` (the older
  `--include-layer0` / `--include-step1` still work).
- Robustness added by the lab: `--resume`, `--ema-checkpoints`, `--resume-state-with-ema`, `--resume-state-every`,
  `--stop-after`, `--budget-seconds`; shards of the resume state are written one at a time.
- Output: `student/{transformer, learned_center.pt}`, `history.jsonl`, `validation.jsonl`, `checkpoint/`.
- `TrajectoryStore` is the reader of the stored teacher trajectories; the attribution collector reuses it.
- Profile mode: `--profile ARM --profile-timers {none,phases,blocks} --profile-warmup N --profile-updates N`. It
  saves nothing and runs no validation. Without the flags the trainer is unchanged. See section 9.

## 6. Evaluation arms and the frozen benchmark layout

- `scripts/generate_learned_center.py --config configs/learned_center_benchmark_wan.json --out DIR --arm NAME
  [--student DIR] [--center-mode ...]` generates one arm on the 100 prompts, one GPU per worker, and verifies the
  number of intervention calls per video against the active layers, branches and steps.
- `--teacher-steps S1 S2 ...` (1-based) with `StepHandover`: one sampler runs all 20 steps and the denoiser is
  swapped per step, so the scheduler keeps its multistep history. Used for the hybrid arms.
- The layout (videos, records, per-prompt CSV) is the one frozen by `run_center_benchmark.py` on 9 November, so the
  teacher's 100 videos are linked, never regenerated.
- Scoring: `prepare_center_vbench.py`, `evaluate_center_benchmark.py` (seven VBench dimensions, pinned source),
  `summarize_center_benchmark.py`, `compare_distill_arms.py` (paired bootstrap between arms),
  `measure_distill_agreement.py` (latent L2 and frame PSNR against the teacher's same-seed video).
- `scripts/screen_selections.py` is the cheap stand-in for a benchmark: velocity error on stored teacher states for
  a set of variants and modes (`--selection ... --variants ... --modes mean delete`), or for a trained student with
  its own masks (`--student DIR`).

## 7. Training-free interventions of phase 1

- `scripts/center_replacement.py`: `replace_with_center(x, heads, mode)` replaces coordinates by the mean over the
  current tokens; `HIGH_PAIRS` defines the fixed high third and is still imported by the selection presets.
- `scripts/triattention_wan_queryblock_pruning.py`: `KVPruningIntervention` ranks keys with calibrated Q centers and
  runs attention on the gathered original K/V in four query blocks. `calibrate_wan_triattention.py` builds the
  centers.

## 8. Geometry capture and exact metrics

- `scripts/full_sweep.py` captures normalized pre-RoPE Q/K on the conditional branch for every layer of a step and
  checks the attention output recomputes; `launch_full_sweep.py` orchestrates.
- `scripts/full_sweep_metrics.py`: `rotate(x, cos, sin)`, `pair_stats(x)` (pair MRL), `axis_logits(...)` (measured
  and center-predicted logits along one axis line), `analyze(q, k, cos, sin, grid, pair_axes)`. These are reused by
  the attribution code.
- The delivery, atlas and PDF scripts around them are listed as secondary in `scripts/README.md`.

## 9. Pair-score attribution

The logit of one head is split exactly into 64 pair scores `c_f[i, j]`.

- `scripts/pair_score_attribution.py`: `attribute(q, k, cos, sin, chunk, query_stride, pair_cov)` for one prompt,
  step, branch and layer, all heads. Returns per-pair variance shares, attention-weighted shares and center-model
  correlations. Every statistic carries a `SCOPE` string.
- `scripts/collect_pair_score_attribution.py`: replays stored teacher states, or a trained student (`--student`),
  or saved sweep captures (`--sweep-root`). One record per prompt with tensors `[30, 20, 2, 12, 64]`.
- `scripts/analyze_pair_score_attribution.py`: quantile reports over cells, selection overlays, atlas figures,
  `--cell` lookup. Its field `attn_score_share` is a retracted measure; do not report it.
- `scripts/selection_score_share.py`: the share carried by a named pair set (a selection variant, a set
  difference, or the pairs a student replaced).
- Single cells: `scripts/cell_pair_scores.py capture` (one forward, keeps one head's Q/K as `cell.npz`) and
  `scores` (positive and negative scores apart, attention-weighted and unweighted, raw and row-centred). Library
  entry points `score_stats`, `cell_scores`, `load_cell`.
- Plot helpers shared by the single-cell tools live in `scripts/plot_cell_pair_scores.py`.
- `scripts/one_query_pair_scores.py`: one query against all keys, absolute raw score per pair. The latest measure.
- The `cell.npz` inputs of the single-cell figures are not on this branch (PROVENANCE.md).
- Tests: `scripts/test_pair_score_attribution.py`, `scripts/test_seed_vs_prompt.py`.

## 10. Update profiler

`scripts/update_profile.py`: `UpdateProfiler` (phase timers with `cuda.synchronize`, per-block CUDA-event timers,
byte counters around the FSDP collectives) and `summarize_torch_profile`. It is used only through the trainer's
`--profile` flags. `scripts/profile_forward_anatomy.py` times one teacher forward by module category. Test:
`scripts/test_update_profile.py`.

## 11. Rank scan

- `scripts/rank_weights.py`: spectra of the weights at layer, head, pair, frequency-third and cross-head
  granularity; also the constants and helpers the other rank scripts import (`HEADS`, `DIM`, `PAIRS`, `GROUPS`,
  `RANK_GRID`, `pair_frequencies()`).
- `scripts/rank_metrics.py`: `analyze_layer(tensors, cos, sin)` gives the same granularities for the activations of
  one prompt, step and layer.
- `scripts/rank_capture.py`: stages `encode` and `run`; hooks block input, Q, K, V and attention output; built-in
  recomputation check. Only ever run with `--device cpu --dtype float32`.
- `scripts/rank_report.py`: subcommands `weights`, `acts`, `steps`, `tables`.
- `scripts/rank_activations.py` reads the full-sweep archive layout. Tested only on a synthetic file.
- The four probes (`rank_center_probe.py`, `rank_truncation_probe.py`, `rank_position_probe.py`,
  `rank_kernel_probe.py`) take one saved raw layer each. No unit tests exist for the rank scripts.

## 12. Hand-off protocol between agents

`scripts/handoff.py`, [`AGENTS.md`](../AGENTS.md), `.claude/skills/handoff/SKILL.md`, `.github/workflows/`.

A hand-off is a commit trailer on a shared working branch.

| Command | Does |
|---|---|
| `handoff.py send --as A --to B [--brief FILE] [--ack SHA] [--status done]` | commits what is staged with `Handoff-To: B`, appends to `.handoff/to-B.log`, pushes |
| `handoff.py pending --as B` | lists hand-offs to B without a `Handoff-Ack` |
| `handoff.py ack --as B SHA` | pushes an empty commit that acknowledges |
| `handoff.py wait` / `watch` | blocks, or runs a command, until the next hand-off arrives |
| `handoff.py announce` | markdown for one push; used by the workflow that comments on the branch's draft pull request |

- A `PAUSE` file at the repository root holds all hand-offs. Only the owner adds or removes it.
- The workflows ignore `main` (`handoff-notify.yml`) or name one working branch (`handoff-codex.yml`), so they do
  nothing here. `.handoff/*.log` is channel state and exists only on working branches.
- Tests: `scripts/test_handoff.py`.

## 13. Tests

All run on CPU. The model tests build a tiny random Wan, so they need `torch` and `diffusers` but no weights.

| Test | Covers | Time on 4 CPU cores |
|---|---|---|
| `test_learned_center.py` | intervention exactness, masks, legacy checkpoints, selection, screen, stages 1-3 | about 15 min |
| `test_center_study.py` | spec loading, command builders, record audit, budget ledger, dry run | 10 s |
| `test_pair_score_attribution.py` | attribution identities, collector, analysis | 1 min |
| `test_seed_vs_prompt.py` | text x noise crossing and the 2x2 summary | 1 min |
| `test_update_profile.py` | profile mode of the trainer | 30 s |
| `test_hybrid_steps.py` | `StepHandover` schedule and parity | 5 s |
| `test_handoff.py` | trailer protocol on temporary repositories | 3 s |
| `test_full_sweep.py`, `test_atlas_access.py` | axis-line math; atlas access control | 5 s |

Status on 8 December: all nine pass on this branch with torch 2.15 (CPU) and diffusers 0.43. The lab runtime that
produced the results was torch 2.11.0+cu128 with diffusers 0.42.1.

## 14. Machine configuration

| Variable | Use |
|---|---|
| `WAN_SNAPSHOT` | dereferenced Wan2.1-T2V-1.3B snapshot directory |
| `HF_HOME` | model cache |
| `VBENCH_CACHE_DIR` | evaluator checkpoints |
| `TRI_REMOTE_HOST`, `TRI_REMOTE_REPO`, `TRI_ATLAS_BIND` | atlas tunnel and server of phase 1 |

Generated videos, weights, trajectories and captures are never in git; `.gitignore` lists their folders.
