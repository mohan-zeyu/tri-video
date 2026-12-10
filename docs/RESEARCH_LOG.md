# Research log

Every step of the project in the order it was done: the question, what ran, the result with its scope, the
conclusion, and where the evidence is. Written on 8 December 2026 when the four working branches were consolidated
(see [PROVENANCE.md](PROVENANCE.md)).

How the numbers got here:

- Phase 1 is taken from [handoff.md](handoff.md) sections 1-15 and the two reports of that phase.
- Phases 2-4 are taken from the committed reports and result folders named in each entry, cross-checked with the
  sessions that own the branches.
- The table in [2.16](#216-every-benchmark-arm-against-the-teacher) was recomputed on 8 December from the committed
  `summary.json` files.
- Nothing was rerun for this log. No GPU work happened during consolidation.

## Conventions used in every entry

| Term | Meaning |
|---|---|
| Model | Wan2.1-T2V-1.3B (Diffusers), 30 layers x 12 heads x 128 dimensions per head, self-attention only unless stated |
| Token grid | 45 frames at 480x480 give 12 x 30 x 30 = 10,800 video tokens |
| Rotary pair | 2 of the 128 coordinates of one head. 64 pairs: t 0-21, h 22-42, w 43-63. Inside an axis a larger index is a lower frequency |
| High third ("fixed high") | t 0-7, h 22-28, w 43-49: 22 pairs, 44 coordinates |
| Pair MRL `R_f` | `‖mean over tokens of x_f‖ / mean over tokens of ‖x_f‖` for one pair of one head, Q and K separately |
| Cell | one layer x denoising step (1-20) x CFG branch x head, for one prompt where a prompt is named |
| Benchmark protocol | 100 prompts from the VBench category lists, one fixed seed each, 20 UniPC steps, shift 3, CFG 5, empty negative prompt, 45 frames at 480x480. Not the official Wan recipe |
| "100p" | mean of the 100 per-video VBench scores of one arm. Differences are paired by prompt; 95% intervals are percentiles of 10,000 prompt resamples (NumPy seed 20261109) |
| "val" | guided (CFG 5) relative squared error of the predicted velocity against the bf16 teacher, whole latent, on stored teacher entering states, averaged over the stated held-out prompts x 20 steps |
| Teacher | the unmodified bf16 model. "Baseline" in result files is the teacher's 100 videos |
| EMA / live | benchmarks use the final EMA weights. Validation rows written during training use the live weights |

One seed per prompt everywhere. No speed-up was measured in any phase.

## Timeline across topics

The phases below are topics, and each is in date order inside. Phases 2 and 3 ran side by side from 18 to 26
November, so this table puts every step of every topic in one calendar order. Dates are the commit dates of each step's results (the working branches' commits, mostly in UTC+8). A brief's
date is its commit date and can be later than the work it describes (2.1). Briefs are listed in
[briefs/README.md](briefs/README.md).

| Date (2026) | Topic | Step | Log | Brief, plan or spec |
|---|---|---|---|---|
| 29-31 Oct | Observation | synthetic-input probe on Wan, LTX, CogVideoX | [1.1](#11-synthetic-input-probe-on-three-models-29-31-october) | |
| 31 Oct | Observation | real-prompt pipeline probe; later found to be the unconditional pass | [1.2](#12-real-prompt-pipeline-probe-31-october) | |
| 1-8 Nov | Observation | complete conditional Wan sweep and its analyses | [1.3](#13-complete-conditional-wan-sweep-from-1-november), [1.4](#14-how-the-mrl-pattern-moves-across-steps-heads-and-layers-to-8-november) | [plans/FULL_SWEEP_PLAN.md](plans/FULL_SWEEP_PLAN.md) |
| 9 Nov | Observation | mean replacement in generation, 100 prompts | [1.5](#15-mean-replacement-in-generation-9-november) | [plans/CENTER_BENCHMARK_PLAN.md](plans/CENTER_BENCHMARK_PLAN.md) |
| 9 Nov | Observation | audit against the official TriAttention code | [1.6](#16-audit-against-the-official-triattention-code-9-november) | |
| 9 Nov | Observation | center-guided key pruning, then profiling started and stopped | [1.7](#17-triattention-style-key-pruning-on-base-wan-9-november), [1.8](#18-performance-profiling-of-the-pruning-prototype) | |
| 13-15 Nov | Distillation | plan, prompts, teacher trajectories, references | [2.0](#20-data-and-references-13-15-november) | [plans/DISTILL_PLAN.md](plans/DISTILL_PLAN.md) |
| 14-17 Nov | Distillation | fixed high third: static arm, stages 1-3, dense and narrow controls | [2.1](#21-fixed-high-third-three-stages-and-three-controls-14-17-november) | DISTILL_AGENT (14 Nov), DISTILL_CONTROLS (16 Nov) |
| 16 Nov | Distillation | pair selection by damage; training-free screen | [2.2](#22-choosing-the-pairs-per-cell-16-november) | DISTILL_SELECTION |
| 16-17 Nov | Distillation | shared22 with a tuned recipe | [2.3](#23-shared22-with-a-tuned-recipe-16-17-november) | |
| 17 Nov | Distillation | zeros instead of means | [2.4](#24-zeros-instead-of-means-17-november) | |
| 17-18 Nov | Distillation | removal before the norm | [2.5](#25-removing-the-pairs-before-the-norm-17-18-november) | DISTILL_REMOVAL |
| 18 Nov | Distillation | means and zeros swapped at inference | [2.6](#26-fine-tune-then-swap-means-and-zeros-18-november) | DISTILL_SWAP |
| 18 Nov | Attribution | whole-teacher pair-score attribution | [3.A](#3a-attribution-over-the-whole-teacher-18-november) | SCORE_ATTRIBUTION |
| 19 Nov | Distillation | the benchmark protocol saturates (side note) | [2.7](#27-side-note-the-benchmark-protocol-saturates-19-november) | |
| 19-20 Nov | Distillation | content/position split with NoPE | [2.8](#28-contentposition-split-with-nope-19-20-november) | DISTILL_NOPE |
| 20-21 Nov | Distillation | shared22 with nothing exempt | [2.9](#29-shared22-with-nothing-exempt-20-21-november) | DISTILL_NOEXEMPT, AGENT_TAKEOVER |
| 20-21 Nov | Distillation | widened head | [2.10](#210-widened-head-20-21-november) | DISTILL_WIDE |
| 21-22 Nov | Distillation | shared32; first study run from a spec | [2.11](#211-shared32-with-nothing-exempt-21-22-november) | `configs/studies/shared32.json` |
| 22 Nov | Attribution | shares across steps; selected sets in the teacher; inside the students | [3.B](#3b-across-denoising-steps-22-november), [3.C](#3c-share-of-the-selected-sets-in-the-teacher-22-november), [3.D](#3d-inside-the-trained-students-22-november) | DISTILL_SCORE_STEPS, _SHARED32, _STUDENTS |
| 23 Nov | Attribution | summary document; twelve single cells | [reports/SCORE_ATTRIBUTION_HANDOFF.md](reports/SCORE_ATTRIBUTION_HANDOFF.md), [3.F](#3f-single-cells-23-november) | DISTILL_SCORE_CELL, _CELL2, _CELL3, _CELL4 |
| 25 Nov | Attribution | text or noise seed; one query; per-query attention change | [3.G](#3g-text-or-noise-seed-25-november), [3.H](#3h-one-query-against-all-keys-25-november), [3.I](#3i-per-query-attention-change-25-november-discussion-only) | DISTILL_SCORE_SEED |
| 25-26 Nov | Distillation | teacher on the first steps, student on the rest | [2.12](#212-teacher-on-some-steps-student-on-the-others-25-26-november) | DISTILL_PROFILE |
| 25-26 Nov | Distillation | where one optimizer update goes | [2.13](#213-where-one-optimizer-update-goes-25-26-november) | DISTILL_PROFILE |
| 27-30 Nov | Distillation | error16 against damage16; selection policies and bypass rules added | [2.14](#214-which-criterion-replacement-error-alone-or-with-partner-energy-27-30-november) | `configs/studies/error16.json`, `damage16.json` |
| 2 Dec | Rank scan | weights, activations, low-rank latents, positional heads | [4.A-4.E](#phase-4-rank-scan-of-weights-and-activations-2-december) | [plans/RANK_SCAN_PLAN.md](plans/RANK_SCAN_PLAN.md) (GPU part not run) |
| 7 Dec | Distillation | three-role selections, training-free screen | [2.15](#215-three-role-selections-training-free-screen-only-7-december) | none (shell scripts in the result folder) |
| 8-10 Dec | | consolidation into one branch; nothing rerun | | [PROVENANCE.md](PROVENANCE.md) |

Phase 1 left few commits (30 October to 9 November); its record is [handoff.md](handoff.md) sections 1-15 and the
two reports. Exploration that never reached git, such as discussions in chat sessions, is not in this log.

---

## Phase 1. Is the TriAttention observation true in video diffusion? (29 October to 9 November)

Starting point: TriAttention (arXiv 2604.04921), Observation 3.1. Pre-RoPE Q/K vectors of an LLM concentrate around
non-zero centers, so attention logits can be predicted from the centers and keys can be pruned.

### 1.1 Synthetic-input probe on three models (29-31 October)

- **Question.** Do pre-RoPE Q/K concentrate in video DiTs with 3D RoPE?
- **Ran.** Transformer-only forwards of Wan2.1-1.3B, LTX-Video 2B and CogVideoX-2b (no RoPE, the control) on
  random-normal latents with a zeros text embedding, bf16, three timesteps, two seeds.
- **Result.** Scope: mid timestep, zeros text, mean over layer x head.
  - Whole-vector MRL before RoPE, Q / K, all tokens in fp32: Wan 0.857 / 0.878, LTX 0.810 / 0.793, Cog 0.854 / 0.879.
  - After RoPE (Q): Wan 0.631, LTX 0.204.
  - Dominant-pair MRL (the paper's metric; top pair by `‖q_f‖·‖k_f‖` per head; 512-token bf16 subsamples), mean /
    median over heads: Wan 0.972 / 0.992, LTX 0.922 / 0.987, Cog 0.921 / 0.984. Paper, Qwen3-8B: 0.977 mean.
  - Mean `R_f` over all pairs: 0.785 / 0.694 / 0.819.
- **Conclusion.** The concentration exists in video DiTs. The model without RoPE concentrates too, so RoPE does not
  cause it; RoPE rotates the concentrated mass apart.
- **Caveat.** Noise inputs overestimate MRL by 0.06-0.14 against real prompts (1.2).
- **Evidence.** [reports/OBSERVATION_3_1_REPORT.md](reports/OBSERVATION_3_1_REPORT.md), `out/{wan,ltx,cog}.json`,
  `out/*-pair-mrl*`. Code: `scripts/probe_video.py`, `pair_detail.py`, `analysis_series.py`.

### 1.2 Real-prompt pipeline probe (31 October)

- **Ran.** Full pipelines with real text encoding and scheduler trajectories, one prompt per model, one seed.
- **Result.** Wan, whole-vector Q MRL at steps 0 / 10 / 19: 0.776 / 0.754 / 0.816 (mean over layer x head, all
  tokens of one prompt). Post-RoPE 0.48-0.54 at every step.
- **Corrected later.** The Wan hook kept the last CFG pass, which is the unconditional one, while the report called
  it conditional. The complete sweep (1.3) supersedes the interpretation.
- **Evidence.** `out/wan-pipeline.json`, `out/cog-pipeline.json`. Code: `scripts/pipeline_probe.py`.

### 1.3 Complete conditional Wan sweep (from 1 November)

- **Question.** The paper's Figure 2 panels (pair scatter before and after RoPE, concentration across heads, logit
  prediction from centers) for every prompt, step, layer, head and axis.
- **Ran.** 4 prompts (p00-p03, shared seed 0) x 20 steps x 30 layers x 12 heads, conditional branch, all 10,800
  tokens. 2,400 layer captures, 159.3 GB of bf16 Q/K on the data host. All 144 attention-output recomputation
  checks are bit-exact.
- **Result.** Scope: mean over 28,800 cells per axis (4 prompts x 20 steps x 30 layers x 12 heads); each cell's
  pair is the dominant pair of that axis, over all tokens.
  - Dominant-pair MRL before RoPE, Q / K: t 0.895 / 0.850, h 0.927 / 0.907, w 0.911 / 0.892.
  - Same pairs after RoPE: t 0.533 / 0.482, h 0.356 / 0.326, w 0.528 / 0.500.
  - Logit reconstruction from the full 128-dim centers: per-query Pearson over the query's whole axis line,
    averaged over the 10,800 queries, then over cells: t 0.569, h 0.728, w 0.612.
  - Frequency thirds, mean band MRL before RoPE (Q): high 0.72 / 0.86 / 0.85 for t / h / w, middle and low 0.51-0.57.
- **Conclusion.** Concentration is real under real prompts and sits mostly in the high-frequency pairs. Centers
  predict logits moderately; height best.
- **Evidence.** [reports/FULL_SWEEP_REPORT.md](reports/FULL_SWEEP_REPORT.md), [plans/FULL_SWEEP_PLAN.md](plans/FULL_SWEEP_PLAN.md),
  [handoff.md](handoff.md) §4-6. The captures, atlas and PDFs are outside git (PROVENANCE.md).
  Code: `scripts/full_sweep.py`, `full_sweep_metrics.py`, `summarize_full_sweep.py`.

### 1.4 How the MRL pattern moves across steps, heads and layers (to 8 November)

Three analyses that must not be mixed ([handoff.md](handoff.md) §5):

| Analysis | Compared | Scope | Result |
|---|---|---|---|
| A | the 30 x 12 layer/head map of band MRL between two steps | band mean per cell, then mean over 4 prompts; Pearson over 360 cells | low-band Q, step 1 against 20: r 0.13-0.23. Median neighbouring-step r 0.996-0.998 |
| B | the 7-8 pair MRLs of one band between two steps, one prompt/layer/head fixed | Pearson over pairs; median over 1,440 trajectories | step 1 against 20: 0.16-0.60. Neighbouring steps 0.994-0.998 |
| C | the same pair profile between adjacent layers | median over 29 transitions, then over 960 trajectories | high band t 0.55, h 0.23, w 0.04-0.08; low band about 0 |

- **Correction kept.** "Neighbouring steps stay similar" was too broad. The first transition is different: for
  low-band Q on the height axis the median over 1,440 trajectories is 0.696 for steps 1 to 2 and 0.998 for 10 to 11.

### 1.5 Mean replacement in generation (9 November)

- **Question.** If Q/K concentrate, can the selected pairs be replaced by their token mean during generation?
- **Ran.** Three arms on the benchmark protocol (300 videos). At the QK-norm output of every layer, head, step and
  branch, Q and K of the chosen pairs are replaced by the mean over the 10,800 current tokens of that forward.
- **Result (100p).**

  | Dimension | Teacher | All 64 pairs | High third |
  |---|---:|---:|---:|
  | Aesthetic quality | 0.5886 | 0.3170 | 0.2670 |
  | Imaging quality | 0.6607 | 0.4081 | 0.4448 |
  | Text-video consistency | 0.2326 | 0.0302 | 0.0427 |

- **Audit.** Scope: conditional branch, 8 prompts, steps 1/10/20, mean over the band's pairs, 12 heads, 30 layers.
  The high pairs have MRL 0.72-0.87 yet lose 29-49% of their squared norm under mean replacement.
- **Conclusion.** High MRL does not make a pair replaceable. Direct replacement destroys the video.
- **Evidence.** [handoff.md](handoff.md) §11, [plans/CENTER_BENCHMARK_PLAN.md](plans/CENTER_BENCHMARK_PLAN.md),
  `configs/center_benchmark_wan.json`. Code: `scripts/center_replacement.py`, `run_center_benchmark.py`,
  `evaluate_center_benchmark.py`.

### 1.6 Audit against the official TriAttention code (9 November)

- **Finding.** Our RoPE and replacement are implemented correctly (bit-exact replay of prompt v000 through all 20
  steps). The official method is different in kind: means only rank the keys, and attention runs on the original
  retained K/V. Its video configs use a causal generator with 3-frame chunks and 4 steps.
- **Evidence.** [handoff.md](handoff.md) §12. Code: `scripts/audit_center_trajectory.py`.

### 1.7 TriAttention-style key pruning on base Wan (9 November)

- **Ran.** Center-guided ranking with original K/V kept, four query blocks of three latent frames, current block
  and first frame protected, 50% and 75% of keys retained per head. Q centers calibrated on p00-p03 (864,000 tokens
  per branch and layer). Same 100 prompts and seeds.
- **Result (100p).** Aesthetics 0.589 teacher, 0.578 at 75%, 0.532 at 50%. At 75% the aesthetics and text intervals
  include zero (-0.010 [-0.028, +0.007]); imaging is below (-0.040 [-0.065, -0.017]). At 50% all six continuous
  dimensions are below.
- **Not established.** A matched random-pruning control was never run, so the value of the ranking is unknown. The
  Python prototype is slower than the teacher (22.4 s against 15.4 s per video at 75%).
- **Evidence.** [handoff.md](handoff.md) §13-14, `configs/triattention_pruning_wan_queryblocks.json`.
  Code: `scripts/triattention_wan_queryblock_pruning.py`, `run_triattention_queryblock_benchmark.py`.
  `out/triattention-pruning-wan-20261109` (first adaptation) is superseded.

### 1.8 Performance profiling of the pruning prototype

Started and stopped at the owner's request. `scripts/profile_wan_pruning.py` exists; no result.

**Phase 1 outcome.** The observation holds. Using it directly (replace by the current mean) fails, and pruning with
original K/V gives a modest trade-off with no speed-up. The next phase asks whether the model can be trained to
live with constants.

---

## Phase 2. Learned mean-vector distillation (13 to 30 November, one screen on 7 December)

The student: after the QK-norm and before RoPE, selected pairs of Q and K are replaced by learned constants
`mu[layer, step, branch, head]`, and the transformer is fine-tuned against the teacher's velocity. Plan:
[plans/DISTILL_PLAN.md](plans/DISTILL_PLAN.md). Report with every table: [reports/DISTILL_REPORT.md](reports/DISTILL_REPORT.md).
Result folders: [`distill-results/`](../distill-results/README.md).

### 2.0 Data and references (13-15 November)

- 3,641 OpenVid prompts; teacher trajectories for them (137 GB on the lab host); 64 calibration and 32 validation
  prompts, disjoint from the 100 benchmark prompts. 15.8 GPU-hours.
- References (val, 32 prompts): bf16 against fp32 noise floor 0.0027; training-free fixed high third with
  calibrated means 0.350.
- Evidence: `distill-results/reference.json`, `stage0-timing.json`, `calibration-spread.json`.

### 2.1 Fixed high third: three stages and three controls (14-17 November)

Layer 0 and step 1 exempt in this study.

| Arm | What | Aesthetics (100p) | Folder |
|---|---|---:|---|
| static | calibrated means, no training | 0.271 | `static-paired` |
| stage 1 | means only, 2,000 updates | 0.271 | `s1-paired` |
| stage 3 | full fine-tune 5,000 updates, then on-policy | 0.518 | `student-paired` |
| dense control | same recipe, nothing replaced | 0.578 | `dense-paired` |
| narrow control | pairs zeroed before the norm at every step, 5,000 updates | 0.310 | `narrow-paired` |
| teacher | | 0.589 | |

- Stage 2 val after 5,000 updates: 0.0276 (32 prompts). Stage 3 added nothing measurable.
- Stage 1 cut the layer-local attention error by 22% with no effect on the video. Not a quality gain.
- **Conclusion.** The fixed-high student stays 0.071 below the teacher in aesthetics ([-0.087, -0.054]) while the
  dense control does not: the deficit comes from the replacement, not from fine-tuning.
- The narrow control differs from the student in mode, norm statistics and step coverage; it is not a matched pair.

### 2.2 Choosing the pairs per cell (16 November)

- **Idea.** Rank pairs inside each cell by damage = replacement error x partner energy, pooled over the 64
  calibration prompts, and replace the 22 lowest. `shared`: one set for Q and K. `separate`: one set per side.
- **Result, training-free (val, 32 prompts x 20 states).** fixed high / mean 0.283; shared / mean 0.032; shared /
  zeros 0.037; separate 0.037 / 0.051.
- The selected sets keep 41% of the high third. Cross-prompt Jaccard of the sets 0.76.
- Training-free videos (30 prompts): aesthetics shared22 0.539, shared32 0.398, teacher 0.581. A 30-prompt table
  cannot resolve differences under about 0.02.
- A 500-update attempt at learning rate 3e-5 made shared22 worse. That is a result about the recipe.
- **Conclusion.** Selection by contribution to the logit beats selection by frequency by an order of magnitude
  before any training.
- Evidence: `distill-results/selection`, `static-shared30`, `fast-shared22`. Brief: `briefs/DISTILL_SELECTION_PROMPT.md`.

### 2.3 shared22 with a tuned recipe (16-17 November)

- **Ran.** 2,500 updates, learning rate 1e-5 (means 2e-4), warm-up 250, 4 samples per update. 10.1 GPU-hours.
- **Result.** Val 0.0301 to 0.0207 (8 prompts, live weights). 100p: aesthetics 0.5835, imaging 0.6789, text 0.2340.
  No dimension has an interval below zero against the teacher.
- **Conclusion.** First student at teacher level. Superseded as the reference by 2.9.
- Evidence: `distill-results/shared22/full100`.

### 2.4 Zeros instead of means (17 November)

- **Ran.** The same masks and recipe with zeros after the norm. 11.1 GPU-hours.
- **Result.** Val 0.0205 against 0.0207. 100p aesthetics 0.5778, against the means student -0.006 [-0.016, +0.005].
- **Conclusion.** On these pairs the learned constants are not needed. What matters is which pairs are replaced.
- Evidence: `distill-results/shared22-delete`.

### 2.5 Removing the pairs before the norm (17-18 November)

- Training-free val: 0.113 before the norm against 0.037 after it (the norm rescales the remaining coordinates).
- Pooled masks (one set per layer and head, the same at every step): 0.0373 training-free, the same as per-cell.
- C1, shared22 masks removed before the norm, 2,500 updates: 100p aesthetics 0.5769, imaging 0.6789.
- C2, pooled removal before the norm, was killed twice and never benchmarked. It is not a result.
- Evidence: `distill-results/removal`. Brief: `briefs/DISTILL_REMOVAL_PROMPT.md`.

### 2.6 Fine-tune, then swap means and zeros (18 November)

Inference-only swaps on trained students (100p, difference against the unswapped student):

| Student | Swap | Aesthetics | Other |
|---|---|---:|---|
| shared22 means | to zeros | -0.005 [-0.016, +0.007] | subject consistency -0.008 [-0.012, -0.005] |
| shared22 zeros | to means | -0.014 | imaging -0.015 |
| fixed high means | to zeros | 0.518 to 0.355 | imaging -0.284; val 0.028 to 0.287 |

- **Conclusion.** A student relies on what it was trained with. On the fixed high third the reliance is total.
- Evidence: `distill-results/swap`. Brief: `briefs/DISTILL_SWAP_PROMPT.md`.

### 2.7 Side note: the benchmark protocol saturates (19 November)

One prompt (v000): 20 steps with an empty negative prompt look more saturated than 50 steps with the official
negative prompt. All arms share the protocol, so paired comparisons stand; absolute scores are below the official
recipe. Evidence: `distill-results/v000-saturation`.

### 2.8 Content/position split with NoPE (19-20 November)

- **Idea.** 42 lowest-damage pairs become means; the 22 highest-damage pairs keep their content but get no rotary
  embedding. Position would then live only in the constants. Layer 0 and step 1 exempt.
- **Ran.** 5,000 updates, 28.5 GPU-hours including two replays after kills.
- **Result.** Val 0.44 to 0.054 (8 prompts). 100p aesthetics 0.2995, text 0.104, 4 dynamic videos of 100.
- Zeroing its means: imaging -0.121, text -0.047, aesthetics +0.031. Not a clean position-blind test, because layer
  0 and step 1 kept RoPE. The clean test is 2.10.
- The calibrated means already encode a locality prior (peaks at zero offset, up to about 2.5 logits in layers
  15-25). Training moved the selected coordinates by about 6% relative L2.
- **Conclusion.** A position bias made of constants cannot stand in for content-dependent positional matching.
- Evidence: `distill-results/nope`. Brief: `briefs/DISTILL_NOPE_PROMPT.md`. Code: `NoPEProcessor`,
  `scripts/diagnose_nope_bias.py`.

### 2.9 shared22 with nothing exempt (20-21 November)

- **Ran.** shared22 means on all 30 layers and all 20 steps, 2,500 updates, about 16 GPU-hours including two
  resumes.
- **Result.** Val 0.032 to 0.020 (8 prompts). 100p: aesthetics 0.5872 (teacher 0.5886, difference -0.0014
  [-0.0135, +0.0110]), imaging 0.6717, text 0.2339. Six intervals contain zero; motion smoothness is slightly above
  (+0.0017 [+0.0003, +0.0033]).
- Zero swap at inference: aesthetics -0.008 [-0.019, +0.002], subject consistency -0.009.
- **Conclusion.** The exemptions are unnecessary. This is the reference student. The zeros-trained version of it
  was never run.
- Evidence: `distill-results/noexempt`. Brief: `briefs/DISTILL_NOEXEMPT_PROMPT.md`.

### 2.10 Widened head (20-21 November)

- **Idea.** Per head, Q and K become the full 128-dim constant under RoPE (a content-free position channel)
  concatenated with the 32 highest-damage pairs, unrotated (a content channel). Nothing exempt.
- **Ran.** 5,000 updates, 27.3 GPU-hours.
- **Result.** Val 0.147 to 0.032. 100p aesthetics 0.5323 (against shared22 -0.051 [-0.070, -0.032]), imaging 0.6603
  (level with the teacher), text -0.018 against the teacher.
- Zeroing the position channel: aesthetics 0.3394 (-0.193), imaging -0.314, text -0.172, val 0.031 to 0.390.
- **Conclusion.** The constants are the positional channel when no rotated content pair is left. The benign swaps of
  2.6 and 2.9 were benign because 42 rotated pairs still carried position.
- Evidence: `distill-results/wide`. Brief: `briefs/DISTILL_WIDE_PROMPT.md`. Code: `WideHeadProcessor`,
  `scripts/diagnose_wide_bias.py`.

### 2.11 shared32 with nothing exempt (21-22 November)

- **Ran.** The 32 lowest-damage pairs (half of each head), 2,500 updates, 12.8 GPU-hours. First study run by
  `scripts/center_study.py` from a spec.
- **Result.** 100p aesthetics 0.5692 (-0.019 [-0.033, -0.006] against the teacher), 21 dynamic videos against 33.
  Trained val 0.0240 means / 0.0279 zeros (32 prompts). Zero swap: aesthetics -0.037, imaging -0.042, text -0.015.
- **Dose-response of the zero swap after fine-tuning** (aesthetics, 100p): 22 pairs -0.008, 32 pairs -0.037, all
  64 with unrotated content -0.193.
- Evidence: `distill-results/shared32`, `configs/studies/shared32.json`.

### 2.12 Teacher on some steps, student on the others (25-26 November)

- **Question.** The students' velocity error is largest on steps 1-3 (shared32: 0.069 against 0.010-0.019 later;
  32 held-out prompts). Is that what costs the video?
- **Ran.** Inference only, shared32 EMA, benchmark protocol. Parity on two prompts is exact in both directions.
- **Result (100p).**

  | Arm | Aesthetics against teacher | Dynamic videos | Final-latent relative L2 / frame PSNR against the teacher's same-seed video |
  |---|---|---:|---|
  | shared32 on all steps | -0.019 [-0.033, -0.006] | 21 | 0.582 / 13.9 dB |
  | teacher on 1-3, student on 4-20 | -0.014 [-0.023, -0.004] | 30 | 0.292 / 19.2 dB |
  | student on 1-3, teacher on 4-20 | +0.004 [-0.009, +0.017] | 26 | 0.590 / 13.8 dB |

- **Conclusion.** The student's steps 1-3 cause the divergence from the teacher's video. The aesthetics deficit
  comes from its steps 4-20. A student trained only on steps 4-20 is not supported by this and was not tested.
- Evidence: `distill-results/hybrid-steps`. Brief: `briefs/DISTILL_PROFILE_PROMPT.md` part 2. Code: `StepHandover`
  in `scripts/generate_learned_center.py`.

### 2.13 Where one optimizer update goes (25-26 November)

- **Ran.** The no-exemption shared22 recipe on two RTX 5090 with FSDP2; 5 warm-up and 30 measured updates per arm;
  timers synchronized at every phase boundary. One sample is one prompt at one step with both CFG branches.
- **Result.** Median update 6.938 s. Shares (phase median over the sum of phase medians, two ranks averaged):
  teacher forward 18.4%, student forward 19.6%, recomputation for gradient checkpointing 19.1%, rest of backward
  39.9%, optimizer 2.1%, EMA 0.3%.
- Sharding adds 0.264 s per update (3.8%): the difference to a one-GPU arm without FSDP.
- One teacher forward (shares only, median of 20 forwards): self-attention kernel 34.2%, other self-attention 17.2%,
  FFN 27.8%, cross-attention 6.8%.
- **Conclusion.** No single overhead dominates; the update is forward and backward compute. The feared FSDP cost is
  small.
- **Do not quote.** The "18.6% avoid sharding" bound double counts. The seconds of the forward anatomy are
  unreliable; use its shares.
- Evidence: `distill-results/profile`. Code: `scripts/update_profile.py`, `--profile` in the trainer.

### 2.14 Which criterion: replacement error alone, or with partner energy (27-30 November)

- **Question.** Damage multiplies the replacement error by the partner's energy, which favours low-energy pairs.
  Does error alone choose better? 16 pairs each, nothing exempt, 2,500 updates.
- **Selection.** error16 picks pairs with 0.51 of the all-pair mean energy (damage16: 0.30), 68% in the high third
  (about 45%).
- **Result.**

  | | error16 | damage16 |
  |---|---:|---:|
  | Training-free val (32 prompts) | 0.184 | 0.023 |
  | Aesthetics, trained means (100p) | 0.5768 | 0.5805 |
  | Imaging against teacher | +0.030 [+0.013, +0.046] | +0.007, interval contains zero |
  | Zero swap, val | 0.019 to 0.037 | 0.017 to 0.018 |
  | GPU-hours | 42.0 (four save stalls) | 15.3 |

- **Conclusion.** After fine-tuning both reach teacher level. error16 leans on its constants (the zero swap doubles
  its error); damage16 does not. `errnorm16` was specified and not run.
- Evidence: `distill-results/error16`, `damage16`, `configs/studies/`.

### 2.15 Three-role selections, training-free screen only (7 December)

- **Question (asked by the owner on 7 December).** Can one selection per cell combine the three lines: remove the
  pairs that carry almost no attention score (phase 3), leave the low-frequency third unrotated (2.8), and replace
  the lowest-damage pairs that remain by means, with counts free to vary by layer and head?
- **Selection.** Three policies in order, all `shared` (one set for Q and K), pooled over the 64 calibration prompts,
  nothing exempt:
  1. `zero`: every pair whose `attn_own_share` is at most 1e-4. `attn_own_share` is the teacher's own row-centred
     score variance of the pair over the variance of the whole logit row, every query against every key, averaged
     over the 64 prompts (`combined-c/score_share.py`, from the phase-3 records).
  2. `content_nope`: the low third of each axis (t 14-21, h 36-42, w 57-63), minus pairs already zeroed.
  3. `mean`: every remaining pair whose `damage_rel` (damage over the cell's total pair energy product) is at most
     the threshold 0.0003, 0.001 or 0.003.
- **Pairs per cell** (mean over the 14,400 cells of layer x step x branch x head, from `selection-report.json`):
  zero 6.96, unrotated 18.76 at every threshold; means 0.89, 4.28 and 10.75; rotated content pairs left 37.4, 34.0
  and 27.5. The zeroed pairs sit mostly in layers 0-2, 5, 20-21 and 27-29 (about 17-40 per cell there, under 2 in
  most middle layers).
- **Result, training-free (val, 32 held-out prompts x 20 teacher entering states, static calibration means).**
  Guided error 0.026, 0.032 and 0.047 for the three thresholds. Same measure as 2.2, where training-free shared22
  (22 means, nothing unrotated or zeroed) was 0.032. Per branch, conditional 0.0041, 0.0056 and 0.0128.
- **Not done.** No fine-tune, no video, no benchmark. Whether the unrotated third repeats the NoPE failure of 2.8
  after training is unknown.
- **Record.** Code commits `db92a07`, `a333226`, `d751208`, `bd5f420` and results `0c624b3`, made on the lab host
  under the owner's git identity with no research-session trailer; no research session reviewed them. Evidence:
  `distill-results/combined-c` (no README: `build_sel.sh`, `screen_c.sh`, the spec files, `sel-*/selection-report.json`
  and `screen-*/complete.json` are the record).

### 2.16 Every benchmark arm against the teacher

Recomputed from `distill-results/**/summary.json`. Scope: 100p; "below" and "above" list the dimensions whose paired
95% interval against the teacher excludes zero. Teacher: aesthetics 0.5886, imaging 0.6607, text 0.2326, 33 dynamic.

| Arm | Folder | Aesthetics | Imaging | Text | Dynamic | Below teacher | Above teacher |
|---|---|---:|---:|---:|---:|---|---|
| fixed high, static | `static-paired` | 0.2714 | 0.4861 | 0.0264 | 0 | aesthetics, imaging, text, dynamic | consistency, smoothness |
| fixed high, stage 1 | `s1-paired` | 0.2714 | 0.4846 | 0.0233 | 0 | aesthetics, imaging, text, dynamic | consistency, smoothness |
| fixed high, stage 3 | `student-paired` | 0.5179 | 0.6527 | 0.2197 | 21 | aesthetics, text, dynamic | |
| fixed high, stage 3, zero swap | `swap/full100/fh_zeros` | 0.3546 | 0.3683 | 0.0507 | 37 | aesthetics, imaging, text, consistency | |
| dense control | `dense-paired` | 0.5781 | 0.6700 | 0.2344 | 25 | dynamic | |
| narrow control | `narrow-paired` | 0.3095 | 0.5404 | 0.1026 | 6 | all but smoothness | |
| shared22 (layer 0, step 1 exempt) | `shared22/full100` | 0.5835 | 0.6789 | 0.2340 | 28 | | imaging, smoothness |
| shared22, zero swap | `swap/full100` | 0.5789 | 0.6695 | 0.2336 | 32 | | |
| shared22 trained with zeros | `shared22-delete/full100` | 0.5778 | 0.6802 | 0.2346 | 27 | | imaging, smoothness |
| zeros student, means put back | `swap/full100` | 0.5634 | 0.6650 | 0.2278 | 20 | aesthetics, dynamic | smoothness |
| shared22 removed before the norm | `removal/narrow-shared22/full100` | 0.5769 | 0.6789 | 0.2312 | 30 | aesthetics (upper bound -0.0000) | imaging |
| NoPE split42 | `nope/full100/split42` | 0.2995 | 0.5392 | 0.1041 | 4 | all but smoothness | |
| NoPE split42, zero swap | `nope/full100/split42_zeros` | 0.3303 | 0.4185 | 0.0567 | 36 | all but dynamic | |
| **shared22, nothing exempt** | `noexempt/full100/s22_all_means` | 0.5872 | 0.6717 | 0.2339 | 27 | | smoothness |
| shared22, nothing exempt, zero swap | `noexempt/full100/s22_all_zeros` | 0.5790 | 0.6646 | 0.2368 | 39 | subject, background | |
| widened head | `wide/full100/wide32` | 0.5323 | 0.6603 | 0.2147 | 20 | aesthetics, text, dynamic, background | smoothness |
| widened head, zero swap | `wide/full100/wide32_zeros` | 0.3394 | 0.3463 | 0.0426 | 51 | aesthetics, imaging, text, consistency | dynamic |
| shared32 | `shared32/full100/s32_means` | 0.5692 | 0.6769 | 0.2314 | 21 | aesthetics, dynamic | smoothness |
| shared32, zero swap | `shared32/full100/s32_zeros` | 0.5323 | 0.6354 | 0.2169 | 26 | aesthetics, imaging, text, consistency | |
| teacher 1-3, shared32 4-20 | `hybrid-steps/s32_teacher3` | 0.5751 | 0.6586 | 0.2281 | 30 | aesthetics, text, subject | |
| shared32 1-3, teacher 4-20 | `hybrid-steps/s32_student3` | 0.5929 | 0.6808 | 0.2355 | 26 | | imaging, smoothness |
| error16 | `error16/full100/error16_means` | 0.5768 | 0.6902 | 0.2318 | 29 | | imaging |
| error16, zero swap | `error16/full100/error16_zeros` | 0.5938 | 0.6779 | 0.2244 | 33 | text | imaging |
| damage16 | `damage16/full100/damage16_means` | 0.5805 | 0.6678 | 0.2342 | 28 | | |
| damage16, zero swap | `damage16/full100/damage16_zeros` | 0.5828 | 0.6715 | 0.2380 | 35 | | |

"Consistency" is subject and background consistency. Intervals are pointwise, with no correction over the seven
dimensions.

### Phase 2 conclusion

- Replacing a third of each head's rotary pairs by constants works when the pairs are chosen by their contribution
  to the logit (damage), not by frequency. The fixed high third stays 0.07 below the teacher after 5,000 updates;
  the 22 selected pairs reach teacher level after 2,500, with nothing exempt.
- On those pairs the constants are inert. Zeros trained the same way are equal, and the constants barely move in
  training.
- Reliance on the constants grows with the number of replaced pairs (22, 32, 64) and with their energy (error16
  against damage16). It is total when no rotated content pair remains.
- A pure position bias cannot replace content-dependent positional matching: the NoPE split fails and the widened
  head costs 0.05 aesthetics.
- The model to keep is shared22 with zeros after the QK-norm on all layers and steps. That exact arm (trained with
  zeros, nothing exempt) was not run.

**Open.** The zeros-trained no-exemption arm; a second seed; the official sampling recipe; any inference kernel or
speed measurement; step-invariant removal that would let weight rows be dropped (C2); the three-role selections
beyond their screen; `errnorm16`.

---

## Phase 3. Which pairs carry the attention score? (18 to 25 November)

The post-RoPE logit of a head is exactly the sum of 64 pair scores. This phase measures them in the teacher and in
the students. Summary document: [reports/SCORE_ATTRIBUTION_HANDOFF.md](reports/SCORE_ATTRIBUTION_HANDOFF.md)
(studies A-D); [handoff.md](handoff.md) §17 for the rest. Owner's rules for this phase: never a mean over cells
(quantiles and counts only), and every number states its scope. The letters follow the branch's own list; E was
the writing of the summary document.

### 3.A Attribution over the whole teacher (18 November)

- **Ran.** 64 calibration prompts (921,600 cells) and 32 held-out prompts (460,800 cells): every layer, step,
  branch and head, every token as query and key. 3.83 GPU-hours. All six module-output checks bit-exact.
- **Result (calibration; quantiles over cells of the row-centred share `adv_share`).**
  - Highest median share: pair h26 0.043, w47 0.032, t2 0.0095. 95th percentile: t0 0.37, h22 0.24, w43 0.22.
  - The median cell needs 5 pairs for 50% and 30 pairs for 90% of its own variance.
  - Positional layers (0-2, 5, 20, 21, 27-29): 6-13 pairs for 90%; a token-mean model correlates 0.84-0.98.
    Diffuse layers (6, 10, 13-16, 18, 22-25): 37-44 pairs; 0.46-0.59.
- Evidence: `distill-results/score-attribution`, `-val`. Code: `scripts/pair_score_attribution.py`,
  `collect_pair_score_attribution.py`, `analyze_pair_score_attribution.py`.

### 3.B Across denoising steps (22 November)

- **Result.** One head's 64 shares at two steps, Pearson across pairs, median over 46,080 trajectories (64 prompts
  x 30 layers x 2 branches x 12 heads): steps 1-2 0.919, 5-6 0.998, 10-11 0.999, 19-20 0.996; 1-10 0.696, 10-20
  0.929, 1-20 0.539.
- **Conclusion.** Steps 1-3 are a separate regime, as in 1.4 and 2.12.
- **Correction kept.** 0.74 for step 1 against 20 was a step-level number first reported as per head. Per head it is
  0.54.
- Evidence: `STEP-SIMILARITY.md` in both folders.

### 3.C Share of the selected sets in the teacher (22 November)

- **Result (median cell and 5%-95% over 921,600 calibration cells).** `adv_share`: shared22 0.10 (0.003-0.23),
  shared32 0.20 (0.006-0.39), fixed high 0.62 (0.14-0.99). Logit variance removed by deleting the set: 0.035,
  0.083, 0.56.
- Evidence: `SELECTION-SHARES-shared32.md`.

### 3.D Inside the trained students (22 November)

- **Ran.** Students replayed on teacher entering states, 16 held-out prompts. 1.88 GPU-hours.
- **Result (median `adv_share` of the replaced pairs, teacher to student).** shared22 0.105 to 0.014, shared32 0.199
  to 0.027, fixed high 0.600 to 0.558.
- **Conclusion.** The damage-selected students learned to route score away from the replaced pairs. The fixed-high
  student could not.
- **Retracted.** The `attn_score_share` numbers of this study (10.3% to 3.1% and so on). Positive and negative
  scores cancel inside that measure, and it includes the per-query constant that softmax ignores.
- Students were measured on teacher latents, not on their own trajectories.
- Evidence: `distill-results/score-attribution-students`.

### 3.F Single cells (23 November)

- **Why.** The owner found quantiles over cells too general and pointed out that signed scores cancel.
- **Ran.** Twelve cells: prompts d0000 and d0006, conditional branch, head 1, at (layer, step) (0,1), (0,10),
  (0,20), (15,1), (29,1), (29,20). Positive and negative scores are summed separately.
- **Result.** Share of the absolute attention-weighted centred score held by the 43 low-frequency pairs (t6-t21,
  h29-h42, w51-w63), d0000 / d0006:

  | Layer, step | 0, 1 | 0, 10 | 0, 20 | 15, 1 | 29, 1 | 29, 20 |
  |---|---:|---:|---:|---:|---:|---:|
  | Low-frequency pairs | 1.6% / 1.6% | 0.8% / 0.8% | 0.5% / 0.6% | 70.3% / 67.2% | 41.6% / 38.3% | 32.6% / 32.9% |

  The fixed high third holds 97.6-99.2% at layer 0, 30-33% at layer 15, 61-69% at layer 29.
- **Conclusion.** This head is purely positional at layer 0 at every step tested. At layer 15 the low-frequency
  pairs dominate. "Low-frequency pairs are not important" is true only at layer 0 of head 1.
- Evidence: `distill-results/score-attribution-cell`. Code: `scripts/cell_pair_scores.py`,
  `plot_cell_pair_scores.py`, `compare_cell_pair_scores.py`.

### 3.G Text or noise seed? (25 November)

- **Ran.** Layer 15, step 1, conditional branch, head 1; the texts and initial noises of d0000 and d0006 crossed.
- **Result.** Whole-cell centred share profile, Pearson across the 64 pairs: same text with different noise 0.990
  and 0.996; same noise with different text 0.83 and 0.87; both different 0.86 and 0.85.
- Evidence: `distill-results/score-attribution-seed/SEED-VS-PROMPT.md`. Code: `scripts/cross_text_noise.py`,
  `seed_vs_prompt.py`.

### 3.H One query against all keys (25 November)

- **Ran.** The centre query only, absolute raw score per pair, the same four cells.
- **Result.** Share-profile correlation across the 64 pairs: same noise with different text 0.52 and 0.67; same
  text with different noise 0.26 and 0.48; both different 0.27 and 0.24.
- **Conclusion.** This qualifies 3.G. "The shares follow the text" holds only after pooling 10,800 queries. For one
  token the noise matters at least as much.
- Evidence: `distill-results/score-attribution-seed/one-query`. Code: `scripts/one_query_pair_scores.py`.

### 3.I Per-query attention change (25 November, discussion only)

Exploratory numbers from an inline script that was never committed; 1-2 query tokens per cell, prompt d0000, head 1.

- Removing one pair changes a query's attention by a KL of about half the attention-weighted variance of that pair's
  score over the keys.
- Centre query, nats: at layer 0 step 1, removing shared22 costs 0.0002 and removing the fixed high third 2.72
  (mean-replacing it 0.065). At layer 15 step 1, removing shared22 costs 0.157, fixed high 0.139, the 43
  low-frequency pairs 2.95.
- 42 of the 64 pairs rotate less than 1 radian over the whole grid. For them RoPE is nearly inactive, and a mean
  replacement is a constant that softmax ignores.
- The owner had not decided whether to turn this into a script.

### Phase 3 conclusion

- Which pairs matter depends on the layer. Layer 0 is carried by about 16-18 high-frequency pairs with stable
  patterns. Middle layers are carried mostly by low-frequency pairs whose scores follow the token content.
- Removing a pair and mean-replacing it are different questions. The fixed high third at layer 0 cannot be removed
  but can be mean-replaced. In middle layers the means carry nothing.
- Shares are a relative scale. Softmax reacts to absolute nats, so a share is not a removal criterion.
- The damage score picks harmless pairs at layer 0 but not at layer 15, for the queries tested.

**Open.** A committed per-query, per-set attention-change criterion over many queries, heads and cells; whether it
selects better than damage; text against noise beyond step 1; students on their own trajectories; a few cells in
layers 28-29 with extreme logit row variance, never investigated.

---

## Phase 4. Rank scan of weights and activations (2 December)

Can K/V be stored in a low-rank latent? Everything here is the conditional branch on CPU in fp32, seed 0. Nothing is
averaged: each number is one matrix (all 10,800 tokens of one forward as rows, token mean removed) or one head;
summaries are ranges or counts. Report: [`out/rank-scan/README.md`](../out/rank-scan/README.md). Plan for a GPU
host, not run: [plans/RANK_SCAN_PLAN.md](plans/RANK_SCAN_PLAN.md).

The CPU trajectories use the CPU noise generator, so they are not the latents of the bf16 archive of 1.3.

### 4.A Weights

- **Ran.** Singular spectra of every `to_q`, `to_k`, `to_v`, `to_out` of all 30 layers, with the RMSNorm gain.
- **Result.** `r90` = directions for 90% of the energy.
  - Per layer, stacked `[W_k ; W_v]` (3072 x 1536): r90 699-915, r99 1259-1390.
  - Per head, `W_k` (128 x 1536): r90 16-102; 3 of 360 heads at or below 64.
  - Per-head QK product: 101 of 360 heads with r90 at or below 64; 12 heads at or below 8.
  - Pairs whose two rows are near-parallel are roughly 12-90 times more common in the high third.
- **Conclusion.** Single matrices are high-rank. The QK product and the high-frequency band are the exceptions.

### 4.B Activations

- **Ran.** Prompt p03 at steps 1, 5, 10, 15, 20 and p00 at steps 1, 10, 20, all 30 layers. Capture verified by
  recomputing each head's attention output (error 0.0 at layers 0, 15, 29 of all eight prompt-steps).
- **Result (p03).** A layer's joint pre-RoPE `[K ; V]` (3072 wide): the largest layer needs r90 177-213 across the
  five steps. Heads with V r90 at or below 64 of 128: 266, 147, 137, 132, 136 of 360. K before RoPE: 348-359.
- After RoPE, the same high-frequency pair taken across the 12 heads of a layer (24 columns) needs at most 4
  directions for 90% in 78-152 cells per axis, depending on the step; middle and low thirds: 0 cells at steps 1-10.
- **Conclusion.** Activations are far lower-rank than weights in energy terms. The post-RoPE collapse is the rotated
  token mean of the high-frequency pairs: a position-only component.

### 4.C Does a low-rank K/V latent keep the attention output?

- **Ran.** Rank-r PCA latent of joint `[K ; V]`; relative error of the real attention output, per head, every query
  against every key. Ranges are over the 12 heads of one layer.
- **Result (layer 15, rank 1024 of 3072).** In-sample 0.011-0.029. Other step of the same prompt (5 to 10)
  0.067-0.121. Held-out prompt (p03 to p00, step 10) 0.148-0.249; at rank 512, 0.346-0.572. V is the part that does
  not transfer (0.142-0.239 for V alone against 0.038-0.083 for K alone).
- **Conclusion.** Energy rank is not approximation quality. Plain PCA latents fail every held-out test. Not tested:
  latents fitted to the output or trained.

### 4.D Position-only logits

- **Result.** Relative output error when a head's logits are replaced by the position-only term of its centers.
  Layer 15: 0.53-0.90 on either prompt, close to uniform attention. Heads with a rank 1-3 QK weight form: layer 0
  H1/H4/H5/H11 0.036-0.065 at steps 10 and 20 of p00; layer 29 H9 0.001-0.033.
- Centers transfer between prompts for these heads (error changes by at most 0.008 at step 10).

### 4.E Fixed-offset heads

- **Result.** Layer 28 H8 copies the token above, H11 the token below, layer 29 H9 the same site one frame earlier.
  Replacing the head by a gather of V at that offset changes its output by at most 0.0003 at steps 10 and 20 of p00
  (0.034 at step 1) and 0.0001 at step 10 of p03, for the queries that have the neighbour.
- Softer single-neighbour heads exist in layers 27-29. Layer 0's low-rank heads are local blurs, not gathers.
- **Scope.** Probed layers only: 0-3, 15, 26-29. "Three exact heads" is not a census of the network.

### Phase 4 conclusion

Plain low-rank conversion of K/V is closed without training. A handful of edge-layer heads are content-free shift
operators; there are too few for a speed-up. Every test is one layer's attention output with everything else exact:
no generation, no video metric.

**Open.** A census of positional heads over all layers and prompts; Q/K spectra from the real archive
(`scripts/rank_activations.py`, tested only on a synthetic file); a GPU bf16 capture; fitted or trained latents.
`out/rank-scan/RELATED-WORK.md` was collected by a search agent and never re-checked: leads, not facts.

---

## Across the phases

1. **Concentration is real but is not what makes a pair dispensable.** High-frequency pairs concentrate most (1.3)
   and carry most of the score (3.C), and they are the worst set to replace (1.5, 2.1).
2. **The pairs that can go are the ones that contribute little to the logit.** Selected by damage, a third of each
   head's pairs can be constant or zero at teacher-level quality after a short fine-tune (2.9).
3. **Position must stay attached to content.** Every design that moved position into content-free constants lost
   quality (2.8, 2.10).
4. **The first denoising steps are their own regime** in geometry (1.4), score shares (3.B) and student error
   (2.12).
5. **Low rank in energy is not low rank in function** (4.C).
6. **No inference speed-up exists yet.** Every efficiency claim in this repository is a design intent.

## Statements that were corrected and must not come back

| Statement | Status |
|---|---|
| The 31 October Wan trajectory is the conditional branch | It was the unconditional pass (1.2) |
| Neighbouring denoising steps stay highly similar | Not for the first transition (1.4) |
| Stage 1 reduces attention error by 22% | Layer-local, no effect on the video (2.1) |
| The NoPE zero swap tests position-blind attention | Layer 0 and step 1 kept RoPE; the widened head is the clean test (2.8, 2.10) |
| Means-norm drift numbers | They include exempt cells and unused coordinates. Use the selected-coordinate relative L2 (about 6% NoPE, 2.3% wide) |
| `attn_score_share` percentages | Retracted measure (3.D) |
| Step 1 against step 20 share similarity is 0.74 | Per head it is 0.54 (3.B) |
| The share of each pair follows the text | Only after pooling all queries (3.G, 3.H) |
| Low-frequency pairs are not important | Only at layer 0 of head 1 (3.F) |
| Avoiding sharding could save 18.6% of an update | Double counted; measured 3.8% (2.13) |
| High-frequency near-parallel pairs are 12-40 times more common | 12-90 times (4.A) |
| Old records say "22 high pairs" for delete and narrow arms | Hard-coded scope string; use the mask audits |
