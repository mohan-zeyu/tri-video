# Scripts

Every script, grouped by line of work. The designed interfaces are described in
[`docs/INTERFACES.md`](../docs/INTERFACES.md); the studies that used them are in
[`docs/RESEARCH_LOG.md`](../docs/RESEARCH_LOG.md).

Run from the repository root: `python scripts/<name>.py --help`. Scripts import each other by module name, so they
must stay in this one folder.

Status column:

- **core**: a designed interface that later work builds on.
- **study**: the driver or report of one study. Kept as the record of how its numbers were produced; paths and
  arm names may be fixed in the code.
- **helper**: one-off delivery, download or report tooling.
- **test**: CPU test.

## Learned mean-vector distillation (phase 2)

| Script | Status | Purpose |
|---|---|---|
| `learned_center.py` | core | `LearnedCenter`: masks, constants, modes, bypass rules, NoPE and widened-head processors |
| `pair_selection.py` | core | selection policies, presets, spec hash |
| `select_pairs.py` | core | CLI over the policies: writes `selection.pt`, calibration, static centers, report |
| `collect_pair_statistics.py` | core | per-pair Q/K statistics of the teacher on calibration prompts |
| `screen_selections.py` | core | training-free velocity-error screen of selections or of a trained student |
| `train_learned_center.py` | core | stages 1-3, FSDP2, EMA, resumable; `--profile` mode |
| `generate_learned_center.py` | core | one evaluation arm on the 100 prompts; `--teacher-steps` with `StepHandover` |
| `center_study.py` | core | whole study from `configs/studies/<name>.json`, budget-enforced |
| `build_distill_prompts.py` | core | builds `configs/distill_prompts.json` (3,641 prompts; calibration and validation splits) |
| `dump_teacher_trajectories.py` | core | teacher trajectories and stage-0 calibration means |
| `measure_distill_references.py` | core | noise floor and training-free reference on the validation states |
| `compare_distill_arms.py` | core | paired bootstrap between benchmark arms |
| `measure_distill_agreement.py` | core | latent L2 and frame PSNR against the teacher's same-seed video |
| `diagnose_nope_bias.py`, `diagnose_wide_bias.py` | study | position-bias tables of the NoPE split and the widened head |
| `hybrid_steps.py`, `report_hybrid_steps.py` | study | teacher/student step hand-over benchmark and its tables |
| `update_profile.py` | core | `UpdateProfiler` used by the trainer's profile mode |
| `profile_forward_anatomy.py` | core | time of one teacher forward by module category |
| `profile_update.py`, `summarize_update_profile.py` | study | driver and statistics of the update profile (reference values fixed in code) |
| `capture_distill_rollouts.py`, `parallel_distill_rollouts.py` | helper | stage-3 rollout helpers, superseded by the trainer's own rollouts |
| `build_distill_progress.py` | helper | appended early stage tables to the distillation report |
| `test_learned_center.py`, `test_center_study.py`, `test_update_profile.py`, `test_hybrid_steps.py` | test | |

## Per-pair attention-score attribution (phase 3)

| Script | Status | Purpose |
|---|---|---|
| `pair_score_attribution.py` | core | `attribute(...)`: exact split of the logit into 64 pair scores |
| `collect_pair_score_attribution.py` | core | one record per prompt for the teacher, a student, or saved sweep captures |
| `analyze_pair_score_attribution.py` | core | quantile reports over cells, selection overlay, atlas figures |
| `selection_score_share.py` | core | share carried by a named pair set |
| `cell_pair_scores.py` | core | one cell: `capture` and `scores` with positive and negative scores apart |
| `plot_cell_pair_scores.py` | core | figures of one cell and the plotting helpers the other cell tools import |
| `compare_cell_pair_scores.py` | core | two cells pair by pair |
| `one_query_pair_scores.py` | core | one query against all keys, absolute raw score |
| `step_similarity_pair_score_attribution.py`, `plot_step_trajectories_pair_score_attribution.py` | study | shares across denoising steps |
| `cross_text_noise.py`, `seed_vs_prompt.py` | study | text x noise crossing at step 1 (labels fixed in code) |
| `test_pair_score_attribution.py`, `test_seed_vs_prompt.py` | test | |

## Rank scan (phase 4)

| Script | Status | Purpose |
|---|---|---|
| `rank_weights.py` | core | weight spectra at every granularity; shared constants and helpers |
| `rank_metrics.py` | core | `analyze_layer(...)`: activation spectra of one prompt, step and layer |
| `rank_capture.py` | core | capture with recomputation check. Only ever run on CPU in fp32 |
| `rank_report.py` | core | figures, cell values and tables |
| `rank_activations.py` | core, untested on real data | spectra from the full-sweep archive; tested on a synthetic file only |
| `rank_center_probe.py`, `rank_truncation_probe.py`, `rank_position_probe.py`, `rank_kernel_probe.py` | study | one-layer probes on saved raw tensors |

No unit tests exist for the rank scripts.

## Geometry and training-free interventions (phase 1)

| Script | Status | Purpose |
|---|---|---|
| `full_sweep.py`, `full_sweep_metrics.py` | core | conditional capture and exact token, pair and full-head metrics |
| `launch_full_sweep.py`, `render_full_sweep.py`, `summarize_full_sweep.py` | study | orchestration, figures, coverage and report of the complete sweep |
| `center_replacement.py` | core | `replace_with_center`; defines the fixed high third |
| `run_center_benchmark.py` | core | paired generation; defines the frozen benchmark layout |
| `prepare_center_vbench.py`, `evaluate_center_benchmark.py`, `summarize_center_benchmark.py` | core | VBench evaluator setup, scoring, paired aggregation |
| `check_center_replacement.py`, `audit_center_trajectory.py` | study | native-attention checks and the independent replay audit |
| `triattention_wan_queryblock_pruning.py`, `run_triattention_queryblock_benchmark.py` | study | the authoritative pruning adaptation and its benchmark |
| `calibrate_wan_triattention.py`, `prepare_queryblock_pruning_benchmark.py`, `check_wan_queryblock_pruning.py`, `summarize_triattention_pruning.py`, `build_triattention_pruning_report.py` | study | calibration, checks and report of the pruning study |
| `triattention_wan_pruning.py`, `run_triattention_benchmark.py`, `prepare_pruning_benchmark.py`, `check_wan_triattention_pruning.py` | study, superseded | first pruning adaptation; its results are excluded |
| `profile_wan_pruning.py` | study, unfinished | profiling of the pruning prototype, stopped before any result |
| `probe_video.py`, `pair_detail.py`, `analysis_series.py`, `pipeline_probe.py` | study | the initial three-model probe. `probe_video.py` has two known bugs that block re-runs; `pipeline_probe.py` captured the unconditional pass on Wan |
| `make_paper_figures.py`, `build_mrl_heatmaps.py`, `export_mrl_heatmaps.py`, `mrl_pattern_summary.py`, `build_full_sweep_pdf.py`, `build_center_benchmark_report.py`, `build_report.py`, `export_report_data.py`, `report_k.py`, `plots.py` | helper | report and figure builders |
| `serve_full_sweep.py`, `start_private_atlas.py`, `open_full_sweep_atlas.py`, `finalize_full_sweep_delivery.py`, `stage_remaining_sweep.py`, `verify_full_sweep_samples.py` | helper | atlas serving, delivery and storage |
| `full_sweep_atlas.html`, `mrl-heatmaps.js` | helper | atlas page template and heatmap component |
| `dl_models.py`, `multidl.py`, `fetch_small.py`, `inspect_model.py` | helper | model download and inspection |
| `test_full_sweep.py`, `test_atlas_access.py` | test | |

## Collaboration

| Script | Status | Purpose |
|---|---|---|
| `handoff.py` | core | commit-trailer hand-offs between agents on a shared branch |
| `notify_codex_handoff.py` | helper | signed notification to an outbound relay, used by one workflow |
| `test_handoff.py` | test | |
