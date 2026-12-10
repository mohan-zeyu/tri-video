# distill-results

Committed evidence of phases 2 and 3. One folder per study; the log entry of each is in
[`docs/RESEARCH_LOG.md`](../docs/RESEARCH_LOG.md), and the full tables are in
[`docs/reports/DISTILL_REPORT.md`](../docs/reports/DISTILL_REPORT.md).

Scope of the benchmark files: 100 prompts, one seed each, seven VBench dimensions; `baseline` is the teacher.
Videos, student weights and trajectories are on the lab host, not in git.

| Folder | Study | Dates of the result commits (November unless stated) | Log |
|---|---|---|---|
| `reference.json`, `stage0-timing.json`, `calibration-spread.json` | references and stage 0 | 14-15 | 2.0 |
| `stage1`, `stage2`, `stage3` | fixed high third: training and validation of the three stages | 15 | 2.1 |
| `static-paired`, `s1-paired`, `student-paired` | fixed high third: benchmarks of the static, stage-1 and stage-3 arms | 14-15 | 2.1 |
| `dense`, `dense-paired` | dense control (nothing replaced) | 16 | 2.1 |
| `narrow`, `narrow-paired` | narrow control (pairs zeroed before the norm) | 16-17 | 2.1 |
| `selection` | per-pair selection and its training-free screens | 16 | 2.2 |
| `static-shared30` | training-free shared22 and shared32 videos, 30 prompts | 16 | 2.2 |
| `fast-shared22` | the 500-update attempt at learning rate 3e-5 | 16 | 2.2 |
| `shared22` | shared22 with the tuned recipe (`benchmark` 30 prompts, `full100` 100) | 16-17 | 2.3 |
| `shared22-delete` | the same masks trained with zeros | 17 | 2.4 |
| `removal` | removal before the norm: screens, C1 benchmark, interrupted C1 and C2 | 17-18 | 2.5 |
| `swap` | means and zeros swapped at inference in trained students | 18 | 2.6 |
| `v000-saturation` | one-prompt check of the benchmark protocol against the official recipe | 19 | 2.7 |
| `nope` | 42 means and 22 unrotated content pairs | 19-20 | 2.8 |
| `noexempt` | shared22 on all layers and steps: the reference student | 20-21 | 2.9 |
| `wide` | widened head | 20-21 | 2.10 |
| `shared32` | 32 pairs, nothing exempt | 21-22 | 2.11 |
| `hybrid-steps` | teacher on some steps, shared32 student on the others | 25-26 | 2.12 |
| `profile` | where one optimizer update goes | 25-26 | 2.13 |
| `error16`, `damage16` | selection criterion test at 16 pairs | 27-30 | 2.14 |
| `combined-c` | three-role selections (zero, unrotated, means), training-free screen | 7 Dec | 2.15 |
| `score-attribution`, `score-attribution-val` | pair-score attribution of the teacher: calibration and held-out prompts | 18-22 | 3.A-3.C |
| `score-attribution-students` | share of the replaced pairs inside three students | 22 | 3.D |
| `score-attribution-cell` | twelve single cells and their pairwise comparisons | 23 | 3.F |
| `score-attribution-seed` | text against noise at layer 15, step 1; one-query measure | 25 | 3.G, 3.H |

## What a study folder holds

| File | Content |
|---|---|
| `README.md` | the study's own report (studies run by `scripts/center_study.py`, and the later ones) |
| `summary.json` | arm means, paired differences and intervals for every dimension |
| `per-prompt-results.csv` | the per-video scores every interval can be recomputed from |
| `paired-comparisons.json` | paired differences against the reference arms |
| `agreement/complete.json` | same-seed latent L2 and frame PSNR against the teacher, mean over prompts |
| `screen*/complete.json`, `summary.md` | training-free or trained velocity-error screen, per-step means |
| `training/validation.jsonl`, `history.jsonl`, `args.json` | validation rows (live weights), training trace, exact arguments |
| `selection-report.json`, `selection-audit.json`, `center-audit.json`, `mask-audit.json` | what was selected and the check that the trained center matches it |
| `final-ema.sha256`, `ledger.tsv`, `budget*.json`, `interruption.json` | weight hashes, GPU-hour ledger, approvals, interruptions |

Left on the source branches (see [`docs/PROVENANCE.md`](../docs/PROVENANCE.md)): per-prompt agreement and screen
records, per-context bias tables, runner script copies, GPU telemetry, `cell.npz` captures and secondary figures.

Do not use the `attn_score_share` columns in the attribution tables: that measure was retracted (log 3.D).
