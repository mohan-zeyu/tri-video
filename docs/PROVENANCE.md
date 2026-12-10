# Provenance of this branch

Where the content of the consolidated branch came from, what was left behind, and what exists only outside git.
Written on 8 December 2026.

## Sources

The project ran on `main` until 9 November and then on four working branches, each with a draft pull request used
as the hand-off channel between a research session and the lab agent.

| Line of work | Branch at import | Draft PR | Commits over `main` | Research session (title) |
|---|---|---|---|---|
| Observation check, sweep, mean replacement, pruning (phase 1) | `main` at `5b7aae2` | none | | "TriAttention in video generation models" |
| Learned mean-vector distillation (phase 2) | `claude/magical-goodall-dmq9i1` at `0c624b3` | 1 | 152 | "Wan model distillation with mean embeddings" |
| Per-pair attention-score attribution (phase 3) | `claude/practical-lovelace-yham5v` at `70cff60` | 2 | 181 | "Frequency pair score attribution" |
| Update profile and teacher/student step hand-over (2.12, 2.13) | `claude/profile-distill-update` at `d40aa6e` | 3 (into PR 1's branch) | 153 | "Distillation training optimization" |
| Rank scan (phase 4) | `claude/hopeful-turing-fs5564` at `ce0aae1` | 4 | 12 | "Weight/activation matrix ranks exploration" |

The attribution and profile branches each contain the distillation branch up to the point they forked from it.

## How the branches were combined

Four import commits on top of `main`, one per line, in the order of the table. Each is the tree of a true merge of
the lines up to that point, minus the files listed in the next section. They are not merge commits: the working
branches are not ancestors of this branch, so the four pull requests stay open and unmerged.

One file needed a hand merge: `scripts/generate_learned_center.py`. The distillation line had added bypass rules,
the profile line `--teacher-steps`. In the combined file the expected-call check counts the active CFG branches of
the bypass rules and only the denoising steps the student runs. Documents that both sides had appended to
(`DISTILL_PLAN.md`, `handoff.md`) keep both additions. `AGENTS.md` and the hand-off skill exist in two versions
(lab agent named `codex` on the distillation and profile branches, `claude-lab` on the attribution branch); the
attribution branch's later text is the one kept, and `AGENTS.md` says so.

After the imports, one commit reorganised the documents and added the indexes:

- Documents moved from the repository root into `docs/`: reports to `docs/reports/`, plans to `docs/plans/`, briefs
  to `docs/briefs/`, `handoff.md` to `docs/handoff.md`. File names are unchanged except two: the old root
  `README.md` is `docs/reports/OBSERVATION_3_1_REPORT.md` and the old `REPORT.md` is
  `docs/reports/FULL_SWEEP_REPORT.md`. Older commit messages and records cite the old root paths.
- 82 relative links were rewritten for the new locations.
- `docs/handoff.md` section 16: the subsections of 25-30 November were moved before section 17 so the section is in
  date order.
- `scripts/test_center_study.py` was updated. It had been failing on the distillation branch since the bypass
  rules replaced `--include-layer0` and `--no-exempt`; the test now checks the `--bypass` argument and the `bypass`
  record field. No other code was changed.
- New: `README.md`, `docs/RESEARCH_LOG.md`, `docs/INTERFACES.md`, this file, `scripts/README.md`,
  `distill-results/README.md`.

## Placeholders for machine-specific directory names

`main` was published with machine paths removed (`docs/handoff.md` section 15). The working branches wrote the lab
account's data directory into records, briefs and three script defaults again. In the import commits that
directory name is replaced by `/mnt/data/lab-user`, and a workstation home directory in one brief by
`/Users/user`: 277 lines in 93 text files, nothing else on those lines changed. Records in `distill-results/` that
name a path are therefore not byte-identical to the working branches. The working branches still contain the
original strings; they are public.

Three scripts carry such a path as a default (`center_study.py`, `hybrid_steps.py`, `profile_update.py`), and two
shell scripts in `distill-results/combined-c/`. On the lab host, set the real directory again or pass the paths
explicitly.

## Left on the working branches

2,250 files, 235 MB of the 349 MB the merged tree would have had. Keep the four branches: they are the only copy
of these files and of the commit-by-commit history.

| What | Files | Size | Where | What is kept here instead |
|---|---|---|---|---|
| Per-prompt agreement records, `agreement/v*.json` | 1,400 | 1.4 MB | PR 1, 2, 3 branches | the means in `agreement/complete.json` |
| Per-prompt screen records, `screen*/d*.json` | 384 | 1.2 MB | PR 1 (all); PR 2, 3 (256 of them) | per-step means in `complete.json`, `summary.md` |
| Per-context position-bias tables of the widened head | 36 | 2.5 MB | PR 1, 2, 3 | `index.json` and the figure |
| Copies of one-off runner scripts under `noexempt/` and `wide/` | 21 | 0.1 MB | PR 1 | the committed `scripts/` |
| GPU telemetry of the profile arms | 61 | 6.1 MB | PR 3 | `summary.json` of each arm |
| Profile attempts set aside for contention | 16 | under 0.1 MB | PR 3 | `set-aside/index.json` |
| Raw timer rows of the cross-check profile arms | 6 | 4.7 MB | PR 3 | rows of P1 and P3, summaries of all arms |
| `cell.npz`: one head's captured Q/K for one cell | 14 | 75.2 MB | PR 2 | pair-score tables and two figures per cell |
| Secondary single-cell figures (1, 3, 5, 6) and `4-one-query-maps.csv` | 126 | 72.0 MB | PR 2 | figures 2 and 4 per cell |
| Step-trajectory pages, one per layer | 93 | 32.5 MB | PR 2 | the step-similarity figures and tables |
| `pair-scores.json` | 14 | 1.4 MB | PR 2 | `pair-scores.csv` with the same values |
| Per-axis one-query map pages | 12 | 7.9 MB | PR 2 | the one-query summary and combined figure |
| Rank-scan figures the README does not cite | 63 | 30.2 MB | PR 4 | `*-cells.npz` with every plotted value, 13 cited figures |
| `.handoff/` channel logs | 4 | under 0.1 MB | PR 1, 2, 3 | nothing: channel state, not a result |

`cell.npz` is the raw input of `scripts/plot_cell_pair_scores.py` and `compare_cell_pair_scores.py`. Without it
the single-cell figures cannot be redrawn from this branch. Take the files from the PR 2 branch, or capture a cell
again on the lab host (about 20 s of one GPU per cell with `scripts/cell_pair_scores.py capture`).

## Only on the lab host

Never in git. Paths are as recorded in `docs/handoff.md` and the result folders, with the placeholder above.

| What | Size | Location |
|---|---|---|
| Teacher trajectories of 3,641 prompts (entering states, embeddings, velocities) | 137 GB | `/tmp/tri-distill-pilot.EG6asH/traj` |
| Student weights of every trained arm, EMA and optimizer checkpoints | | the per-study checkouts under `/mnt/data/lab-user/tri-video-*`, `out/` |
| All benchmark videos, final latents, VBench raw outputs | | same checkouts; the frozen teacher set is `/mnt/data/lab-user/tri/out/center-benchmark-wan-20261109` |
| `selection.pt`, `pair-statistics.pt` of each selection | | `out/distill-selection*`, `out/study-*/selection` in those checkouts |
| Whole-model attribution records: teacher 20.3 GB, students 9.0 GiB | 29 GB | `/mnt/data/lab-user/tri-score-attribution-e8657af/out/` and the `tri-score-steps` checkout |

`/tmp` on the lab host is not durable storage. Regenerating the trajectories with
`scripts/dump_teacher_trajectories.py` took 50,885 s of generation summed over the 3,641 prompts, about 14.1
GPU-hours on the lab GPUs (`distill-results/stage0-timing.json`: sum of the per-prompt times of the calibration,
validation and training splits).

## Only in other places

| What | Where | Note |
|---|---|---|
| Phase-1 archive: 159.3 GB of Q/K captures, the figure atlas, PDF reports, benchmark videos | external archive, served privately (`docs/handoff.md` sections 4-9) | 20 links in `docs/reports/FULL_SWEEP_REPORT.md` and `OBSERVATION_3_1_REPORT.md` point into it and do not resolve in git |
| Rank-scan inputs: `weights-wan.pt`, raw layer captures, activation spectra, 6.5 GB | the temporary container of the rank-scan session | gone when that session is reclaimed. The `*-cells.npz` files are the durable copy; the rest is regenerable with `scripts/rank_weights.py` and `rank_capture.py` on CPU |

## Not verified during consolidation

- No GPU work ran. No result was recomputed except the table in research log 2.16, from committed `summary.json`.
- The nine CPU test suites pass on this branch (torch 2.15 CPU, diffusers 0.43). The lab runtime was torch
  2.11.0+cu128 with diffusers 0.42.1.
- The owners of the four working branches answered questions about their lines. The phase-1 session could not be
  reached (its messages are restricted to a trusted device), so phase 1 is documented from `docs/handoff.md` and
  the two reports only.
- `out/rank-scan/RELATED-WORK.md` was collected by a search agent and never re-checked.
- The 7 December additions (`zero` role, thresholds, `among`, two criteria in `pair_selection.py`, and
  `distill-results/combined-c`) were imported as committed. They were made on the lab host at the owner's request,
  under the owner's git identity, and no research session reviewed them. No test covers the new options; the
  existing tests show only that the presets are unchanged.
- The analysis script of research log 3.I was never committed; that entry is a record of a discussion.
- `.github/workflows/handoff-notify.yml` ignores `main` and `handoff-codex.yml` runs only for the distillation
  branch. Both are inert on `main`.
