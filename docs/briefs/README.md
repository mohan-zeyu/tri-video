# Briefs

The task descriptions the research session sent to the lab agent, as committed on the working branches. Each one
says why the step was run, what exactly to run, the gates and stopping points (ASK), and the GPU-hour cap. The
results are in the research log entry named in the last column.

Dates and commits are those of the commit that first added the brief. Briefs were edited after that, and they
name files by their old paths at the repository root (`DISTILL_REPORT.md`, `handoff.md`); those now live under
`docs/`.

| Brief | Added | Commit | Branch | Task | Log |
|---|---|---|---|---|---|
| [DISTILL_AGENT_PROMPT.md](DISTILL_AGENT_PROMPT.md) | 14 Nov | `bf334ec` | PR 1 | run the distillation of the fixed high third end to end | 2.0, 2.1 |
| [DISTILL_CONTROLS_PROMPT.md](DISTILL_CONTROLS_PROMPT.md) | 16 Nov | `61dd7ac` | PR 1 | dense and narrow controls | 2.1 |
| [DISTILL_SELECTION_PROMPT.md](DISTILL_SELECTION_PROMPT.md) | 16 Nov | `67c101b` | PR 1 | per-pair statistics, selection, training-free screen, short training | 2.2, 2.3 |
| [DISTILL_REMOVAL_PROMPT.md](DISTILL_REMOVAL_PROMPT.md) | 17 Nov | `f34fc19` | PR 1 | removal of the shared22 pairs before the norm | 2.5 |
| [DISTILL_SWAP_PROMPT.md](DISTILL_SWAP_PROMPT.md) | 18 Nov | `d5784b7` | PR 1 | swap means and zeros in trained students | 2.6 |
| [SCORE_ATTRIBUTION_PROMPT.md](SCORE_ATTRIBUTION_PROMPT.md) | 18 Nov | `e8657af` | PR 2 | per-pair attention-score attribution of the whole teacher | 3.A |
| [DISTILL_NOPE_PROMPT.md](DISTILL_NOPE_PROMPT.md) | 19 Nov | `2979d3e` | PR 1 | means on 42 pairs, NoPE on 22 | 2.8 |
| [DISTILL_NOEXEMPT_PROMPT.md](DISTILL_NOEXEMPT_PROMPT.md) | 20 Nov | `6f273d8` | PR 1 | shared22 on all layers and steps, then the swap | 2.9 |
| [AGENT_TAKEOVER.md](AGENT_TAKEOVER.md) | 20 Nov | `b47d444` | PR 1 | hand the running no-exemption study to another agent | 2.9 |
| [DISTILL_WIDE_PROMPT.md](DISTILL_WIDE_PROMPT.md) | 20 Nov | `6d86b08` | PR 1 | widened head | 2.10 |
| [DISTILL_SCORE_STEPS_PROMPT.md](DISTILL_SCORE_STEPS_PROMPT.md) | 22 Nov | `cb076e9` | PR 2 | pair shares across denoising steps (CPU) | 3.B |
| [DISTILL_SCORE_SHARED32_PROMPT.md](DISTILL_SCORE_SHARED32_PROMPT.md) | 22 Nov | `ffc819f` | PR 2 | share of the shared32 pairs in the teacher (CPU); last brief addressed to `codex` | 3.C |
| [DISTILL_SCORE_STUDENTS_PROMPT.md](DISTILL_SCORE_STUDENTS_PROMPT.md) | 22 Nov | `d8013ed` | PR 2 | share of the replaced pairs inside three students | 3.D |
| [DISTILL_SCORE_CELL_PROMPT.md](DISTILL_SCORE_CELL_PROMPT.md) | 23 Nov | `65786e3` | PR 2 | one cell: layer 0, step 1, head 1, prompt d0000 | 3.F |
| [DISTILL_SCORE_CELL2_PROMPT.md](DISTILL_SCORE_CELL2_PROMPT.md) | 23 Nov | `a2a1152` | PR 2 | the same cell for prompt d0006, one-query maps | 3.F |
| [DISTILL_SCORE_CELL3_PROMPT.md](DISTILL_SCORE_CELL3_PROMPT.md) | 23 Nov | `f4fcb44` | PR 2 | middle step and middle layer, both prompts | 3.F |
| [DISTILL_SCORE_CELL4_PROMPT.md](DISTILL_SCORE_CELL4_PROMPT.md) | 23 Nov | `d56bca9` | PR 2 | last layer and last step, both prompts | 3.F |
| [DISTILL_SCORE_SEED_PROMPT.md](DISTILL_SCORE_SEED_PROMPT.md) | 25 Nov | `3cd891d` | PR 2 | text or noise seed; narrowed the same day by `848883a` to layer 15, step 1 | 3.G, 3.H |
| [DISTILL_PROFILE_PROMPT.md](DISTILL_PROFILE_PROMPT.md) | 25 Nov | `02dee89` | PR 3 | profile one update; teacher on the first denoising steps | 2.12, 2.13 |

Steps without a brief: phase 1 (run directly, recorded in `docs/handoff.md` sections 1-15), shared32 and the
16-pair criterion test (run from `configs/studies/*.json` by `scripts/center_study.py`), the rank scan (plan in
`docs/plans/RANK_SCAN_PLAN.md`), and the three-role selections of 7 December (shell scripts in
`distill-results/combined-c/`).
