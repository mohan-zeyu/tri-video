# tri-video

Does the TriAttention observation (arXiv 2604.04921, Observation 3.1: pre-RoPE queries and keys concentrate around
non-zero centers) hold in video diffusion transformers, and can it make Wan2.1-T2V-1.3B cheaper to run?

Status on 8 December 2026: the research phases below are finished or stopped. **No inference speed-up was measured
in any phase.** All quality numbers are VBench scores of 100 prompts with one seed each.

## Where to start

| You want | Read |
|---|---|
| What was done, step by step, with every result and its scope | [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md) |
| The abstractions and interfaces of the code | [docs/INTERFACES.md](docs/INTERFACES.md) |
| Which script does what | [scripts/README.md](scripts/README.md) |
| Which result folder belongs to which study | [distill-results/README.md](distill-results/README.md) |
| Where this branch came from and what is not in it | [docs/PROVENANCE.md](docs/PROVENANCE.md) |
| The operational record of each phase, as written at the time | [docs/handoff.md](docs/handoff.md) |
| Every step of every topic in one calendar order | [docs/RESEARCH_LOG.md, timeline](docs/RESEARCH_LOG.md#timeline-across-topics) |
| The task briefs sent to the lab agent, by date | [docs/briefs/README.md](docs/briefs/README.md) |

## The work in four phases

| Phase | Question | Verdict | Report |
|---|---|---|---|
| 1. Observation (29 Oct to 9 Nov) | Do pre-RoPE Q/K of Wan, LTX and CogVideoX concentrate per rotary pair, and can the centers stand in for the vectors? | Concentration is real, strongest in high-frequency pairs. Replacing those pairs by their means without training breaks the video. Center-guided key pruning at 75% of the keys lowers imaging quality, ran slower than the teacher as a prototype, and was never compared with random pruning. | [Observation 3.1](docs/reports/OBSERVATION_3_1_REPORT.md), [full sweep](docs/reports/FULL_SWEEP_REPORT.md) |
| 2. Distillation (13 to 30 Nov) | Can a fine-tuned student run with a third of each head's rotary pairs replaced by constants? | Yes, if the pairs are chosen by their contribution to the logit and not by frequency: 22 of 64 pairs per head, on all layers and steps, at teacher-level scores after 2,500 updates. On those pairs zeros work as well as learned means. | [distillation report](docs/reports/DISTILL_REPORT.md) |
| 3. Attribution (18 to 25 Nov) | Which rotary pairs carry the attention score? | It depends on the layer: about 16-18 high-frequency pairs at layer 0, mostly low-frequency content-following pairs in the middle layers. A share of the score is not a removal criterion. | [attribution hand-off](docs/reports/SCORE_ATTRIBUTION_HANDOFF.md) |
| 4. Rank scan (2 Dec) | Are the attention weights or activations low rank enough to shrink K/V? | No. Truncating K/V to a low-rank latent changes the attention output well before the energy spectrum suggests. | [out/rank-scan/README.md](out/rank-scan/README.md) |

The numbers behind each verdict, with how each was computed (which pairs, which tokens, which denoising steps, which
prompts), are in the research log. Its last two sections list what holds across the phases and the statements that
were corrected along the way.

## Repository map

```
README.md                 this file
AGENTS.md                 the measurement rule, and the hand-off protocol the working branches used
docs/
  RESEARCH_LOG.md         every step: question, what ran, result with scope, conclusion, evidence
  INTERFACES.md           the designed abstractions: cell and pair, LearnedCenter, selection policies,
                          study spec, trainer, evaluation arms, attribution, profiler, rank scan
  PROVENANCE.md           source branches, what stayed on them, what is only on the lab host
  handoff.md              operational record, sections 1-17
  reports/                the four long reports
  plans/                  the plans each phase was run against
  briefs/                 the task briefs sent to the lab agent, as executed
scripts/                  all code, one flat folder (scripts import each other by module name)
configs/                  benchmark and prompt configurations; configs/studies/ holds one spec per study
distill-results/          committed evidence of phases 2 and 3, one folder per study
out/                      committed evidence of phase 1 (probe summaries, report figures) and out/rank-scan/
```

Videos, model weights, trajectories and raw captures are not in git. The four working branches and their draft
pull requests hold per-prompt records and secondary figures that were not carried over; do not delete them
([docs/PROVENANCE.md](docs/PROVENANCE.md)).

## Running the code

The CPU tests need `torch` and `diffusers` but no model weights; the model tests build a tiny random Wan.

```bash
python scripts/test_center_study.py
```

```bash
python scripts/test_learned_center.py
```

The second takes about 15 minutes on 4 CPU cores. The other suites are listed in
[docs/INTERFACES.md](docs/INTERFACES.md#13-tests); all nine passed on this branch on 8 December with torch 2.15
(CPU) and diffusers 0.43.

A whole distillation study is one spec file. This prints every command without touching anything:

```bash
python scripts/center_study.py configs/studies/shared32.json --dry-run
```

Real runs need the lab host: the Wan snapshot (`WAN_SNAPSHOT`), the stored teacher trajectories and several GPUs.
The lab data directory in three script defaults is a placeholder
([docs/PROVENANCE.md](docs/PROVENANCE.md#placeholders-for-machine-specific-directory-names)).

## Rule for every number

From [AGENTS.md](AGENTS.md): always say where and how a result derives. Is it from single rotary pairs or the whole
Q/K vector, from one token or an average over tokens, from one denoising step or an average, from one prompt or
many. The research log and the reports follow it; keep to it when adding results.
