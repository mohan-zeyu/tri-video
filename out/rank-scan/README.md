# Rank scan: Wan2.1-T2V-1.3B attention weights and activations

Quick-look scan started 2 December 2026. Question: are `W_q`, `W_k`, `W_v`
and the activations they produce low-rank anywhere — per layer, per head, per
RoPE frequency band — in a way that would matter for an MLA-style (shared
low-rank K/V latent) conversion?

**Nothing in this document is an average.** Every number is one matrix; tables
give ranges and counts of cells and name the extreme cell. Where a count spans
several layers/heads it says so.

## 1. Where every number comes from

| Item | Weights (§2) | Activations (§3) |
|---|---|---|
| Model | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`, revision `0fad780a…`, 30 layers × 12 heads × 128 dims (64 RoPE pairs: t 0–21, h 22–42, w 43–63) | same |
| Data | none — checkpoint only | real prompt, real 20-step trajectory, CFG 5, seed 0, 45 frames 480×480 → 12×30×30 = **10,800 video tokens** (`configs/full_sweep_wan.json`) |
| Prompt / step | n/a | **p03** (red toy car) at steps 1, 5, 10, 15, 20 and **p00** (woman walking in Tokyo) at steps 1, 10, 20, each reported separately; conditional branch only, verified against the supplied text embedding on every transformer call |
| One spectrum is | the singular values of one weight matrix | the eigenvalues of (1/N)·XᵀX where the N rows of X are **all 10,800 tokens of one forward** (one prompt, one step, one layer) |
| Token handling | n/a | tokens are the SVD sample dimension; no token subsampling, no token averaging other than the explicit mean removal in "centered" spectra |
| Precision | fp32 weights, fp64 linear algebra | fp32 CPU forward (the earlier full sweep was bf16 GPU, and its GPU noise generator differs from the CPU one used here, so latents are not identical to that archive), fp64 statistics |
| Capture check | n/a | SDPA(rotate(q), rotate(k), v) recomputed from the captured tensors equals the module's own per-head output **exactly (max abs error 0.0)** at layers 0, 15, 29 of every captured step |

Granularities (same names in `scripts/rank_weights.py` and
`scripts/rank_metrics.py`):

| Level | Matrix |
|---|---|
| layer | one layer's whole 1536-wide projection, all 12 heads together |
| head | one head's 128 coordinates (rows of `to_q`/`to_k`/`to_v`, columns of `to_out`) |
| pair | one RoPE 2-D pair of one head |
| third | one head restricted to one axis and one frequency third (pair IDs as in `handoff.md` §4: high = t 0–7, h 22–28, w 43–49) |
| cross-head | one pair index taken from all 12 heads of one layer (24 coordinates) |

Rank measures, for squared singular values e₁ ≥ e₂ ≥ …: **r90 / r99** =
smallest r whose leading components hold 90% / 99% of Σe; **PR** =
(Σe)²/Σe²; **σ₂/σ₁** for 2-D blocks. "Centered" removes the mean over the same
10,800 tokens first (for Q/K that mean is the TriAttention center).

Wan applies one RMSNorm across all 1536 Q (or K) coordinates with a learned
per-coordinate gain, so the weight results use `diag(gain)·W_q` and
`diag(gain)·W_k` ("gain·W"), which is the exact linear map up to one scalar per
token.

Reference for "full rank": an i.i.d. Gaussian matrix of the same shape (one
draw, seed 0) has r90 = 783 / r99 = 1184 for 1536×1536, r90 = 107 for a
128×1536 head slice, r90 = 103 for a head product form, r90 = 22 for a 24×1536
cross-head stack.

## 2. Weights

### 2.1 Layer and head level: high rank, as the literature says

![layer spectra](figures/weights-attn1-layer-spectra.png)

*One line per layer; each line is one 1536×1536 matrix (3072×1536 for the
stack).*

Self-attention, each value one layer's matrix, range over the 30 layers:

| Matrix | r90 (of 1536) | r99 | PR |
|---|---|---|---|
| gain·W_q | 447 (L28) – 662 (L0) | 942 – 1121 | 13.9 (L28) – 361 (L25) |
| gain·W_k | 437 (L18) – 656 (L0) | 903 – 1117 | 5.7 (L28) – 258 (L25) |
| W_v | 565 (L18) – 725 (L0) | 1027 – 1156 | 311 – 597 |
| W_o | 623 (L18) – 720 (L20) | 1056 – 1135 | 439 – 651 |
| [gain·W_k ; W_v] stacked (3072×1536) | 699 (L18) – 915 (L0) | 1259 – 1390 | 9.5 (L28) – 422 (L25) |

Compared with the Gaussian r90 of 783 these are only modestly compressed. The
stacked K+V matrix — what a shared MLA latent would have to factor — needs
about 700–900 of 1536 directions for 90% and about 1300 for 99%. **The weights
alone do not offer a low-rank K/V factorization.** The small PR of layers 0,
28 and 29 comes from a handful of very large directions, not from a short
spectrum (their r99 is still ≈ 1000).

![head r90](figures/weights-attn1-head-r90.png)

*Each cell is one head of one layer.*

Per head (360 heads, r90 of 128; Gaussian 107 / 103):

| Matrix | Range | Heads with r90 ≤ 64 |
|---|---|---|
| gain·W_q rows | 23 (L28 H11) – 102 | 3 |
| gain·W_k rows | 16 (L28 H11) – 102 | 3 (L28 H8 = 26, L28 H11 = 16, L29 H9 = 26) |
| W_v rows | 92 – 110 | 0 |
| W_o columns | 86 – 109 | 0 |
| **QK form** (gain·W_q)ᵀ(gain·W_k), pre-RoPE | **1** – 91 | **101** (32 with r90 ≤ 32) |
| OV form W_o·W_v | 46 – 103 | 15 |

The individual projections are near full rank in every head, but the
**product that actually forms the logit is not**: 12 heads have a QK form with
r90 ≤ 8 — L0 H1/H4/H5/H11, L2 H3, L27 H11, L28 H0/H8/H11, L29 H0/H2/H9.
Cross-attention (`attn2`) shows the same picture
(`figures/weights-attn2-head-r90.png`): slices 71–106, QK form down to 2
(L17 H8), OV form down to 2 (L18 H5).

The three low-rank K heads in layers 28–29 are single-coordinate spikes: e.g.
in L28 the gained row for head 8, pair 47 (w axis, 5th-highest frequency),
component 1 has norm 33.1 against a median row norm of 1.59 in that layer, and
the leading singular vector of gain·W_k puts 31% of its energy on that one
coordinate (inspection of the L28 gained matrix; the same coordinate dominates
gain·W_q). L28 H11 has three such coordinates (pairs 26, 47, 48) and L29 H9
two (pairs 24, 47) — all high-frequency h/w pairs.

### 2.2 Frequency bands in the weights

![pair maps](figures/weights-attn1-pair-maps.png)

*360 rows (layer × head) × 64 pairs; each cell is one 2×1536 slice.*

Number of (layer, head, pair) cells with σ₂/σ₁ < 0.5, i.e. the pair's two rows
are close to one direction. Each band has 2520 cells (t-high 2880):

| Band | gain·W_k rows | gain·W_q rows | pair QK form |
|---|---|---|---|
| t high / middle / low | 142 / 12 / 12 | 203 / 13 / 6 | 518 / 35 / 37 |
| h high / middle / low | 170 / 10 / 8 | 231 / 14 / 11 | 625 / 36 / 33 |
| w high / middle / low | 213 / 10 / 5 | 275 / 13 / 3 | 902 / 31 / 45 |

Degenerate pairs are roughly 12–90× more frequent in the high-frequency third than in
the other two thirds, on all three axes, and the effect is strongest in the
product form.

![thirds qk-form](figures/weights-attn1-thirds-qk-form.png)

*Each cell is one head's QK form restricted to one frequency third.*

Heads (of 360) whose band-restricted QK form reaches 90% energy with fewer
than half of the band's dimensions: **t-high 47, h-high 86, w-high 115**;
every middle and low band: 2–3. For the K rows alone the counts are 1 / 5 / 5
against 0, so the band structure lives mostly in how Q and K rows line up, not
in either matrix alone.

![cross-head](figures/weights-attn1-crosshead-pairs.png)

*Each cell is one 24×1536 matrix: one pair index from all 12 heads of a layer.*

Cross-head stacks never reach the Gaussian r90 of 22. Cells (layer, pair) with
r90 ≤ 19 of 24, gain·W_k: t 130 / 51 / 48, h 174 / 52 / 51, w 200 / 37 / 51
(high / middle / low; 210 cells per band, 240 for t-high). The lowest are in
layers 28–29: r90 = 1 at L28 pairs 47 and 48 and L29 pair 47, r90 = 2 at L28
pair 26.

The band effect is layer-dependent and not monotone. In the layer-level SVD of
gain·W_k, the number of heads (of 12) whose most compressible high-third pair
needs fewer directions than its most compressible low-third pair is 12 / 12 /
12 (t / h / w) in layer 0 and 11 / 10 / 11 in layer 29, but 2 / 2 / 3 in
layer 15 and 0 / 7 / 2 in layer 18 (`figures/weights-cells.npz`, key
`attn1.pair.cap-gk`).

## 3. Activations — real trajectories (p03, then p00)

Status: **two prompts.** p03: steps 1, 5, 10, 15, 20 of 20 (model timesteps
999, 923, 786, 563, 138), every layer. p00: steps 1, 10, 20, every layer.
§3.1–§3.5 are p03 unless a table says otherwise; §3.6 is the edge layers
(p00 raw tensors); §3.7 puts the two prompts side by side. Every prompt and
step is reported separately; nothing is pooled across prompts or steps. Step 1
has a pure-noise latent input. Two other sweep prompts (p01, p02) and the
unconditional branch are not covered.

Raw tensors (needed by the probes in §3.3–§3.6) were kept for **layer 15 on
p03** (all five steps), **layers 0–3 and 26–29 on p03 at step 10 only**, and
**layers 0, 1, 15, 28, 29 on p00** (steps 1, 10, 20). Every probe result
below is therefore one of those layers.

Captured tensors per layer: residual stream `h`, attention input `x` (after
norm1 and timestep modulation), `Q`/`K` at the `norm_q`/`norm_k` outputs
(pre-RoPE) and after RoPE, `V`, per-head attention output `z` (input of
`to_out`), attention output `o`.

### 3.1 Activations are far lower-rank than the weights that produce them

![layer spectra](figures/acts-p03-step001-layer-spectra-centered.png)

*p03, step 1. One line per layer; each line is one layer's N×1536 matrix
(N = 10,800 tokens), token mean removed.*

Layer level, centered, p03 step 1 — each value is one layer; `min (layer) –
max (layer)` over the 30 layers:

| Tensor | r90 | r99 | Weight counterpart (§2.1) r90 / r99 |
|---|---|---|---|
| attention input x (1536) | 53 (L0) – 350 (L18) | 63 – 1016 | — |
| K pre-RoPE (1536) | 20 (L28) – 160 (L4) | 64 – 580 | gain·W_k 437 – 656 / 903 – 1117 |
| K post-RoPE (1536) | 6 (L28) – 159 (L15) | 17 – 753 | — |
| V (1536) | 28 (L0) – 178 (L18) | 57 – 628 | W_v 565 – 725 / 1027 – 1156 |
| **[K ; V] pre-RoPE (3072)** | **29 (L0) – 177 (L21)** | **57 – 696** | [gain·W_k ; W_v] 699 – 915 / 1259 – 1390 |
| [K ; V] post-RoPE (3072) | 7 (L28) – 208 (L15) | 23 – 949 | — |
| head outputs z (1536) | 22 (L27) – 161 (L2) | 171 – 549 | — |

The joint K+V activation of a layer needs at most 177 directions for 90% and
at most 696 for 99% of its centered energy, against roughly 700–900 and 1300
for the weight stack. The weights are high-rank; **the inputs they see are
not**, so a data-aware (activation-weighted) factorization is a very different
problem from factorizing `W_k`, `W_v` themselves.

Layer 0 is a structural special case: its input is the patch embedding of a
16×1×2×2 = 64-number latent patch, so `h`, `x`, `Q`, `K`, `V` of layer 0 can
never exceed rank 64. Their r99 is 56–64 at steps 1–15 and drops to 27–47 at
step 20, when the latent is nearly clean video.

![head r90 centered](figures/acts-p03-step001-head-r90-centered.png)

*p03, step 1. Each cell is one head of one layer (N×128), token mean removed.*

Head level, centered, p03 step 1 — r90 of 128 over the 360 heads:

| Tensor | min – max | heads ≤ 16 / ≤ 32 / ≤ 64 | r99 min – max |
|---|---|---|---|
| Q pre-RoPE | 1 (L28 H8) – 66 | 11 / 48 / 356 | 5 – 114 |
| K pre-RoPE | 3 (L29 H11) – 69 | 11 / 44 / 348 | 41 – 116 |
| K post-RoPE | 3 (L28 H8) – 77 | 53 / 142 / 337 | 11 – 119 |
| V | 7 (L28 H3) – 81 | 6 / 49 / 266 | 39 – 121 |
| head output z | 2 (L0 H10) – 55 | 244 / 335 / 360 | 5 – 112 |
| post-RoPE logit matrix Q·Kᵀ, K mean removed | 2 – 30 | 337 / 360 / 360 | — |

Two cautions. First, r90 and r99 are far apart (K pre-RoPE: r90 ≤ 69 but r99
up to 116 of 128), so the spectra are a few strong directions on a long tail,
not a hard rank cut. Second, the logit-matrix rank counts energy of the logits
(all 10,800 queries × all 10,800 keys of one head), not of the attention
weights after softmax.

**Across the trajectory.** Layer level, centered, p03 — each value is one
layer's matrix; cell = `min r90 (layer) – max r90 (layer) / min r99 – max r99`
over the 30 layers of that one step:

| step (timestep) | attn input x | K pre-RoPE | K post-RoPE | V | [K;V] pre-RoPE (3072) | [K;V] post-RoPE (3072) | head outputs z |
|---|---|---|---|---|---|---|---|
| 1 (999) | 53 (L0) – 350 (L18) / 63 – 1016 | 20 (L28) – 160 (L4) / 64 – 580 | 6 (L28) – 159 (L15) / 17 – 753 | 28 (L0) – 178 (L18) / 57 – 628 | 29 (L0) – 177 (L21) / 57 – 696 | 7 (L28) – 208 (L15) / 23 – 949 | 22 (L27) – 161 (L2) / 171 – 549 |
| 5 (923) | 53 (L0) – 430 (L22) / 63 – 1064 | 35 (L28) – 136 (L5) / 64 – 566 | 7 (L28) – 140 (L6) / 20 – 720 | 31 (L0) – 268 (L24) / 58 – 688 | 31 (L0) – 211 (L21) / 58 – 742 | 9 (L28) – 230 (L22) / 55 – 964 | 32 (L26) – 197 (L5) / 180 – 709 |
| 10 (786) | 53 (L0) – 433 (L22) / 63 – 1061 | 36 (L1) – 120 (L5) / 64 – 550 | 7 (L28) – 134 (L16) / 21 – 707 | 31 (L0) – 288 (L24) / 58 – 702 | 31 (L0) – 210 (L21) / 58 – 745 | 9 (L28) – 220 (L22) / 72 – 952 | 44 (L26) – 203 (L24) / 156 – 790 |
| 15 (563) | 50 (L0) – 431 (L22) / 63 – 1060 | 28 (L1) – 108 (L16) / 62 – 543 | 7 (L28) – 130 (L16) / 21 – 700 | 28 (L0) – 291 (L24) / 56 – 707 | 28 (L0) – 211 (L24) / 57 – 748 | 9 (L28) – 214 (L22) / 79 – 944 | 17 (L0) – 242 (L24) / 118 – 865 |
| 20 (138) | 12 (L0) – 438 (L24) / 47 – 1065 | 7 (L0) – 122 (L8) / 28 – 571 | 8 (L28) – 118 (L16) / 21 – 697 | 14 (L0) – 266 (L22) / 33 – 690 | 14 (L0) – 213 (L24) / 35 – 732 | 9 (L28) – 211 (L24) / 60 – 931 | 9 (L0) – 244 (L24) / 60 – 896 |

Head level, centered, p03 — table cell = `min – max r90 of 128 over the 360
heads of that one step; heads with r90 ≤ 16 / ≤ 32 / ≤ 64`:

| step | Q pre | K pre | K post | V | head output z | post-RoPE logits, K mean removed |
|---|---|---|---|---|---|---|
| 1 | 1 – 66; 11 / 48 / 356 | 3 – 69; 11 / 44 / 348 | 3 – 77; 53 / 142 / 337 | 7 – 81; 6 / 49 / 266 | 2 – 55; 244 / 335 / 360 | 2 – 30; 337 / 360 / 360 |
| 5 | 1 – 70; 8 / 38 / 349 | 6 – 68; 7 / 55 / 359 | 3 – 73; 28 / 108 / 339 | 13 – 91; 2 / 33 / 147 | 2 – 68; 134 / 255 / 356 | 2 – 26; 352 / 360 / 360 |
| 10 | 1 – 70; 8 / 41 / 346 | 5 – 68; 9 / 64 / 359 | 3 – 73; 25 / 108 / 339 | 15 – 94; 1 / 30 / 137 | 2 – 74; 109 / 232 / 352 | 2 – 27; 350 / 360 / 360 |
| 15 | 2 – 71; 11 / 44 / 339 | 6 – 67; 12 / 67 / 358 | 3 – 75; 24 / 113 / 345 | 14 – 95; 2 / 26 / 132 | 2 – 78; 96 / 223 / 341 | 2 – 28; 342 / 360 / 360 |
| 20 | 2 – 74; 22 / 55 / 325 | 4 – 68; 25 / 64 / 354 | 3 – 77; 24 / 123 / 342 | 8 – 94; 17 / 32 / 136 | 1 – 83; 79 / 203 / 331 | 1 – 28; 331 / 360 / 360 |

![V across steps](figures/acts-p03-steps-v.png)

*p03. One panel per step; each cell is one head of one layer at that step.*

Rank moves mainly between step 1 and step 5: heads whose V needs ≤ 64 of 128
directions fall from 266 to 147 and then stay at 132–137. K is stable
throughout (348–359 heads ≤ 64 pre-RoPE). The layer-level joint [K ; V] needs
at most 177–213 of 3072 directions for 90% and at most 696–748 for 99% at
every step. Per-step maps for Q, K, the head output and the logit matrix:
`figures/acts-p03-steps-*.png`.

### 3.2 Frequency bands: RoPE creates low rank in the high-frequency pairs

![cross-head pairs](figures/acts-p03-step001-crosshead-pairs.png)

*p03, step 1. Each cell is one layer and one pair index: that pair's 2
coordinates from all 12 heads (N×24), token mean removed.*

Number of (layer, pair) cells with r90 ≤ 4 of 24, p03 step 1 (210 cells per
band, 240 for t-high):

| Tensor | t high / middle / low | h high / middle / low | w high / middle / low |
|---|---|---|---|
| K pre-RoPE | 6 / 0 / 0 | 3 / 0 / 0 | 5 / 0 / 0 |
| **K post-RoPE** | **85 / 0 / 0** | **128 / 0 / 0** | **124 / 0 / 0** |
| Q pre-RoPE | 6 / 0 / 0 | 6 / 0 / 0 | 6 / 0 / 0 |
| Q post-RoPE | 39 / 0 / 0 | 83 / 0 / 0 | 69 / 0 / 0 |

Before RoPE the 12 heads' copies of a pair need 10–18 of 24 directions in 1838
of the 1920 (layer, pair) cells for K (59 of the 82 exceptions are in layers
0, 28 and 29). After RoPE the high-frequency
pairs collapse to 2–4 directions in more than half of the h and w cells, and
no middle- or low-frequency cell does.

![thirds K post](figures/acts-p03-step001-thirds-kr.png)

*p03, step 1. Each cell is one head restricted to one frequency third.*

Inside one head, heads (of 360) whose band needs ≤ 6 principal components for
90% (band has 14 dims, 16 for t-high), p03 step 1:

| Tensor | t high / middle / low | h high / middle / low | w high / middle / low |
|---|---|---|---|
| K pre-RoPE | 25 / 8 / 8 | 15 / 7 / 10 | 30 / 10 / 12 |
| K post-RoPE | 144 / 9 / 8 | 79 / 9 / 10 | 85 / 12 / 12 |

![pair capture](figures/acts-p03-step001-pair-capture.png)

*p03, step 1. Each cell is one RoPE pair of one head: how many leading
principal components of its head (panels 1–3) or its layer (panels 4–5)
rebuild 90% of that pair's centered variance.*

(layer, head, pair) cells whose variance is 90% rebuilt by ≤ 16 of the head's
128 principal components, p03 step 1 (2520 cells per band, 2880 for t-high):
K post-RoPE 635 / 6 / 7 (t), 855 / 10 / 6 (h), 683 / 10 / 4 (w); K pre-RoPE
226 / 34 / 31, 141 / 34 / 30, 176 / 36 / 33.

**Across the trajectory.** K post-RoPE, one pair index across the 12 heads of
a layer — number of (layer, pair) cells with r90 ≤ 4 of 24 (210 cells per
band, 240 for t-high), p03, each step separately:

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 85 | 0 | 0 | 128 | 0 | 0 | 124 | 0 | 0 |
| 5 | 78 | 0 | 0 | 115 | 0 | 0 | 88 | 0 | 0 |
| 10 | 79 | 0 | 0 | 120 | 0 | 0 | 99 | 0 | 0 |
| 15 | 82 | 1 | 0 | 135 | 0 | 0 | 107 | 1 | 1 |
| 20 | 89 | 7 | 6 | 152 | 4 | 5 | 126 | 4 | 8 |

K pre-RoPE, same count:

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 6 | 0 | 0 | 3 | 0 | 0 | 5 | 0 | 0 |
| 5 | 7 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 |
| 10 | 7 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 |
| 15 | 9 | 1 | 0 | 1 | 0 | 0 | 1 | 1 | 1 |
| 20 | 12 | 7 | 6 | 4 | 4 | 5 | 4 | 5 | 8 |

K post-RoPE inside one frequency third of one head — heads (of 360) with
r90 ≤ 6 dims, then min – max r90:

| step | t-high | t-middle | t-low | h-high | h-middle | h-low | w-high | w-middle | w-low |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 144; 3 – 13 | 9; 4 – 12 | 8; 1 – 12 | 79; 2 – 12 | 9; 3 – 12 | 10; 4 – 12 | 85; 2 – 12 | 12; 1 – 12 | 12; 1 – 12 |
| 5 | 133; 3 – 14 | 7; 4 – 12 | 8; 4 – 12 | 43; 2 – 12 | 9; 3 – 12 | 6; 4 – 11 | 46; 2 – 12 | 11; 1 – 12 | 13; 4 – 11 |
| 10 | 132; 3 – 13 | 9; 4 – 12 | 14; 4 – 12 | 40; 2 – 12 | 10; 3 – 12 | 11; 4 – 12 | 38; 2 – 12 | 12; 1 – 12 | 15; 4 – 11 |
| 15 | 134; 3 – 13 | 13; 3 – 12 | 20; 4 – 12 | 40; 2 – 11 | 13; 3 – 12 | 15; 3 – 12 | 34; 2 – 12 | 14; 2 – 12 | 14; 3 – 12 |
| 20 | 151; 3 – 13 | 16; 2 – 12 | 22; 2 – 12 | 44; 2 – 11 | 19; 2 – 12 | 21; 2 – 12 | 41; 2 – 12 | 17; 2 – 12 | 16; 2 – 12 |

The post-RoPE collapse of the high-frequency third is present at every step
(78–89 / 115–152 / 88–126 cells for t / h / w). Middle and low thirds have no
such cell at steps 1–10, 3 at step 15 and 34 at step 20, where the pre-RoPE
counts rise as well (12 / 4 / 4 high, 4–8 elsewhere): by the last step some
pairs are low-rank across heads before any rotation.

### 3.3 Why: the low-rank part after RoPE is position-only

With c = the token mean of a head's pre-RoPE K, post-RoPE K splits exactly as
`R(p)k = R(p)c + R(p)(k − c)`. The first term depends on token position and c
only. High-frequency pairs are where the pre-RoPE mean holds most of the
energy (the pair-MRL result of the earlier sweep): cells whose mean holds
≥ 90% of the pair's energy, p03 step 1, K pre-RoPE — t 612 / 115 / 131 of
2880 / 2520 / 2520, h 746 / 128 / 146, w 696 / 95 / 131 (high / middle / low;
`figures/acts-p03-step001-pair-center-share.png`).

Targeted check on raw tensors, **one layer only** (p03, step 1, layer 15; each
row is one head; all 10,800 tokens; r90 / r99 of 128;
`scripts/rank_center_probe.py`):

| K, head | position-only energy share | pre-RoPE centered | post-RoPE centered | rotated content R(p)(k−c) | position-only R(p)c |
|---|---|---|---|---|---|
| 0 | 0.431 | 46 / 108 | 61 / 116 | 64 / 117 | 3 / 13 |
| 1 | 0.556 | 40 / 100 | 49 / 110 | 57 / 114 | 5 / 16 |
| 2 | 0.450 | 49 / 106 | 63 / 116 | 67 / 117 | 3 / 11 |
| 3 | 0.513 | 52 / 109 | 65 / 117 | 69 / 118 | 2 / 11 |
| 4 | 0.534 | 39 / 100 | 48 / 109 | 57 / 113 | 6 / 16 |
| 5 | 0.527 | 44 / 108 | 52 / 112 | 62 / 116 | 8 / 16 |
| 6 | 0.360 | 53 / 109 | 69 / 118 | 72 / 119 | 3 / 14 |
| 7 | 0.482 | 44 / 104 | 55 / 114 | 60 / 116 | 3 / 15 |
| 8 | 0.706 | 44 / 104 | 52 / 111 | 61 / 115 | 2 / 11 |
| 9 | 0.463 | 48 / 106 | 60 / 116 | 66 / 118 | 7 / 16 |
| 10 | 0.473 | 52 / 109 | 68 / 117 | 70 / 118 | 2 / 10 |
| 11 | 0.483 | 47 / 108 | 58 / 115 | 65 / 117 | 5 / 14 |

In this layer the position-only term carries 36–71% of each head's K energy
in 2–8 directions (r90), while the content needs 39–53 directions before RoPE
and 57–72 after it. So in this layer RoPE does two opposite things: it turns
the concentrated center into a cheap, video-independent positional signal, and
it makes the token-specific remainder *harder* to compress. Q behaves the same
(position-only share 0.27–0.61, r90 3–10; content 37–60 → 56–77; full table in
`figures/center-probe-p03-step001-layer015.json`). The probe's pre/post
centered r90 equal the values in the main scan for all 12 heads, which also
confirms the reconstructed RoPE angles.

The same layer-15 probe at the other steps (p03; range over the 12 heads of
that one step; `figures/center-probe-p03-step*-layer015.json`):

| step | position-only share of K energy | position-only r90 | content r90 pre-RoPE | content r90 post-RoPE | heads where rotation raised the content r90 |
|---|---|---|---|---|---|
| 1 | 0.360 – 0.706 | 2 – 8 | 39 – 53 | 57 – 72 | 12 of 12 |
| 5 | 0.192 – 0.535 | 2 – 9 | 36 – 55 | 51 – 72 | 12 of 12 |
| 10 | 0.132 – 0.514 | 3 – 10 | 20 – 55 | 28 – 72 | 12 of 12 |
| 15 | 0.143 – 0.512 | 3 – 12 | 11 – 55 | 12 – 71 | 12 of 12 |
| 20 | 0.141 – 0.573 | 3 – 13 | 7 – 58 | 7 – 73 | 11 of 12 |

The position-only share is largest at step 1 and the content of two heads
(H6, H9) becomes low-rank late in the trajectory; otherwise the split is
stable.

Second prompt, five layers (p00; K only; range over the 12 heads of that one
layer and step; r90 of 128; `figures/center-probe-p00-step*-layer*.json`):

| layer | step | position-only share of K energy | position-only r90 | content r90 pre-RoPE | content r90 post-RoPE | heads where rotation raised the content r90 |
|---|---|---|---|---|---|---|
| 0 | 1 | 0.552 – 0.994 | 1 – 17 | 23 – 41 | 37 – 61 | 12 of 12 |
| 0 | 10 | 0.591 – 0.996 | 1 – 17 | 22 – 41 | 37 – 62 | 12 of 12 |
| 0 | 20 | 0.379 – 0.993 | 2 – 17 | 5 – 11 | 21 – 28 | 12 of 12 |
| 1 | 1 | 0.601 – 0.966 | 4 – 17 | 16 – 52 | 36 – 73 | 12 of 12 |
| 1 | 10 | 0.581 – 0.955 | 5 – 17 | 11 – 44 | 28 – 63 | 12 of 12 |
| 1 | 20 | 0.542 – 0.956 | 5 – 17 | 6 – 30 | 19 – 49 | 12 of 12 |
| 15 | 1 | 0.442 – 0.732 | 1 – 7 | 35 – 53 | 53 – 71 | 12 of 12 |
| 15 | 10 | 0.254 – 0.605 | 4 – 11 | 38 – 62 | 51 – 78 | 12 of 12 |
| 15 | 20 | 0.228 – 0.675 | 5 – 12 | 35 – 61 | 46 – 77 | 12 of 12 |
| 28 | 1 | 0.783 – 0.998 | 3 – 15 | 4 – 33 | 12 – 53 | 12 of 12 |
| 28 | 10 | 0.479 – 0.995 | 2 – 17 | 13 – 53 | 32 – 66 | 12 of 12 |
| 28 | 20 | 0.659 – 0.996 | 3 – 16 | 17 – 56 | 33 – 73 | 12 of 12 |
| 29 | 1 | 0.782 – 0.997 | 3 – 16 | 2 – 35 | 17 – 53 | 12 of 12 |
| 29 | 10 | 0.524 – 0.993 | 4 – 17 | 16 – 66 | 35 – 79 | 12 of 12 |
| 29 | 20 | 0.571 – 0.993 | 4 – 17 | 22 – 66 | 40 – 79 | 12 of 12 |

Layer 15 behaves on p00 as on p03. In the first two and last two layers the
position-only term is a much larger part of K: the largest head share is
0.955–0.998 in each of those 12 layer-step rows (0.993–0.998 in layers 0, 28
and 29). The token-specific remainder can be small before rotation (smallest
head r90 of a row as low as 2–6) and is always larger after it: rotation
raised the content r90 in all 180 head-step cases of this table.

### 3.4 Energy rank is not approximation quality: one-layer truncation test

`scripts/rank_truncation_probe.py`, **layer 15 only**, raw fp16 tensors. The
joint pre-RoPE [K ; V] (N×3072) is projected onto the leading r principal
directions of a calibration condition, with the calibration token mean kept
exactly (so the position-only part of K is not approximated). The layer's real
attention is then run with the true Q, every query against every key, and each
head's output is compared with the uncompressed one: relative error
‖ẑ − z‖_F / ‖z‖_F over all 10,800 tokens, **one number per head**.

In-sample — statistics and test both from p03 step 5 (the easiest case):

| rank of 3072 | K energy kept | V energy kept | variant | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | H9 | H10 | H11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 0.839 | 0.676 | k+v | 0.239 | 0.337 | 0.369 | 0.293 | 0.394 | 0.246 | 0.296 | 0.279 | 0.277 | 0.314 | 0.276 | 0.288 |
| 128 | 0.904 | 0.819 | k+v | 0.144 | 0.225 | 0.246 | 0.195 | 0.273 | 0.151 | 0.190 | 0.184 | 0.193 | 0.203 | 0.158 | 0.187 |
| 256 | 0.952 | 0.918 | k+v | 0.078 | 0.133 | 0.148 | 0.120 | 0.166 | 0.085 | 0.108 | 0.110 | 0.114 | 0.115 | 0.088 | 0.112 |
| 512 | 0.984 | 0.975 | k+v | 0.037 | 0.062 | 0.076 | 0.059 | 0.071 | 0.041 | 0.050 | 0.055 | 0.060 | 0.056 | 0.040 | 0.056 |
| 1024 | 0.998 | 0.997 | k+v | 0.011 | 0.017 | 0.025 | 0.019 | 0.019 | 0.013 | 0.013 | 0.017 | 0.023 | 0.018 | 0.015 | 0.029 |
| fp16 recompute floor | | | | 0.0002 | 0.0003 | 0.0003 | 0.0003 | 0.0004 | 0.0002 | 0.0003 | 0.0003 | 0.0003 | 0.0002 | 0.0002 | 0.0003 |

Held-out step — statistics from p03 step 1 (pure-noise input), tested on p03
step 5:

| rank of 3072 | K energy kept | V energy kept | variant | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | H9 | H10 | H11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 0.556 | 0.370 | k+v | 0.781 | 0.753 | 0.779 | 0.870 | 1.026 | 0.705 | 0.931 | 0.701 | 0.853 | 0.859 | 0.848 | 0.911 |
| 128 | 0.671 | 0.520 | k+v | 0.716 | 0.639 | 0.682 | 0.767 | 0.842 | 0.614 | 0.873 | 0.611 | 0.830 | 0.816 | 0.784 | 0.871 |
| 256 | 0.789 | 0.693 | k+v | 0.587 | 0.524 | 0.558 | 0.645 | 0.679 | 0.500 | 0.777 | 0.504 | 0.737 | 0.672 | 0.681 | 0.794 |
| 512 | 0.909 | 0.858 | k+v | 0.416 | 0.370 | 0.397 | 0.437 | 0.473 | 0.361 | 0.546 | 0.362 | 0.563 | 0.490 | 0.492 | 0.568 |
| 1024 | 0.984 | 0.974 | k+v | 0.210 | 0.164 | 0.201 | 0.210 | 0.202 | 0.175 | 0.251 | 0.162 | 0.283 | 0.227 | 0.216 | 0.290 |
| fp16 recompute floor | | | | 0.0002 | 0.0003 | 0.0003 | 0.0003 | 0.0004 | 0.0002 | 0.0003 | 0.0003 | 0.0003 | 0.0002 | 0.0002 | 0.0003 |

Held-out step, mid-trajectory — statistics from p03 step 5, tested on p03
step 10:

| rank of 3072 | K energy kept | V energy kept | variant | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | H9 | H10 | H11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 0.792 | 0.600 | k+v | 0.393 | 0.457 | 0.477 | 0.459 | 0.522 | 0.391 | 0.616 | 0.389 | 0.451 | 0.549 | 0.475 | 0.515 |
| 128 | 0.866 | 0.756 | k+v | 0.314 | 0.356 | 0.374 | 0.360 | 0.423 | 0.300 | 0.519 | 0.310 | 0.378 | 0.449 | 0.381 | 0.441 |
| 256 | 0.924 | 0.874 | k+v | 0.244 | 0.256 | 0.276 | 0.263 | 0.313 | 0.225 | 0.350 | 0.231 | 0.286 | 0.315 | 0.291 | 0.346 |
| 512 | 0.969 | 0.952 | k+v | 0.164 | 0.158 | 0.179 | 0.175 | 0.190 | 0.157 | 0.226 | 0.158 | 0.208 | 0.200 | 0.199 | 0.242 |
| 1024 | 0.995 | 0.993 | k+v | 0.076 | 0.067 | 0.080 | 0.079 | 0.078 | 0.070 | 0.092 | 0.069 | 0.108 | 0.090 | 0.097 | 0.121 |
| fp16 recompute floor | | | | 0.0002 | 0.0003 | 0.0003 | 0.0002 | 0.0004 | 0.0002 | 0.0005 | 0.0002 | 0.0003 | 0.0003 | 0.0002 | 0.0002 |

Even in-sample, the rank that holds 90% of K energy (128) leaves 14–27% error
in every head's attention output, and 12× compression (rank 256) leaves 8–17%.
With statistics from step 1 applied to step 5, rank 1024 (3× compression)
still leaves 16–29%, and the "V only" rows of the full tables show V is what
fails to transfer (0.16–0.29 at rank 1024 against 0.04–0.10 for K only).
Step 1 is a pure-noise input and the worst calibration condition tried: with
statistics from step 5 tested on step 10, rank 1024 leaves 7–12% and rank 512
leaves 16–24%. Full tables with the K-only and V-only variants:
`figures/truncation-L015-*.md`.

**Held-out prompt and edge layers.** Every run of the probe, one row per run;
each cell is the smallest and largest of the 12 per-head errors of that run,
with the head named (all 10,800 tokens, every query against every key; ranks
are of 3072; `figures/truncation-L*.md` have all 12 heads and all variants):

| layer | latent from → tested on | K+V, rank 256 | K+V, rank 512 | K+V, rank 1024 | K only, rank 1024 | V only, rank 1024 |
|---|---|---|---|---|---|---|
| 15 | p03 step 5 → p03 step 5 | 0.078 (H0) – 0.166 (H4) | 0.037 (H0) – 0.076 (H2) | 0.011 (H0) – 0.029 (H11) | 0.009 (H0) – 0.029 (H11) | 0.007 (H10) – 0.018 (H2) |
| 15 | p03 step 5 → p03 step 10 | 0.225 (H5) – 0.350 (H6) | 0.157 (H5) – 0.242 (H11) | 0.067 (H1) – 0.121 (H11) | 0.020 (H1) – 0.047 (H8) | 0.064 (H1) – 0.112 (H11) |
| 15 | p00 step 10 → p00 step 10 | 0.109 (H8) – 0.206 (H4) | 0.056 (H10) – 0.093 (H4) | 0.016 (H10) – 0.030 (H2) | 0.014 (H0) – 0.025 (H2) | 0.008 (H10) – 0.020 (H2) |
| 15 | **p03 step 10 → p00 step 10** | 0.518 (H5) – 0.805 (H11) | 0.346 (H5) – 0.572 (H11) | 0.148 (H1) – 0.249 (H8) | 0.038 (H5) – 0.083 (H8) | 0.142 (H1) – 0.239 (H8) |
| 0 | p00 step 10 → p00 step 10 | < 0.0005, all heads | < 0.0005, all heads | < 0.0005, all heads | < 0.0005, all heads | < 0.0005, all heads |
| 0 | p00 step 10 → p00 step 20 | 0.272 (H6) – 0.686 (H10) | 0.231 (H6) – 0.673 (H10) | 0.149 (H6) – 0.581 (H10) | 0.006 (H11) – 0.110 (H10) | 0.141 (H6) – 0.575 (H10) |
| 1 | p00 step 10 → p00 step 10 | 0.004 (H6) – 0.042 (H9) | 0.001 (H6) – 0.016 (H9) | 0.000 (H6) – 0.004 (H9) | 0.000 (H6) – 0.002 (H9) | 0.000 (H6) – 0.004 (H9) |
| 1 | p00 step 10 → p00 step 20 | 0.434 (H4) – 0.922 (H6) | 0.331 (H4) – 0.809 (H6) | 0.175 (H4) – 0.556 (H6) | 0.016 (H7) – 0.041 (H6) | 0.173 (H4) – 0.557 (H6) |
| 28 | p00 step 10 → p00 step 10 | 0.019 (H3) – 0.161 (H9) | 0.009 (H3) – 0.078 (H9) | 0.002 (H3) – 0.024 (H9) | 0.001 (H8) – 0.018 (H9) | 0.001 (H3) – 0.020 (H6) |
| 28 | p00 step 10 → p00 step 20 | 0.221 (H0) – 1.194 (H3) | 0.157 (H0) – 1.033 (H3) | 0.075 (H8) – 0.688 (H3) | 0.004 (H11) – 0.067 (H3) | 0.074 (H8) – 0.685 (H3) |
| 29 | p00 step 10 → p00 step 10 | 0.011 (H6) – 0.213 (H2) | 0.004 (H6) – 0.096 (H2) | 0.001 (H6) – 0.023 (H2) | 0.000 (H9) – 0.015 (H3) | 0.001 (H6) – 0.023 (H2) |
| 29 | p00 step 10 → p00 step 20 | 0.307 (H9) – 1.577 (H6) | 0.204 (H9) – 1.506 (H10) | 0.109 (H9) – 0.885 (H6) | 0.000 (H9) – 0.142 (H6) | 0.109 (H9) – 0.875 (H6) |

(Rows 5–12 were run at ranks 256, 512, 1024 only.)

- **Held-out prompt, layer 15:** a latent fitted on p03 step 10 and applied to
  p00 step 10 leaves 15–25% error in every head at rank 1024 (3× compression)
  and 35–57% at rank 512. Fitted on p00 itself the same layer and step gives
  1.6–3.0% and 5.6–9.3%. The latent does not carry over between two videos.
- **It is V that fails, in every held-out row.** "K only" at rank 1024 is
  0.000–0.142 across all held-out rows; "V only" is 0.064–0.875.
- **Layers 0 and 1 are low-rank in-sample for a structural reason.** Layer 0's
  attention input is a normalised linear image of one 64-number latent patch,
  so its K and V lie in a subspace of about that size (in-sample error is at
  the fp16 floor from rank 256 down — rank 64 was not run). That subspace
  moves with the denoising step, though: the step-10 latent applied to step 20
  leaves 15–58% at rank 1024 in layer 0.
- By the decision rule in `RANK_SCAN_PLAN.md` task 5 (worst head under 5% on
  a held-out prompt at ≤ 1024 of 3072), plain joint-PCA K/V latents fail at
  the one layer where a held-out prompt could be tested, and fail the weaker
  held-out-step test at all five probed layers.

### 3.5 Position-only logits do not reproduce attention: one-layer test

`scripts/rank_position_probe.py`, **layer 15 only**, p03 step 5, centers taken
from the same forward. The logit splits exactly into a position-only term
`R(p)c_q·R(p′)c_k`, a key-content term, a query-content term and a
content×content term. Each head's logits are replaced by a subset of the
terms and its attention output compared with the full one: relative error over
all 10,800 tokens, every query against every key, **one number per head**.

| logits used | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | H9 | H10 | H11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| position only | 0.828 | 0.739 | 0.855 | 0.892 | 0.742 | 0.810 | 0.840 | 0.866 | 0.747 | 0.834 | 0.800 | 0.744 |
| position + key content | 0.898 | 0.883 | 0.895 | 0.946 | 1.566 | 0.838 | 0.923 | 0.880 | 0.639 | 0.900 | 0.769 | 0.790 |
| position + query content | 0.822 | 0.726 | 0.849 | 0.891 | 0.716 | 0.808 | 0.836 | 0.862 | 0.742 | 0.826 | 0.795 | 0.735 |
| all but content-content | 0.890 | 0.874 | 0.885 | 0.945 | 1.492 | 0.834 | 0.920 | 0.876 | 0.608 | 0.888 | 0.761 | 0.784 |
| uniform attention (mean of V) | 0.896 | 0.916 | 0.908 | 0.896 | 0.936 | 0.903 | 0.879 | 0.911 | 0.844 | 0.900 | 0.852 | 0.814 |

Share of each head's logit variance (over all query–key pairs of that head)
left unexplained:

| logits used | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | H9 | H10 | H11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| position only | 0.885 | 0.761 | 0.898 | 0.992 | 0.745 | 0.824 | 0.973 | 0.942 | 0.706 | 0.906 | 0.901 | 0.852 |
| position + key content | 0.666 | 0.481 | 0.750 | 0.786 | 0.359 | 0.692 | 0.606 | 0.776 | 0.305 | 0.720 | 0.606 | 0.615 |
| position + query content | 0.773 | 0.623 | 0.748 | 0.871 | 0.615 | 0.701 | 0.925 | 0.794 | 0.640 | 0.771 | 0.827 | 0.720 |
| all but content-content | 0.554 | 0.342 | 0.600 | 0.664 | 0.224 | 0.569 | 0.556 | 0.628 | 0.223 | 0.584 | 0.536 | 0.481 |

Position-only logits are barely better than uniform attention in every head
of this layer, and adding both one-sided content terms does not help: the
content×content term holds 22–66% of the logit variance and decides which
keys win. With centers from step 5 tested on step 10 the position-only error
is 0.729–0.886 (`figures/position-L015-calib-p03-s5-test-p03-s10.md`). So the
large position-only share of K *energy* in §3.3 does not make these heads
positional. The second prompt agrees: layer 15, p00 step 10, position-only
error 0.529 (H8) – 0.899 (H2) against uniform attention 0.792 – 0.970; with the
centers taken from p03 step 10 instead, 0.563 – 0.914
(`figures/position-L015-calib-p0*-s10-test-p00-s10.md`).

### 3.6 Edge layers: heads with a rank-1–2 QK weight form are fixed neighbour-fetch heads

Same probe as §3.5 on the first two and last two layers. The four tables
below are **p00 only**, steps 1, 10 and 20 each separately; a p03 check at
step 10 follows at the end of this section.
Each cell is one head of one layer at one step: relative error of that head's
attention output over all 10,800 tokens, every query against every key.
Centers are from the same forward unless the row says otherwise. The first row
of each table is from the **weights alone** (§2.1): r90 of the 128 singular
values of that head's `(g·W_q)ᵀ(g·W_k)`.

**Layer 0**

| row | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | H9 | H10 | H11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights: r90 of the QK product form (of 128) | 74 | 2 | 81 | 83 | 2 | 2 | 12 | 36 | 79 | 74 | 67 | 1 |
| position only, step 1 | 0.614 | 0.082 | 0.499 | 0.668 | 0.118 | 0.144 | 0.298 | 0.240 | 0.888 | 1.232 | 0.886 | 0.100 |
| position only, step 10 | 0.311 | 0.048 | 0.325 | 0.474 | 0.062 | 0.063 | 0.121 | 0.075 | 0.576 | 0.614 | 0.786 | 0.065 |
| position only, step 20 | 0.143 | 0.041 | 0.228 | 0.225 | 0.041 | 0.049 | 0.187 | 0.126 | 0.340 | 0.240 | 0.623 | 0.036 |
| position only, step 20, centers from step 10 | 0.149 | 0.208 | 0.222 | 0.241 | 0.143 | 0.193 | 0.323 | 0.167 | 0.343 | 0.241 | 0.576 | 0.138 |
| all but content×content, step 1 | 0.109 | 0.042 | 0.051 | 0.046 | 0.029 | 0.051 | 0.290 | 0.164 | 0.094 | 0.102 | 0.083 | 0.036 |
| all but content×content, step 10 | 0.045 | 0.024 | 0.022 | 0.022 | 0.013 | 0.032 | 0.112 | 0.045 | 0.033 | 0.034 | 0.045 | 0.015 |
| all but content×content, step 20 | 0.021 | 0.012 | 0.015 | 0.009 | 0.018 | 0.021 | 0.198 | 0.112 | 0.013 | 0.022 | 0.048 | 0.009 |
| uniform attention, step 1 | 0.616 | 0.338 | 0.501 | 0.668 | 0.791 | 0.582 | 0.363 | 0.426 | 0.888 | 1.223 | 0.921 | 0.805 |
| uniform attention, step 10 | 0.352 | 0.597 | 0.325 | 0.474 | 0.754 | 0.656 | 0.473 | 0.552 | 0.581 | 0.611 | 1.005 | 0.764 |
| uniform attention, step 20 | 0.309 | 0.759 | 0.220 | 0.241 | 0.707 | 0.742 | 0.709 | 0.623 | 0.348 | 0.254 | 1.384 | 0.723 |
| share of logit variance in content×content, step 10 | 0.002 | 0.000 | 0.007 | 0.006 | 0.000 | 0.000 | 0.001 | 0.001 | 0.007 | 0.002 | 0.000 | 0.000 |

**Layer 1**

| row | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | H9 | H10 | H11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights: r90 of the QK product form (of 128) | 52 | 49 | 38 | 47 | 33 | 73 | 70 | 59 | 56 | 28 | 63 | 58 |
| position only, step 1 | 0.324 | 0.223 | 0.265 | 0.367 | 0.378 | 0.481 | 0.328 | 0.447 | 0.288 | 0.264 | 0.398 | 0.357 |
| position only, step 10 | 0.241 | 0.334 | 0.219 | 0.265 | 0.200 | 0.475 | 0.404 | 0.520 | 0.439 | 0.200 | 0.399 | 0.536 |
| position only, step 20 | 0.160 | 0.267 | 0.105 | 0.159 | 0.039 | 0.493 | 0.288 | 0.530 | 0.417 | 0.137 | 0.375 | 0.487 |
| position only, step 20, centers from step 10 | 0.301 | 0.361 | 0.188 | 0.262 | 0.167 | 0.533 | 0.254 | 0.605 | 0.495 | 0.101 | 0.497 | 0.546 |
| all but content×content, step 1 | 0.213 | 0.163 | 0.240 | 0.330 | 0.172 | 0.220 | 0.207 | 0.418 | 0.249 | 0.094 | 0.350 | 0.290 |
| all but content×content, step 10 | 0.197 | 0.325 | 0.213 | 0.301 | 0.125 | 0.265 | 0.141 | 0.674 | 0.483 | 0.101 | 0.413 | 0.513 |
| all but content×content, step 20 | 0.103 | 0.294 | 0.119 | 0.204 | 0.025 | 0.325 | 0.110 | 0.681 | 0.503 | 0.088 | 0.408 | 0.492 |
| uniform attention, step 1 | 0.861 | 0.635 | 0.923 | 0.954 | 0.963 | 0.706 | 0.416 | 0.701 | 0.820 | 0.991 | 0.472 | 0.518 |
| uniform attention, step 10 | 0.877 | 0.747 | 0.871 | 0.913 | 0.890 | 0.729 | 0.380 | 0.893 | 0.798 | 0.947 | 0.822 | 0.778 |
| uniform attention, step 20 | 0.794 | 0.644 | 0.802 | 0.826 | 0.828 | 0.782 | 0.258 | 0.836 | 0.734 | 0.825 | 0.727 | 0.734 |
| share of logit variance in content×content, step 10 | 0.008 | 0.005 | 0.005 | 0.006 | 0.004 | 0.043 | 0.049 | 0.430 | 0.024 | 0.002 | 0.139 | 0.207 |

**Layer 28**

| row | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | H9 | H10 | H11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights: r90 of the QK product form (of 128) | 1 | 28 | 68 | 60 | 59 | 73 | 29 | 64 | 1 | 77 | 58 | 1 |
| position only, step 1 | 0.126 | 0.069 | 0.083 | 0.085 | 0.207 | 0.254 | 0.088 | 0.398 | 0.079 | 0.147 | 0.092 | 0.138 |
| position only, step 10 | 0.111 | 0.131 | 0.285 | 0.265 | 0.516 | 0.314 | 0.138 | 0.707 | 0.136 | 0.675 | 0.234 | 0.134 |
| position only, step 20 | 0.135 | 0.140 | 0.277 | 0.377 | 0.488 | 0.361 | 0.114 | 0.643 | 0.128 | 0.682 | 0.271 | 0.148 |
| position only, step 20, centers from step 10 | 0.139 | 0.167 | 0.376 | 0.480 | 0.530 | 0.416 | 0.203 | 0.682 | 0.145 | 0.746 | 0.361 | 0.148 |
| all but content×content, step 1 | 0.045 | 0.067 | 0.030 | 0.033 | 0.091 | 0.174 | 0.108 | 0.114 | 0.057 | 0.140 | 0.394 | 0.113 |
| all but content×content, step 10 | 0.082 | 0.088 | 0.285 | 0.238 | 0.368 | 0.356 | 0.148 | 0.373 | 0.109 | 0.912 | 0.518 | 0.144 |
| all but content×content, step 20 | 0.120 | 0.096 | 0.259 | 0.375 | 0.403 | 0.411 | 0.147 | 0.401 | 0.117 | 0.875 | 0.511 | 0.123 |
| uniform attention, step 1 | 0.650 | 0.491 | 0.297 | 0.082 | 0.197 | 0.375 | 0.498 | 0.390 | 0.398 | 0.275 | 0.456 | 0.509 |
| uniform attention, step 10 | 0.844 | 0.797 | 0.757 | 0.316 | 0.600 | 0.686 | 0.792 | 0.764 | 0.858 | 0.935 | 0.763 | 0.885 |
| uniform attention, step 20 | 0.875 | 0.807 | 0.768 | 0.537 | 0.590 | 0.739 | 0.827 | 0.729 | 0.892 | 0.952 | 0.810 | 0.911 |
| share of logit variance in content×content, step 10 | 0.001 | 0.002 | 0.037 | 0.376 | 0.124 | 0.046 | 0.003 | 0.057 | 0.000 | 0.079 | 0.028 | 0.000 |

**Layer 29**

| row | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | H9 | H10 | H11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights: r90 of the QK product form (of 128) | 2 | 71 | 3 | 80 | 53 | 29 | 62 | 67 | 48 | 1 | 68 | 34 |
| position only, step 1 | 0.167 | 0.082 | 0.116 | 0.095 | 0.274 | 0.093 | 0.135 | 0.122 | 0.045 | 0.033 | 0.509 | 0.079 |
| position only, step 10 | 0.214 | 0.230 | 0.163 | 0.555 | 0.180 | 0.211 | 0.129 | 0.317 | 0.425 | 0.001 | 0.170 | 0.148 |
| position only, step 20 | 0.203 | 0.472 | 0.166 | 0.860 | 0.251 | 0.215 | 0.340 | 0.572 | 0.441 | 0.008 | 0.320 | 0.184 |
| position only, step 20, centers from step 10 | 0.281 | 0.595 | 0.234 | 0.908 | 0.360 | 0.526 | 0.547 | 0.740 | 0.627 | 0.001 | 0.443 | 0.200 |
| all but content×content, step 1 | 0.177 | 0.080 | 0.174 | 0.040 | 0.110 | 0.032 | 0.039 | 0.099 | 0.029 | 0.412 | 0.025 | 0.132 |
| all but content×content, step 10 | 0.191 | 0.216 | 0.200 | 0.528 | 0.163 | 0.127 | 0.086 | 0.331 | 0.411 | 0.143 | 0.133 | 0.294 |
| all but content×content, step 20 | 0.204 | 0.442 | 0.197 | 0.847 | 0.191 | 0.142 | 0.308 | 0.611 | 0.424 | 0.094 | 0.294 | 0.313 |
| uniform attention, step 1 | 0.411 | 0.122 | 0.447 | 0.181 | 0.429 | 0.327 | 0.135 | 0.159 | 0.094 | 0.513 | 0.513 | 0.314 |
| uniform attention, step 10 | 0.882 | 0.377 | 0.886 | 0.649 | 0.771 | 0.826 | 0.308 | 0.384 | 0.669 | 0.889 | 0.251 | 0.871 |
| uniform attention, step 20 | 0.944 | 0.731 | 0.945 | 0.936 | 0.831 | 0.911 | 0.639 | 0.800 | 0.796 | 0.939 | 0.537 | 0.929 |
| share of logit variance in content×content, step 10 | 0.002 | 0.137 | 0.004 | 0.265 | 0.005 | 0.005 | 0.051 | 0.340 | 0.141 | 0.000 | 0.123 | 0.005 |

Reading the four tables (p00, each step separately):

- **The weights predict it.** Heads whose QK product form has r90 ≤ 3 in the
  weights are where position-only logits come closest to the real output:
  layer 0 H1/H4/H5/H11 (0.036–0.065 at steps 10 and 20, 0.082–0.144 at step
  1), layer 28 H0/H8/H11 (0.079–0.148 over the three steps), layer 29 H9
  (0.001–0.033) and H0/H2 (0.116–0.214). The converse does not hold: layer 28
  H1 and H6 (weights r90 28 and 29) are as close (0.069–0.140).
- **Layer 0 has no query×key content interaction.** The content×content term
  holds ≤ 0.7% of the logit variance in every layer-0 head at step 10, and
  dropping it leaves 0.013–0.112 output error (0.009–0.198 at step 20,
  0.029–0.290 at step 1). In H2, H3, H8, H9 position-only is no better than
  uniform attention, but position + key content gives 0.022–0.035
  (`figures/position-L000-*.md`): those heads pick keys by key content alone.
- **Layer 1 is not positional:** 0.200–0.536 at steps 1 and 10; one
  head-step under 0.10 (H4 at step 20, 0.039).
- **The kernels carry across steps in layers 28–29, not in layer 0.** With
  step-10 centers used at step 20: layer 28 H0/H8/H11 0.139/0.145/0.148
  (own centers 0.135/0.128/0.148), layer 29 H9 0.001 (0.008); layer 0
  H1/H4/H5/H11 0.208/0.143/0.193/0.138 against 0.041/0.041/0.049/0.036.

**What these heads do** (`scripts/rank_kernel_probe.py`; p00; one head, one
step per row; the full 10,800 × 10,800 attention matrix of that head; counts
are query tokens, nothing is averaged over queries; errors are
‖ẑ − z‖_F / ‖z‖_F over the stated set of queries):

Three heads are exact one-token shifts:

| layer, head | step | strongest key's modal offset (dt, dh, dw) | queries with that neighbour | of those, it is the strongest key | of those, weight ≥ 0.9 | smallest weight on it | error of a hard gather of V at that offset | position-only error, same queries | position-only error, queries without the neighbour |
|---|---|---|---|---|---|---|---|---|---|
| L28 H8 | 1 | (0, -1, 0): token above, same frame | 10440 | 10440 | 10440 | 1.000 | 0.0000 | 0.0000 | 0.5525 |
| L28 H8 | 10 | (0, -1, 0): token above, same frame | 10440 | 10440 | 10440 | 0.997 | 0.0000 | 0.0000 | 1.5110 |
| L28 H8 | 20 | (0, -1, 0): token above, same frame | 10440 | 10440 | 10440 | 0.989 | 0.0003 | 0.0003 | 1.6453 |
| L28 H11 | 1 | (0, 1, 0): token below, same frame | 10440 | 10440 | 10440 | 0.933 | 0.0006 | 0.0006 | 0.9848 |
| L28 H11 | 10 | (0, 1, 0): token below, same frame | 10440 | 10440 | 10440 | 0.997 | 0.0000 | 0.0000 | 1.7305 |
| L28 H11 | 20 | (0, 1, 0): token below, same frame | 10440 | 10440 | 10440 | 1.000 | 0.0000 | 0.0000 | 2.1294 |
| L29 H9 | 1 | (-1, 0, 0): same site, previous frame | 9900 | 9862 | 9776 | 0.501 | 0.0336 | 0.0336 | 0.0228 |
| L29 H9 | 10 | (-1, 0, 0): same site, previous frame | 9900 | 9900 | 9900 | 0.999 | 0.0000 | 0.0000 | 0.0035 |
| L29 H9 | 20 | (-1, 0, 0): same site, previous frame | 9900 | 9900 | 9900 | 0.992 | 0.0002 | 0.0003 | 0.0349 |

- **Layer 28 H8 copies the token directly above; H11 the token directly
  below; layer 29 H9 the same site one frame earlier.** For every query that
  has such a neighbour it is the strongest key, with weight ≥ 0.989 at steps
  10 and 20, and replacing the whole head by a gather of V at that offset
  changes its output by ≤ 0.0003 (≤ 0.034 at step 1, where H9 is softer).
- The 0.08–0.15 position-only error of H8 and H11 in the tables above comes
  entirely from the 360 edge-row queries that have no such neighbour
  (0.55–2.13 there, ≤ 0.0006 elsewhere). What those queries attend to is
  content-dependent and not explained here.

Softer heads of the same kind: the strongest key is one fixed neighbour for
most or all queries, but with weight well below 1 in most cells, so neither a
hard gather nor the position-only kernel is exact (errors 0.04–0.55; compare
the two error columns per row):

| layer, head | step | strongest key's modal offset (dt, dh, dw) | queries with that neighbour | of those, it is the strongest key | of those, weight ≥ 0.9 | smallest weight on it | error of a hard gather of V at that offset | position-only error, same queries | position-only error, queries without the neighbour |
|---|---|---|---|---|---|---|---|---|---|
| L28 H0 | 1 | (-2, 0, 0): same site, two frames back | 9000 | 9000 | 0 | 0.180 | 0.2412 | 0.0495 | 0.2585 |
| L28 H0 | 10 | (-2, 0, 0): same site, two frames back | 9000 | 9000 | 0 | 0.493 | 0.2221 | 0.0512 | 0.3168 |
| L28 H0 | 20 | (-2, 0, 0): same site, two frames back | 9000 | 9000 | 0 | 0.542 | 0.2335 | 0.0385 | 0.4239 |
| L28 H6 | 1 | (0, 0, -1): left neighbour, same frame | 10440 | 10439 | 0 | 0.131 | 0.5520 | 0.0713 | 0.3235 |
| L28 H6 | 10 | (0, 0, -1): left neighbour, same frame | 10440 | 10440 | 1 | 0.436 | 0.1816 | 0.1177 | 0.5628 |
| L28 H6 | 20 | (0, 0, -1): left neighbour, same frame | 10440 | 10440 | 143 | 0.594 | 0.1760 | 0.0905 | 0.5578 |
| L28 H1 | 1 | (-1, 0, -1): left neighbour, previous frame | 9570 | 9189 | 0 | 0.088 | 0.4061 | 0.0652 | 0.0949 |
| L28 H1 | 10 | (-1, 0, 0): same site, previous frame | 9900 | 8679 | 0 | 0.227 | 0.4544 | 0.1299 | 0.1399 |
| L28 H1 | 20 | (-1, 0, 0): same site, previous frame | 9900 | 8696 | 0 | 0.169 | 0.5412 | 0.1391 | 0.1521 |
| L29 H0 | 1 | (0, 0, 1): right neighbour, same frame | 10440 | 10440 | 0 | 0.206 | 0.2081 | 0.0595 | 1.4538 |
| L29 H0 | 10 | (0, 0, 1): right neighbour, same frame | 10440 | 10440 | 162 | 0.580 | 0.0863 | 0.1237 | 3.8889 |
| L29 H0 | 20 | (0, 0, 1): right neighbour, same frame | 10440 | 10440 | 9654 | 0.831 | 0.0494 | 0.1160 | 4.1620 |
| L29 H2 | 1 | (0, 1, 0): token below, same frame | 10440 | 10440 | 0 | 0.263 | 0.2554 | 0.0571 | 0.8377 |
| L29 H2 | 10 | (0, 1, 0): token below, same frame | 10440 | 10440 | 27 | 0.639 | 0.1175 | 0.1050 | 1.8547 |
| L29 H2 | 20 | (0, 1, 0): token below, same frame | 10440 | 10440 | 3332 | 0.734 | 0.0964 | 0.0973 | 2.2673 |

Layer 0's low-rank heads are fixed local blurs rather than shifts. Keys
effectively attended per query, exp(row entropy), min / median / max over the
10,800 queries at step 10: H1 21 / 88 / 144, H4 4 / 15 / 24, H5 12 / 45 / 70, H11 4 / 11 / 21, H7 235 / 667 / 1118. A hard gather fails there (error
0.85–3.13) while position-only logits give 0.046–0.074
(`figures/kernel-L000-p00-s10.md`).

**Cross-prompt check (p03, step 10).** The same eight edge layers were
captured again for p03 at step 10 only (layers 0–3 and 26–29; the re-run
reproduces the earlier p03 trajectory exactly: layer-0 and layer-29 K spectra
differ by 0.0). Same probe, one head per row, all 10,800 tokens:

| layer, head | weights QK r90 | strongest key's modal offset (dt, dh, dw) | queries with that neighbour | of those, it is the strongest key | of those, weight ≥ 0.9 | smallest weight on it | hard-gather error | position-only error, same queries |
|---|---|---|---|---|---|---|---|---|
| L28 H8 | 1 | (0, -1, 0): token above | 10440 | 10440 | 10440 | 0.995 | 0.0001 | 0.0001 |
| L28 H11 | 1 | (0, 1, 0): token below | 10440 | 10440 | 10440 | 0.999 | 0.0000 | 0.0000 |
| L29 H9 | 1 | (-1, 0, 0): previous frame | 9900 | 9900 | 9900 | 0.998 | 0.0000 | 0.0000 |
| L28 H0 | 1 | (-2, 0, 0): two frames back | 9000 | 9000 | 0 | 0.483 | 0.1881 | 0.0513 |
| L28 H6 | 29 | (0, 0, -1): left neighbour | 10440 | 10440 | 16 | 0.356 | 0.1280 | 0.1013 |
| L28 H1 | 28 | (-1, 0, -1): left neighbour, previous frame | 9570 | 5086 | 0 | 0.091 | 0.2493 | 0.1885 |
| L29 H0 | 2 | (0, 0, 1): right neighbour | 10440 | 10440 | 938 | 0.544 | 0.0605 | 0.0951 |
| L29 H2 | 3 | (0, 1, 0): token below | 10440 | 10440 | 89 | 0.581 | 0.0812 | 0.0789 |
| L27 H11 | 1 | (0, 0, -1): left neighbour | 10440 | 8975 | 2116 | 0.174 | 0.0742 | 0.1293 |
| L27 H9 | 49 | (0, -1, -1): above-left | 10092 | 9852 | 0 | 0.165 | 0.4509 | 0.0875 |
| L27 H6 | 61 | (0, 0, 0): self | 10800 | 6541 | 0 | 0.089 | 0.6607 | 0.1249 |
| L27 H7 | 58 | (0, 0, -1): left neighbour | 10440 | 9765 | 0 | 0.142 | 0.1939 | 0.1444 |
| L2 H3 | 8 | (0, -1, 0): token above | 10440 | 10440 | 144 | 0.384 | 0.2279 | 0.1376 |
| L2 H4 | 30 | (1, 0, 0): next frame | 9900 | 9900 | 969 | 0.423 | 0.2010 | 0.1295 |
| L2 H11 | 9 | (0, 0, -1): left neighbour | 10440 | 10439 | 832 | 0.223 | 0.2983 | 0.1939 |

- **The three exact shift heads are the same on p03:** layer 28 H8 (above),
  H11 (below), layer 29 H9 (previous frame), hard-gather error ≤ 0.0001 for
  every query that has the neighbour. The softer heads keep their offsets,
  except layer 28 H1 (left neighbour in the previous frame here, same site in
  the previous frame on p00 at step 10).
- **Layers 2 and 27 have soft neighbour heads only.** Layer 27 H11, the one
  further rank-1 QK head of the weight scan, prefers the left neighbour for
  8,975 of 10,440 queries (hard-gather error 0.074) — not an exact shift.

Position-only output error with another video's centers (step 10; one head
per cell; first row from the weights):

| layer 0 | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | H9 | H10 | H11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights: r90 of the QK product form | 74 | 2 | 81 | 83 | 2 | 2 | 12 | 36 | 79 | 74 | 67 | 1 |
| p00, own centers | 0.311 | 0.048 | 0.325 | 0.474 | 0.062 | 0.063 | 0.121 | 0.075 | 0.576 | 0.614 | 0.786 | 0.065 |
| p00, centers from p03 | 0.312 | 0.050 | 0.324 | 0.476 | 0.064 | 0.065 | 0.122 | 0.078 | 0.578 | 0.613 | 0.789 | 0.068 |
| p03, own centers | 0.327 | 0.044 | 0.325 | 0.495 | 0.059 | 0.056 | 0.165 | 0.091 | 0.714 | 0.735 | 0.831 | 0.059 |

| layer 28 | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | H9 | H10 | H11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights: r90 of the QK product form | 1 | 28 | 68 | 60 | 59 | 73 | 29 | 64 | 1 | 77 | 58 | 1 |
| p00, own centers | 0.111 | 0.131 | 0.285 | 0.265 | 0.516 | 0.314 | 0.138 | 0.707 | 0.136 | 0.675 | 0.234 | 0.134 |
| p00, centers from p03 | 0.119 | 0.194 | 0.428 | 0.286 | 0.541 | 0.286 | 0.114 | 0.717 | 0.138 | 0.641 | 0.214 | 0.134 |
| p03, own centers | 0.087 | 0.183 | 0.424 | 0.397 | 0.480 | 0.377 | 0.122 | 0.680 | 0.075 | 0.569 | 0.389 | 0.108 |

| layer 29 | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | H9 | H10 | H11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights: r90 of the QK product form | 2 | 71 | 3 | 80 | 53 | 29 | 62 | 67 | 48 | 1 | 68 | 34 |
| p00, own centers | 0.214 | 0.230 | 0.163 | 0.555 | 0.180 | 0.211 | 0.129 | 0.317 | 0.425 | 0.001 | 0.170 | 0.148 |
| p00, centers from p03 | 0.179 | 0.250 | 0.158 | 0.594 | 0.191 | 0.274 | 0.169 | 0.270 | 0.517 | 0.002 | 0.183 | 0.274 |
| p03, own centers | 0.181 | 0.310 | 0.127 | 0.672 | 0.218 | 0.245 | 0.197 | 0.380 | 0.545 | 0.002 | 0.238 | 0.246 |

| layer 1 | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | H9 | H10 | H11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights: r90 of the QK product form | 52 | 49 | 38 | 47 | 33 | 73 | 70 | 59 | 56 | 28 | 63 | 58 |
| p00, own centers | 0.241 | 0.334 | 0.219 | 0.265 | 0.200 | 0.475 | 0.404 | 0.520 | 0.439 | 0.200 | 0.399 | 0.536 |
| p00, centers from p03 | 0.364 | 0.369 | 0.341 | 0.317 | 0.242 | 0.472 | 0.387 | 0.591 | 0.492 | 0.212 | 0.503 | 0.614 |
| p03, own centers | 0.284 | 0.486 | 0.254 | 0.289 | 0.175 | 0.508 | 0.422 | 0.596 | 0.589 | 0.190 | 0.536 | 0.654 |

- **The position-only kernel of the low-rank heads does not depend on the
  video.** Swapping in p03's centers changes the p00 error of layer 0
  H1/H4/H5/H11 by ≤ 0.003 (0.050/0.064/0.065/0.068 against
  0.048/0.062/0.063/0.065) and of layer 28 H0/H8/H11 and layer 29 H9 by
  ≤ 0.008. Heads with high-rank QK weights move more (up to 0.143, layer 28
  H2).

Layers 2, 3, 26, 27, p03 step 10, own centers (first probe of these layers;
p00 has no raw tensors for them):

| layer 2 | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | H9 | H10 | H11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights: r90 of the QK product form | 62 | 71 | 51 | 8 | 30 | 60 | 63 | 23 | 30 | 59 | 70 | 9 |
| position only | 0.708 | 0.726 | 0.414 | 0.156 | 0.188 | 0.640 | 0.785 | 0.235 | 0.227 | 0.485 | 0.421 | 0.209 |
| all but content×content | 0.806 | 0.729 | 0.350 | 0.228 | 0.126 | 0.466 | 0.844 | 0.247 | 0.186 | 0.240 | 0.505 | 0.222 |
| uniform attention | 0.898 | 0.854 | 0.901 | 0.935 | 0.952 | 0.590 | 0.906 | 0.936 | 0.905 | 0.652 | 0.859 | 0.932 |

| layer 3 | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | H9 | H10 | H11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights: r90 of the QK product form | 30 | 70 | 69 | 68 | 65 | 74 | 76 | 26 | 69 | 77 | 69 | 81 |
| position only | 0.218 | 0.615 | 0.490 | 0.840 | 0.609 | 0.787 | 0.836 | 0.274 | 0.658 | 0.706 | 0.796 | 0.545 |
| all but content×content | 0.377 | 0.465 | 0.533 | 0.855 | 0.593 | 0.860 | 0.963 | 0.411 | 0.610 | 0.785 | 0.830 | 0.560 |
| uniform attention | 0.955 | 0.706 | 0.831 | 0.881 | 0.866 | 0.910 | 0.915 | 0.949 | 0.882 | 0.907 | 0.910 | 0.901 |

| layer 26 | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | H9 | H10 | H11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights: r90 of the QK product form | 75 | 75 | 66 | 72 | 81 | 61 | 81 | 65 | 80 | 77 | 44 | 76 |
| position only | 0.668 | 0.424 | 0.665 | 0.518 | 0.487 | 0.510 | 0.617 | 0.543 | 0.717 | 0.659 | 0.158 | 0.763 |
| all but content×content | 0.658 | 0.593 | 0.783 | 0.530 | 0.517 | 0.512 | 0.704 | 0.526 | 1.430 | 0.807 | 0.139 | 0.895 |
| uniform attention | 0.774 | 0.837 | 0.894 | 0.636 | 0.827 | 0.827 | 0.905 | 0.793 | 0.933 | 0.906 | 0.906 | 0.914 |

| layer 27 | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 | H8 | H9 | H10 | H11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights: r90 of the QK product form | 82 | 67 | 58 | 73 | 58 | 70 | 61 | 58 | 61 | 49 | 75 | 1 |
| position only | 0.593 | 0.255 | 0.494 | 0.396 | 0.513 | 0.554 | 0.125 | 0.151 | 0.709 | 0.096 | 0.548 | 0.198 |
| all but content×content | 0.582 | 0.205 | 0.708 | 0.309 | 0.462 | 0.519 | 0.246 | 0.171 | 0.832 | 0.083 | 0.690 | 0.367 |
| uniform attention | 0.785 | 0.790 | 0.909 | 0.816 | 0.606 | 0.728 | 0.904 | 0.910 | 0.911 | 0.909 | 0.830 | 0.935 |

- **The near-positional regime does not extend inward.** In these four
  layers no head is under 0.09: the three closest are layer 27 H9 (0.096), layer 27 H6 (0.125), layer 27 H7 (0.151);
  41 of the 48 heads are at 0.2 or above.

Scope: two prompts at step 10 (p00 also at steps 1 and 20), conditional
branch, layers 0–3 and 26–29 (layers 2, 3, 26, 27 on p03 only). Layers 4–25
other than 15 have no raw tensors.

### 3.7 Second prompt: p00 next to p03

Whole-scan numbers for the two prompts at the three steps both have. Each
column is one prompt at one step, all 30 layers / 360 heads of that forward;
nothing is pooled across the two prompts. Full tables:
`figures/acts-p00-tables.md`, `figures/acts-p03-tables.md`.

| measure (centered, all 10,800 tokens) | p03 step 1 | p00 step 1 | p03 step 10 | p00 step 10 | p03 step 20 | p00 step 20 |
|---|---|---|---|---|---|---|
| attention input x: largest layer r90 (of 1536) | 350 (L18) | 342 (L7) | 433 (L22) | 526 (L22) | 438 (L24) | 412 (L23) |
| joint [K ; V] pre-RoPE: largest layer r90 (of 3072) | 177 (L21) | 170 (L5) | 210 (L21) | 285 (L21) | 213 (L24) | 223 (L21) |
| same, largest layer r99 | 696 | 694 | 745 | 850 | 732 | 765 |
| head outputs z: largest layer r90 (of 1536) | 161 (L2) | 156 (L2) | 203 (L24) | 375 (L24) | 244 (L24) | 315 (L24) |
| heads (of 360) with V r90 ≤ 64 of 128 | 266 | 277 | 137 | 86 | 136 | 97 |
| heads with K pre-RoPE r90 ≤ 64 | 348 | 349 | 359 | 345 | 354 | 350 |
| heads with output z r90 ≤ 64 | 360 | 360 | 352 | 313 | 331 | 310 |
| K post-RoPE across heads, cells with r90 ≤ 4 of 24, high third (t / h / w; of 240 / 210 / 210) | 85 / 128 / 124 | 95 / 131 / 137 | 79 / 120 / 99 | 69 / 126 / 128 | 89 / 152 / 126 | 82 / 153 / 153 |
| same, all middle and low thirds together (of 1260) | 0 | 0 | 0 | 0 | 34 | 6 |

- **The frequency-band result reproduces.** On p00 the post-RoPE cross-head
  collapse is again confined to the high-frequency third at steps 1 and 10 (0
  of 1260 middle/low cells) and almost confined at step 20 (6).
- **Step 1 is nearly prompt-independent** (pure-noise latent; only the text
  differs): 177 vs 170, 266 vs 277, 348 vs 349.
- **Mid-trajectory rank depends on the video.** At step 10, p00 needs up to
  285 directions for a layer's joint [K ; V] against 210 for p03, its head
  outputs up to 375 against 203, and only 86 heads keep V within 64 dims
  against 137. K is the stable part (345 vs 359 heads); V and the outputs are
  what move. This matches §3.4, where V is what fails to transfer.

## 4. Reading across weights and activations

What the scan supports so far (weights: all layers and heads; activations:
two prompts, five and three steps of their trajectories, conditional branch;
probes: the layers listed in §3):

1. **Individual weight matrices are high-rank at every granularity** except a
   few single-coordinate spike heads in layers 28–29. Stacking K and V does
   not help. This matches the "ranks are very high" reports.
2. **The frequency suspicion holds, in a specific form, on both prompts.** In
   the weights, high-frequency pairs are the ones whose two rows are
   near-parallel and whose Q/K product is near rank 1, and the high third's QK
   form is low-rank in 47–115 heads against 2–3 for the other thirds. In the
   activations, the high-frequency pairs are where almost all energy sits in
   the token mean, which RoPE converts into a 2–4-dimensional positional
   pattern shared by a layer's 12 heads.
3. **The activation is far more compressible than the weight in energy terms,
   but that does not make a usable K/V latent.** A layer's joint K+V reached
   90% of its centered energy with ≤ 213 (p03) or ≤ 285 (p00) of 3072
   directions at every captured step, yet a PCA latent fitted on one video
   leaves 15–25% attention-output error on another at 3× compression
   (layer 15, §3.4), and V is the part that does not transfer.
4. **The low-rank QK heads of the weight scan are real, content-free
   operators.** In the last two layers, heads with a rank-1 QK weight form
   copy one fixed neighbour (the token above, the token below, the same site
   one frame earlier) at every captured step of p00 and at step 10 of p03;
   layer 0's low-rank heads are fixed local blurs whose kernel is the same
   for both videos. Mid-network (layer 15) no head is positional
   (§3.5–§3.6).

What it does not establish:

- Anything about prompts p01/p02 or the unconditional branch. The edge-layer
  probes (§3.6) are two prompts at step 10 and one prompt (p00) at steps 1
  and 20.
- That any of this survives in generation. Every test here is one layer's
  attention output with everything else exact; errors compound over 30 layers
  and 20 steps, and the earlier center-replacement benchmark (`handoff.md`
  §11) showed that a good-looking one-layer metric can still wreck a video.
- A usable compression. Plain PCA latents fail the held-out tests (§3.4). An
  output-aware or trained latent is untested here; VideoMLA trains one for
  this model.
- A speed-up from the fixed-offset heads: they are a handful of the 360 heads
  (three exact, a few softer, in the eight edge layers probed), well under
  2% of self-attention compute. Layers 4–25 other than 15 have not been
  probed.
- A split of the *content* by frequency band: the band result above is mostly
  about the position-only term.

Suggested next measurements, in order of value: (a) run `rank_position_probe`
and `rank_kernel_probe` on every layer (needs raw tensors for all 30 layers;
one GPU capture) to count positional heads across the whole network and on
all four prompts; (b) only if (a) finds many: replace them by a gather /
separable kernel in a real generation run and compare videos; (c) for
compression, fit the latent to the attention output rather than to K/V energy
(or read VideoMLA's trained result first) — the plain-PCA route is closed by
§3.4; (d) the same tables on the four archive prompts via
`scripts/rank_activations.py` (Q/K only, minutes, no forward).

Prior work on these observations, including a trained MLA for this same model
(VideoMLA), is summarised in [`RELATED-WORK.md`](RELATED-WORK.md). The ordered
task list for continuing on the GPU host is
[`RANK_SCAN_PLAN.md`](../../docs/plans/RANK_SCAN_PLAN.md).

## 5. Reproduce

```sh
# weights (about 6 minutes on 4 CPU cores, no data needed)
python scripts/rank_weights.py --snapshot "$WAN_SNAPSHOT" --out out/rank-scan/weights-wan.pt
python scripts/rank_report.py weights

# activations: new capture with x, Q, K, V, head outputs, residual stream
python scripts/rank_capture.py encode --prompts p03
python scripts/rank_capture.py run --prompts p03 --steps 1 5 10 15 20   # add --device cuda --dtype bfloat16 on a GPU
python scripts/rank_report.py acts --prompt p03 --step 20
python scripts/rank_report.py steps --prompt p03 --steps 1 5 10 15 20
python scripts/rank_report.py tables --prompt p03 --steps 1 5 10 15 20

# probes on raw tensors (capture with --save-raw <layers> first); one layer per call
python scripts/rank_capture.py run --prompts p00 --steps 1 10 20 --save-raw 0 1 15 28 29
python scripts/rank_center_probe.py --prompt p00 --step 10 --layer 28
python scripts/rank_truncation_probe.py --calib p03:10 --test p00:10 --layer 15
python scripts/rank_position_probe.py --calib p00:10 --test p00:10 --layer 28
python scripts/rank_kernel_probe.py --spec p00:10 --layer 28 --heads 0 8 11

# activations from the existing full-sweep archive (Q/K only, no forward)
python scripts/rank_activations.py --archive out/full-sweep-wan-20261101 --prompts p00 p01 p02 p03 --steps 1 10 20
python scripts/rank_report.py acts --acts out/rank-scan/acts-archive --prompt p00 --step 20
```

Full spectra (`out/rank-scan/weights-wan.pt`, `out/rank-scan/acts/`) are
regenerable and not tracked. Tracked under `figures/`: every PNG, every plotted
cell value (`*-cells.npz`) and per-condition `*-summary.json` with ranges,
extreme cells and the capture validation.
