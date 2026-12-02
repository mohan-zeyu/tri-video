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
| Prompt / step | n/a | **p03** (red toy car), steps listed in §3; conditional branch only, verified against the supplied text embedding on every transformer call |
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

## 3. Activations — prompt p03, real trajectory

Status: **one prompt (p03), five denoising steps analysed** — steps 1, 5, 10,
15, 20 of 20 (model timesteps 999, 923, 786, 563, 138), every layer. Each step
is reported separately; nothing is pooled across steps. Step 1 has a pure-noise
latent input. Other prompts and the unconditional branch are not covered.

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
leaves 16–24%. A held-out *prompt* at the same step has not been tested. Layer 15
is also among the highest-rank layers of the scan. Full tables with the
K-only and V-only variants: `figures/truncation-L015-*.md`.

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
positional. Layers 0–1 and 27–29, where the weights have rank-1–2 QK forms,
have not been tested (raw tensors were saved for layer 15 only).

## 4. Reading across weights and activations

What the scan supports so far (weights: all layers and heads; activations:
one prompt, five steps of its trajectory, conditional branch):

1. **Individual weight matrices are high-rank at every granularity** except a
   few single-coordinate spike heads in layers 28–29. Stacking K and V does
   not help. This matches the "ranks are very high" reports.
2. **The frequency suspicion holds, in a specific form.** In the weights,
   high-frequency pairs are the ones whose two rows are near-parallel and
   whose Q/K product is near rank 1, and the high third's QK form is low-rank
   in 47–115 heads against 2–3 for the other thirds. In the activations, the
   high-frequency pairs are where almost all energy sits in the token mean,
   which RoPE converts into a 2–4-dimensional positional pattern shared by a
   layer's 12 heads.
3. **The activation is far more compressible than the weight in energy terms,
   but §3.4 shows that energy is a poor guide.** The joint
   K+V activation of a layer reached 90% of its centered energy with ≤ 177 of
   3072 directions at step 1 and ≤ 213 at every later captured step.

What it does not establish:

- Anything about other prompts or the unconditional branch (a second prompt,
  p00, is being captured).
- That truncating to r90 or r99 preserves attention outputs or video quality.
  The one-layer test in §3.4 says it does not for a plain PCA latent.
  Energy fractions of Q/K are not logit or softmax errors; the earlier
  center-replacement benchmark (`handoff.md` §11) showed that an approximation
  which looks good on a concentration metric can still wreck generation.
- A split of the *content* by frequency band: the band result above is mostly
  about the position-only term. Whether the token-specific remainder is more
  compressible in some bands needs the centered, band-restricted spectra read
  for later steps (`figures/acts-*-thirds-k.png` is the pre-RoPE version).

Suggested next measurements, in order of value for the MLA idea: (a) the same
tables on the four archive prompts via
`scripts/rank_activations.py` (Q/K only, minutes, no forward); (b) the rank of
the *content* part with the center removed, per band and jointly for K+V,
across steps; (c) an activation-weighted factorization of `[W_k ; W_v]`
(SVD of W·Σ_x^{1/2} with Σ_x from `x`) with the attention-output error
measured directly, since that is the quantity MLA conversion papers optimize.

Prior work on these observations, including a trained MLA for this same model
(VideoMLA), is summarised in [`RELATED-WORK.md`](RELATED-WORK.md). The ordered
task list for continuing on the GPU host is
[`RANK_SCAN_PLAN.md`](../../RANK_SCAN_PLAN.md).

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

# activations from the existing full-sweep archive (Q/K only, no forward)
python scripts/rank_activations.py --archive out/full-sweep-wan-20261101 --prompts p00 p01 p02 p03 --steps 1 10 20
python scripts/rank_report.py acts --acts out/rank-scan/acts-archive --prompt p00 --step 20
```

Full spectra (`out/rank-scan/weights-wan.pt`, `out/rank-scan/acts/`) are
regenerable and not tracked. Tracked under `figures/`: every PNG, every plotted
cell value (`*-cells.npz`) and per-condition `*-summary.json` with ranges,
extreme cells and the capture validation.
