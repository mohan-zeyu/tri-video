# Rank scan: related work

Collected on 2 December 2026 by a search agent that opened each paper's arXiv
abstract page (full text where marked "full"). The IDs and one-line summaries
below are that agent's readings; they have not been independently re-checked.
Verify a paper before citing it.

## Closest prior work

| Paper | ID | Read | What it reports | Overlap with our scan |
|---|---|---|---|---|
| VideoMLA: Low-Rank Latent KV Cache for Minute-Scale AR Video Diffusion (2026) | arXiv 2605.30351 | full | **Same model (Wan2.1-T2V-1.3B).** Weights only: stacked [W_K; W_V] has 99%-energy rank > 1300 in all 30 layers. Builds MLA with 96 non-RoPE + 32 RoPE channels per head, RoPE kept on the highest-frequency bands (6/5/5 pairs for t/h/w), head-shared positional key. Needs three-stage training; latent 64 hurts quality. | weights high-rank (§2.1); high frequencies special (§2.2) |
| MHA2MLA (2025) | arXiv 2502.14837 | full | Partial RoPE in LLMs: keeping only low-frequency pairs is worst, high-only second worst; uniform and per-head ‖q‖·‖k‖ selection are best. Plain weight SVD; joint [W_k non-RoPE; W_v] beats split. | band selection |
| TransMLA (2025) | arXiv 2502.07864 | full | Activation PCA per RoPE frequency across heads concentrates positional key energy into about one head. Activation PCA is much better than weight PCA. Key norm ≫ value norm, so joint KV PCA needs balancing. | cross-head collapse (§3.2); activations vs weights (§3.1) |
| EliteKV (2025) | arXiv 2503.01586 | full | Greedy per-head RoPE frequency selection; high-frequency heads mostly in shallow layers; needs uptraining. | band structure per head |
| TriAttention (2026) | arXiv 2604.04921 | full | Pre-RoPE Q/K concentration, trig-series logit. LLMs. No rank analysis and no center-plus-residual split. | centers (§3.3) |
| Rotary Offset Features in LLMs (2025) | arXiv 2503.01832 | full | Earlier than TriAttention: large consistently-angled Q/K features in specific rotary pairs, at **low** frequencies. | centers; opposite band |
| Round and Round We Go (2024) | arXiv 2410.06205 | full | Highest frequencies used in first/last layers for positional heads; overall low-frequency preference. No rank analysis. | band structure by layer |
| SALS (2025) | arXiv 2510.24273 | full | Pre-RoPE keys are low-rank; RoPE raises rank and rotates principal axes, so compress pre-RoPE. LLMs, uncentered. | content harder after RoPE (§3.3) |
| Tensor Decomposition of Transformer KV Caches (2026) | arXiv 2609.28029 | abstract | Post-RoPE keys lose 41–64% of compressibility; keys more compressible than values. | same |
| Compressing Transformers: Features Are Low-Rank, but Weights Are Not (2023) | AAAI-23 | abstract | Exactly that statement, on DeiT-B. | §3.1 |
| KQ-SVD (2025) | arXiv 2512.05916 | abstract | The low-rank target should be the K·Qᵀ product, not keys alone; closed form. | QK form (§2.1); task 5 |
| MonarchRT (2026) | arXiv 2602.12271 | full | Wan2.1-1.3B / Self-Forcing attention maps = separable positional term over (w, h, t) + sparse semantic term. States low-rank attention "struggles" (cited, not measured). | position-only term (§3.3) |
| SVD-Cache (2026) | arXiv 2601.07396 | abstract | DiT block features split into a smooth low-rank subspace and a volatile residual across timesteps. | step dependence |

Background, abstract only: Eigen Attention 2408.05646, ASVD 2312.05821, xKV
2503.18893, KV-CoRE 2602.05929, Palu 2407.21118, LoRC 2410.03111, RAP
2602.02599, Untwisting RoPE 2602.05013, RoPeSLR 2605.20659, Forcing-KV
2605.09681, CORAL-KV 2610.12514, TempCache 2602.01801, RACE 2610.28385,
SVD-Attention (Findings of EMNLP 2026).

## Verdict per observation

| Our observation | Status | Notes |
|---|---|---|
| Individual weights and [W_k; W_v] are high-rank | **Known for this exact model** (VideoMLA) | Per-head QK product rank in a video DiT was not found. |
| High-frequency pairs are special in the weights | Partially known | "High frequencies matter, per head" is known. Near-parallel rows inside a rotary pair and QK-product rank by band were not found. |
| Activations are much lower-rank than weights | **Known** in LLMs and ViTs | Not shown for the joint [K; V] of a video DiT. |
| Post-RoPE K = position-only rotated center + rotated content; the first is low-rank, the second gets harder | Partially known | Centers and "post-RoPE is harder to compress" are known separately. The explicit split with a position-only low-rank term was not found. |
| V loses low rank as denoising proceeds | No prior art found | One pixel-diffusion paper (arXiv 2611.34093) reports noise *raising* effective rank of block features — a different quantity pointing the other way. |

## Results that cut against the direction

- VideoMLA reports no training-free conversion; it needs three training stages.
- MonarchRT reports low-rank and top-k approximations of Wan attention maps as insufficient.
- In LLMs the strong rotary features sit at low frequencies (Rotary Offset Features, Round and Round), the opposite band to ours; our high-frequency result may be specific to video DiTs or to the metric.
- MHA2MLA: keeping only high-frequency pairs was worse than uniform or norm-based selection.

## Baselines to use for the truncation experiment (RANK_SCAN_PLAN.md task 5)

- TransMLA: activation PCA per RoPE frequency across heads, plus **balanced** joint KV PCA. Our probe does not rescale K against V before the joint PCA.
- KQ-SVD: optimal when the error metric is the logit or attention output rather than K energy.
- SALS / Eigen Attention / ASVD: calibration-covariance projection of pre-RoPE keys (uncentered; removing the center first is our addition).
- MHA2MLA joint weight SVD: weight-only lower bound.

## Not covered by the search

Within-pair row parallelism; training-free low-rank KV compression for causal
video diffusion (only pruning, quantization, cross-layer prediction and
trained MLA were found); TriAttention applied to vision or diffusion; OV-circuit
rank and rank-collapse literature.
