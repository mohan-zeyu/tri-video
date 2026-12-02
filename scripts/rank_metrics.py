"""Activation spectra for ONE prompt, ONE denoising step, ONE layer.

Every spectrum is the eigenvalue list of a second-moment matrix
(1/N) X^T X whose N rows are ALL video tokens of that single forward
(singular values of X are sqrt(N * eigenvalue)). The token dimension is the
sample dimension of the SVD; nothing is pooled over prompts, steps, layers
or heads here. "centered" subtracts the mean over those same N tokens first
(the TriAttention center, for Q/K), so it is the spectrum of the covariance.

Granularities (matching scripts/rank_weights.py):
  layer  all 1536 coordinates of the layer            [N, 1536]
  head   one head's 128 coordinates                   [N, 128]
  group  one head, one RoPE axis or frequency third   [N, 2*pairs]
  pair   one head, one RoPE 2D pair                   [N, 2]
  xhead  one pair index over the 12 heads             [N, 24]

Tensors: x = attn1 input (after norm1 + timestep modulation), h = block input
residual stream, q/k = norm_q/norm_k outputs immediately before RoPE,
qr/kr = the same after 3D RoPE, v = to_v output, z = per-head attention output
before to_out, o = attn1 output after to_out.
"""
import torch

from rank_weights import GROUPS, HEADS, DIM, PAIRS, RANK_GRID, THRESHOLDS, WIDTH

HEAD_GRID = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
HEAD_TENSORS = ("q", "k", "qr", "kr", "v", "z")
ROPE_TENSORS = ("q", "k", "qr", "kr")


def rotate(x, cos, sin):
    """[N, 1536] with [N, 64] per-pair angles shared by the 12 heads -> RoPE output (fp64)."""
    a, b = x.reshape(x.shape[0], HEADS, PAIRS, 2).unbind(-1)
    c, s = cos[:, None], sin[:, None]
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).reshape(x.shape[0], -1)


def moments(x):
    """Second moment over all N token rows and the token mean, fp64."""
    x = x.double()
    return x.T @ x / x.shape[0], x.mean(0)


def desc(m):
    return torch.linalg.eigvalsh(m).flip(-1).clamp_min(0)


def desc_vectors(m):
    values, vectors = torch.linalg.eigh(m)
    return values.flip(-1).clamp_min(0), vectors.flip(-1)


def both(m2, mean):
    """Eigenvalues of the uncentered second moment and of the covariance."""
    return {"eig": desc(m2).float(), "eig_centered": desc(m2 - mean[..., :, None] * mean[..., None, :]).float()}


def head_blocks(m2, mean):
    idx = torch.arange(WIDTH).reshape(HEADS, DIM)
    return m2[idx[:, :, None], idx[:, None, :]], mean[idx]


def captured(m, groups, grid):
    """Energy of coordinate groups captured by the leading eigenvectors of m.

    m = one [D, D] moment matrix. For coordinate i the energy m[i, i] splits as
    sum_j vec[i, j]^2 * val[j]; keep the leading r terms. Returns, for every
    group of coordinates, the captured fraction at each rank in `grid` and the
    smallest rank reaching each THRESHOLD.
    """
    values, vectors = desc_vectors(m)
    cumulative = (vectors.square() * values).cumsum(-1)
    fractions, needs = [], []
    for rows in groups:
        curve = cumulative[rows].sum(0)
        frac = curve / curve[-1].clamp_min(1e-300)
        fractions.append(torch.stack([frac[min(r, len(frac)) - 1] for r in grid]))
        needs.append(torch.stack([(frac >= t - 1e-12).float().argmax() + 1 for t in THRESHOLDS]))
    return torch.stack(fractions).float(), torch.stack(needs).to(torch.int16)


def pair_rows_in_head():
    return [torch.tensor([2 * f, 2 * f + 1]) for f in range(PAIRS)]


def pair_rows_in_layer(offset=0):
    return [offset + torch.tensor([h * DIM + 2 * f, h * DIM + 2 * f + 1]) for h in range(HEADS) for f in range(PAIRS)]


def analyze_layer(tensors, cos=None, sin=None):
    """tensors: name -> [N, 1536] for one prompt/step/layer. cos, sin: [N, 64]."""
    data = {name: value.double() for name, value in tensors.items()}
    tokens = next(iter(data.values())).shape[0]
    if cos is not None:
        for name in ("q", "k"):
            if name in data:
                data[name + "r"] = rotate(data[name], cos.double(), sin.double())
    out = {"tokens": tokens, "layer": {}, "head": {}, "pair": {}, "group": {}, "xhead": {},
           "pair_capture_head": {}, "pair_capture_layer": {}, "head_capture_layer": {}}
    stats = {}
    for name, x in data.items():
        m2, mean = moments(x)
        stats[name] = (m2, mean)
        cov = m2 - mean[:, None] * mean[None, :]
        out["layer"][name] = both(m2, mean)
        out["layer"][name]["mean_energy_fraction"] = float(mean.square().sum() / m2.diagonal().sum())
        if name not in HEAD_TENSORS:
            continue
        hm2, hmean = head_blocks(m2, mean)
        hcov = hm2 - hmean[:, :, None] * hmean[:, None, :]
        out["head"][name] = both(hm2, hmean)
        out["head"][name]["mean_energy_fraction"] = (hmean.square().sum(-1) / hm2.diagonal(dim1=-2, dim2=-1).sum(-1)).float()
        heads = [torch.arange(h * DIM, (h + 1) * DIM) for h in range(HEADS)]
        out["head_capture_layer"][name] = {}
        for label, matrix in (("uncentered", m2), ("centered", cov)):
            grid, need = captured(matrix, heads, RANK_GRID)
            out["head_capture_layer"][name][label] = {"grid": grid, "rank_for_threshold": need}
        if name not in ROPE_TENSORS:
            continue
        pm2 = hm2.reshape(HEADS, PAIRS, 2, PAIRS, 2)
        idx = torch.arange(PAIRS)
        pm2 = pm2[:, idx, :, idx, :].permute(1, 0, 2, 3)  # [head, pair, 2, 2]
        pmean = hmean.reshape(HEADS, PAIRS, 2)
        pair_norm = x.reshape(tokens, HEADS, PAIRS, 2).norm(dim=-1).mean(0)
        out["pair"][name] = both(pm2, pmean)
        out["pair"][name]["energy"] = pm2.diagonal(dim1=-2, dim2=-1).sum(-1).float()
        out["pair"][name]["mrl"] = (pmean.norm(dim=-1) / pair_norm.clamp_min(1e-300)).float()
        out["group"][name] = {}
        for group, ids in GROUPS.items():
            coords = torch.tensor([c for f in ids for c in (2 * f, 2 * f + 1)])
            out["group"][name][group] = both(hm2[:, coords[:, None], coords[None, :]], hmean[:, coords])
        xm2, xmean = [], []
        for f in range(PAIRS):
            coords = torch.tensor([h * DIM + 2 * f + c for h in range(HEADS) for c in (0, 1)])
            xm2.append(m2[coords[:, None], coords[None, :]])
            xmean.append(mean[coords])
        out["xhead"][name] = both(torch.stack(xm2), torch.stack(xmean))
        out["pair_capture_head"][name], out["pair_capture_layer"][name] = {}, {}
        for label, blocks, matrix in (("uncentered", hm2, m2), ("centered", hcov, cov)):
            per_head = [captured(blocks[h], pair_rows_in_head(), HEAD_GRID) for h in range(HEADS)]
            out["pair_capture_head"][name][label] = {"grid": torch.stack([g for g, _ in per_head]), "rank_for_threshold": torch.stack([n for _, n in per_head])}
            grid, need = captured(matrix, pair_rows_in_layer(), RANK_GRID)
            out["pair_capture_layer"][name][label] = {"grid": grid.reshape(HEADS, PAIRS, -1), "rank_for_threshold": need.reshape(HEADS, PAIRS, -1)}

    # Attention logits of one head are Qr Kr^T (N x N, rank <= 128). Its nonzero
    # squared singular values are the eigenvalues of (Qr^T Qr)(Kr^T Kr).
    # Softmax over keys ignores any per-query constant, so subtracting the
    # token-mean key ("k centered") leaves the attention weights unchanged.
    for qn, kn, label in (("qr", "kr", "post-rope"), ("q", "k", "pre-rope")):
        if qn in stats and kn in stats:
            (qm2, _), (km2, kmean) = head_blocks(*stats[qn]), head_blocks(*stats[kn])
            kcov = km2 - kmean[:, :, None] * kmean[:, None, :]
            out["head"]["logit-" + label] = {
                "sv2": torch.linalg.eigvals(qm2 @ km2).real.sort(-1, descending=True).values.clamp_min(0).float(),
                "sv2_k_centered": torch.linalg.eigvals(qm2 @ kcov).real.sort(-1, descending=True).values.clamp_min(0).float(),
            }

    # Joint K+V latent (what an MLA-style shared compression would have to hold).
    for kn in ("k", "kr"):
        if kn in data and "v" in data:
            joint = torch.cat((data[kn], data["v"]), dim=1)
            m2, mean = moments(joint)
            cov = m2 - mean[:, None] * mean[None, :]
            name = kn + "+v"
            out["layer"][name] = both(m2, mean)
            hk = torch.arange(WIDTH).reshape(HEADS, DIM)
            hkv = torch.cat((hk, hk + WIDTH), dim=1)
            out["head"][name] = both(m2[hkv[:, :, None], hkv[:, None, :]], mean[hkv])
            out["pair_capture_layer"][name] = {}
            out["head_capture_layer"][name] = {}
            for label, matrix in (("uncentered", m2), ("centered", cov)):
                values, vectors = desc_vectors(matrix)
                cumulative = (vectors.square() * values).cumsum(-1)

                def summarize(groups):
                    fractions, needs = [], []
                    for rows in groups:
                        curve = cumulative[rows].sum(0)
                        frac = curve / curve[-1].clamp_min(1e-300)
                        fractions.append(torch.stack([frac[min(r, len(frac)) - 1] for r in RANK_GRID]))
                        needs.append(torch.stack([(frac >= t - 1e-12).float().argmax() + 1 for t in THRESHOLDS]))
                    return torch.stack(fractions).float(), torch.stack(needs).to(torch.int16)

                grid, need = summarize(pair_rows_in_layer())
                out["pair_capture_layer"][name][label] = {"grid": grid.reshape(HEADS, PAIRS, -1), "rank_for_threshold": need.reshape(HEADS, PAIRS, -1)}
                kgrid, kneed = summarize([torch.arange(h * DIM, (h + 1) * DIM) for h in range(HEADS)])
                vgrid, vneed = summarize([WIDTH + torch.arange(h * DIM, (h + 1) * DIM) for h in range(HEADS)])
                out["head_capture_layer"][name][label] = {"k_grid": kgrid, "k_rank_for_threshold": kneed, "v_grid": vgrid, "v_rank_for_threshold": vneed}
    return out
