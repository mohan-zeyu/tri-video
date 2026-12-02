"""Singular spectra of every Wan attention projection, at every granularity.

Weights only: no prompt, no token, no denoising step is involved, so nothing
here is an average over data. Every stored number belongs to ONE matrix:

  layer   one whole 1536x1536 projection of one layer (all 12 heads together)
  head    one head's 128x1536 slice (rows for to_q/to_k/to_v, columns for to_out)
  pair    one RoPE 2D pair's 2x1536 slice of one head (self-attention only)
  group   one head's rows restricted to one RoPE axis or frequency third
  xhead   one pair index stacked over the 12 heads of one layer (24x1536)

"g" variants multiply rows by the learned RMSNorm gain (norm_q/norm_k weight).
Wan normalizes across all 1536 Q (or K) coordinates with one per-token scalar,
so diag(gain) @ W is the exact linear map up to that per-token scalar.

Usage:
  python scripts/rank_weights.py --snapshot "$WAN_SNAPSHOT" --out out/rank-scan/weights-wan.pt
"""
import argparse
import glob
import json
import os
from pathlib import Path
import time

import torch
from safetensors import safe_open

HEADS, DIM, PAIRS, WIDTH = 12, 128, 64, 1536
AXIS_DIMS = {"t": 44, "h": 42, "w": 42}
# Pair IDs and frequency thirds exactly as in handoff.md section 4.
GROUPS = {
    "t": range(0, 22), "h": range(22, 43), "w": range(43, 64),
    "t-high": range(0, 8), "t-middle": range(8, 15), "t-low": range(15, 22),
    "h-high": range(22, 29), "h-middle": range(29, 36), "h-low": range(36, 43),
    "w-high": range(43, 50), "w-middle": range(50, 57), "w-low": range(57, 64),
}
RANK_GRID = [8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 640, 768, 896, 1024, 1280, 1536]
THRESHOLDS = [0.5, 0.8, 0.9, 0.95, 0.99]


def pair_frequencies():
    """Angular frequency (rad per latent-grid step) of each of the 64 pairs."""
    out = []
    for dim in AXIS_DIMS.values():
        out.append(1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float64)[: dim // 2] / dim)))
    return torch.cat(out)


def wide_svals(a):
    """Singular values of [..., m, n] with m << n, via the m x m Gram matrix (fp64)."""
    gram = a @ a.transpose(-1, -2)
    return torch.linalg.eigvalsh(gram).flip(-1).clamp_min(0).sqrt()


def product_svals(a, b):
    """Singular values of a.T @ b for a,b = [m, n] row blocks (rank <= m)."""
    ra = torch.linalg.qr(a.transpose(-1, -2), mode="reduced").R
    rb = torch.linalg.qr(b.transpose(-1, -2), mode="reduced").R
    return torch.linalg.svdvals(ra @ rb.transpose(-1, -2))


def rows_by_head(w):
    return w.reshape(HEADS, DIM, WIDTH)


def capture(u, s):
    """Row-energy captured by the leading-r layer-level singular directions.

    u,s come from ONE layer matrix M = U S V^T. For output row i, the squared
    norm of that row of the rank-r truncation is sum_{j<r} U[i,j]^2 s[j]^2.
    Returns per-row cumulative energy [rows, 1536] (not normalized).
    """
    return (u.square() * s.square()).cumsum(-1)


def capture_summary(cum_rows, index):
    """Sum row energies inside each index group, then summarize the curve.

    cum_rows [rows, R]; index = list of row-index tensors. Returns the fraction
    captured at RANK_GRID and the smallest rank reaching each THRESHOLD.
    """
    grid, need = [], []
    for rows in index:
        curve = cum_rows[rows].sum(0)
        frac = curve / curve[-1]
        grid.append(torch.stack([frac[min(r, len(frac)) - 1] for r in RANK_GRID]))
        need.append(torch.stack([(frac >= t - 1e-12).float().argmax() + 1 for t in THRESHOLDS]))
    return torch.stack(grid).float(), torch.stack(need).to(torch.int16)


def pair_row_index():
    """Row indices of every (head, pair) inside a 1536-row Q or K matrix."""
    return [torch.tensor([h * DIM + 2 * f, h * DIM + 2 * f + 1]) for h in range(HEADS) for f in range(PAIRS)]


def head_row_index(offset=0):
    return [offset + torch.arange(h * DIM, (h + 1) * DIM) for h in range(HEADS)]


def analyze_attention(w, self_attention):
    """All spectra for one attention module of one layer. w = dict of fp64 tensors."""
    q, k, v, o = w["to_q.weight"], w["to_k.weight"], w["to_v.weight"], w["to_out.0.weight"]
    gq, gk = w["norm_q.weight"][:, None] * q, w["norm_k.weight"][:, None] * k
    out = {"layer": {}, "head": {}}
    full = {}
    for name, m in (("q", q), ("k", k), ("v", v), ("o", o), ("gq", gq), ("gk", gk)):
        u, s, _ = torch.linalg.svd(m, full_matrices=False)
        full[name] = (u, s)
        out["layer"][name] = s.float()
    # Joint stacks read the same 1536-d input: rank <= 1536.
    ukv, skv, _ = torch.linalg.svd(torch.cat((gk, v)), full_matrices=False)
    out["layer"]["gk+v"] = skv.float()
    out["layer"]["gq+gk"] = torch.linalg.svdvals(torch.cat((gq, gk))).float()
    out["layer"]["gq+gk+v"] = torch.linalg.svdvals(torch.cat((gq, gk, v))).float()

    hq, hk, hv, hgq, hgk = [rows_by_head(m) for m in (q, k, v, gq, gk)]
    ho = o.reshape(WIDTH, HEADS, DIM).permute(1, 2, 0)  # [head, 128, 1536] = columns of to_out
    for name, m in (("q", hq), ("k", hk), ("v", hv), ("o", ho), ("gq", hgq), ("gk", hgk)):
        out["head"][name] = wide_svals(m).float()
    out["head"]["gk+v"] = wide_svals(torch.cat((hgk, hv), dim=1)).float()
    out["head"]["qk-form"] = torch.stack([product_svals(hgq[h], hgk[h]) for h in range(HEADS)]).float()
    out["head"]["ov-form"] = torch.stack([product_svals(ho[h], hv[h]) for h in range(HEADS)]).float()
    out["gain"] = {"q": w["norm_q.weight"].float(), "k": w["norm_k.weight"].float()}
    out["bias_norm_by_head"] = {n: rows_by_head_bias(w[f"to_{n}.bias"]) for n in ("q", "k", "v")}

    # How many layer-level directions does each head need? (layer SVD basis)
    out["head_capture"] = {}
    for name in ("gq", "gk", "v"):
        grid, need = capture_summary(capture(*full[name]), head_row_index())
        out["head_capture"][name] = {"grid": grid, "rank_for_threshold": need}
    cum_kv = capture(ukv, skv)
    for name, offset in (("gk-in-gk+v", 0), ("v-in-gk+v", WIDTH)):
        grid, need = capture_summary(cum_kv, head_row_index(offset))
        out["head_capture"][name] = {"grid": grid, "rank_for_threshold": need}

    if self_attention:
        out["pair"], out["group"], out["xhead"], out["pair_capture"] = {}, {}, {}, {}
        for name, m in (("q", hq), ("k", hk), ("gq", hgq), ("gk", hgk)):
            pairs = m.reshape(HEADS, PAIRS, 2, WIDTH)
            out["pair"][name] = wide_svals(pairs).float()  # [head, pair, 2]
            # same pair index, all 12 heads of this layer: 24 x 1536
            out["xhead"][name] = wide_svals(pairs.permute(1, 0, 2, 3).reshape(PAIRS, 2 * HEADS, WIDTH)).float()
            out["group"][name] = {g: wide_svals(pairs[:, list(ids)].reshape(HEADS, -1, WIDTH)).float() for g, ids in GROUPS.items()}
        pq, pk = [m.reshape(HEADS, PAIRS, 2, WIDTH) for m in (hgq, hgk)]
        out["pair"]["qk-form"] = torch.stack([torch.stack([product_svals(pq[h, f], pk[h, f]) for f in range(PAIRS)]) for h in range(HEADS)]).float()
        out["group"]["qk-form"] = {g: torch.stack([product_svals(pq[h, list(ids)].reshape(-1, WIDTH), pk[h, list(ids)].reshape(-1, WIDTH)) for h in range(HEADS)]).float() for g, ids in GROUPS.items()}
        for name in ("gq", "gk"):
            grid, need = capture_summary(capture(*full[name]), pair_row_index())
            out["pair_capture"][name] = {"grid": grid.reshape(HEADS, PAIRS, -1), "rank_for_threshold": need.reshape(HEADS, PAIRS, -1)}
        grid, need = capture_summary(cum_kv, pair_row_index())
        out["pair_capture"]["gk-in-gk+v"] = {"grid": grid.reshape(HEADS, PAIRS, -1), "rank_for_threshold": need.reshape(HEADS, PAIRS, -1)}
    return out


def rows_by_head_bias(b):
    return b.reshape(HEADS, DIM).norm(dim=-1).float()


def gaussian_reference(seed):
    """Spectra of i.i.d. N(0,1) matrices of the same shapes: one draw each."""
    g = torch.Generator().manual_seed(seed)
    draw = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.float64)
    return {
        "layer_1536x1536": torch.linalg.svdvals(draw(WIDTH, WIDTH)).float(),
        "layer_3072x1536": torch.linalg.svdvals(draw(2 * WIDTH, WIDTH)).float(),
        "layer_4608x1536": torch.linalg.svdvals(draw(3 * WIDTH, WIDTH)).float(),
        "head_128x1536": wide_svals(draw(DIM, WIDTH)).float(),
        "head_256x1536": wide_svals(draw(2 * DIM, WIDTH)).float(),
        "head_form_128": product_svals(draw(DIM, WIDTH), draw(DIM, WIDTH)).float(),
        "pair_2x1536": wide_svals(draw(2, WIDTH)).float(),
        "xhead_24x1536": wide_svals(draw(2 * HEADS, WIDTH)).float(),
        "group_rows": {g: wide_svals(draw(2 * len(ids), WIDTH)).float() for g, ids in GROUPS.items()},
        "seed": seed,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=os.environ.get("WAN_SNAPSHOT"), help="Wan diffusers snapshot directory")
    ap.add_argument("--out", default="out/rank-scan/weights-wan.pt")
    ap.add_argument("--layers", type=int, nargs="*", help="subset of layers (default all)")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    files = sorted(glob.glob(str(Path(args.snapshot) / "transformer" / "*.safetensors")))
    assert files, f"no transformer safetensors under {args.snapshot}"
    where = {}
    for path in files:
        with safe_open(path, "pt") as handle:
            for key in handle.keys():
                where[key] = path

    def load(key):
        with safe_open(where[key], "pt") as handle:
            return handle.get_tensor(key).double()

    config = json.loads((Path(args.snapshot) / "transformer" / "config.json").read_text())
    assert (config["num_attention_heads"], config["attention_head_dim"], config["qk_norm"]) == (HEADS, DIM, "rms_norm_across_heads")
    layers = args.layers if args.layers else list(range(config["num_layers"]))
    names = ["to_q.weight", "to_k.weight", "to_v.weight", "to_out.0.weight", "norm_q.weight", "norm_k.weight", "to_q.bias", "to_k.bias", "to_v.bias"]
    result = {"meta": {
        "model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "snapshot": Path(args.snapshot).name, "layers": layers,
        "heads": HEADS, "head_dim": DIM, "pairs": PAIRS, "groups": {g: list(ids) for g, ids in GROUPS.items()},
        "pair_frequency_rad_per_step": pair_frequencies().float(), "rank_grid": RANK_GRID, "thresholds": THRESHOLDS,
        "precision": "fp32 checkpoint weights, all linear algebra in fp64",
        "scope": "weights only; each spectrum is of one matrix; no data, tokens, prompts or steps; nothing averaged",
        "attn1": "self-attention (3D RoPE on Q/K)", "attn2": "text cross-attention (no RoPE; K/V read text states)",
    }, "attn1": {}, "attn2": {}, "gaussian": gaussian_reference(0)}
    for layer in layers:
        start = time.time()
        for attn in ("attn1", "attn2"):
            weights = {n: load(f"blocks.{layer}.{attn}.{n}") for n in names}
            result[attn][layer] = analyze_attention(weights, attn == "attn1")
        print("layer", layer, round(time.time() - start, 1), "s", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, out)
    print("wrote", out, round(out.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
