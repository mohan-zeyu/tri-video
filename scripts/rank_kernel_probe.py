"""Where does one head's attention go? Per-query locality of the real attention. ONE layer.

For each requested head of one layer (one prompt, one denoising step), the
full post-RoPE attention matrix softmax(R(p)q . R(p')k / sqrt(128)) is built
for every query against every key (all video tokens of one forward), and for
every query token the attention mass is summed over four key sets:

    self        the query's own token
    box1        keys within 1 grid cell of the query on all three axes (<= 27 tokens)
    same frame  keys in the query's latent frame (900 tokens on the 12x30x30 grid)
    same site   keys at the query's (h, w) site in any frame (12 tokens)

Nothing is averaged over queries: each cell reports min / median / max over
the query tokens of that head. The same four numbers are also given for the
position-only attention (Q and K replaced by their token means before RoPE),
for which a product of three 1-D kernels is exact.

Fixed-offset test, per head: the modal (dt, dh, dw) offset of the strongest
key over all queries; how many queries have a token at that offset inside the
grid; for how many of those it is the strongest key, and with weight >= 0.9;
and the relative error over exactly those queries of (a) replacing the head by
a hard gather of V at that offset and (b) position-only logits. The
position-only error is also given over the remaining queries (no such
neighbour). Errors are ||z_hat - z||_F / ||z||_F over the stated query set.

  python scripts/rank_kernel_probe.py --spec p00:10 --layer 28 --heads 0 8 11
"""
import argparse
import collections
import json
import math
from pathlib import Path

import torch

from rank_center_probe import angles
from rank_truncation_probe import load, rotate
from rank_weights import DIM

ROOT = Path(__file__).resolve().parents[1]
SETS = ("self", "box1", "same frame", "same site")


def masses(weights, coords, grid, chunk=1200):
    """weights [N, N] rows = queries. Returns {set: [N]} attention mass per query."""
    n = weights.shape[0]
    out = {name: torch.empty(n, dtype=torch.float64) for name in SETS}
    for start in range(0, n, chunk):
        rows = slice(start, min(start + chunk, n))
        delta = (coords[rows, None, :] - coords[None, :, :]).abs()  # [chunk, N, 3]
        w = weights[rows].double()
        out["self"][rows] = (w * (delta.sum(-1) == 0)).sum(1)
        out["box1"][rows] = (w * (delta.max(-1).values <= 1)).sum(1)
        out["same frame"][rows] = (w * (delta[..., 0] == 0)).sum(1)
        out["same site"][rows] = (w * ((delta[..., 1] == 0) & (delta[..., 2] == 0))).sum(1)
    return out


def spread(values):
    return [float(values.min()), float(values.median()), float(values.max())]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acts", default="out/rank-scan/acts")
    ap.add_argument("--out", default="out/rank-scan/figures")
    ap.add_argument("--spec", required=True, help="prompt:step, e.g. p00:10")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--heads", type=int, nargs="+", default=list(range(12)))
    ap.add_argument("--grid", type=int, nargs=3, default=[12, 30, 30])
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    raw = load(ROOT / args.acts, args.spec, args.layer)
    angle = angles(args.grid)
    cos, sin = angle.cos().float(), angle.sin().float()
    t, h, w = args.grid
    coords = torch.stack(torch.meshgrid(torch.arange(t), torch.arange(h), torch.arange(w), indexing="ij"), dim=-1).reshape(-1, 3)
    assert coords.shape[0] == angle.shape[0] == raw["q"].shape[0]
    rows = []
    for head in args.heads:
        cols = slice(head * DIM, (head + 1) * DIM)
        q, k, v = raw["q"][:, cols], raw["k"][:, cols], raw["v"][:, cols]
        row = {"head": head}
        outputs = {}
        for label, qq, kk in (("full", q, k), ("position only", q.mean(0, keepdim=True).expand_as(q), k.mean(0, keepdim=True).expand_as(k))):
            weights = torch.softmax(rotate(qq, cos, sin) @ rotate(kk, cos, sin).T / math.sqrt(DIM), dim=-1)
            row[label] = {name: spread(values) for name, values in masses(weights, coords, args.grid).items()}
            # entropy of each query's attention row, as an effective number of attended keys
            row[label]["effective keys"] = spread(torch.exp(-(weights.double() * weights.double().clamp_min(1e-300).log()).sum(1)))
            outputs[label] = weights @ v
            if label == "full":
                top, index = weights.max(1)
                offsets = coords[index] - coords
        z = outputs["full"]
        best, _ = collections.Counter(map(tuple, offsets.tolist())).most_common(1)[0]
        target = coords + torch.tensor(best)
        exists = ((target >= 0) & (target < torch.tensor(args.grid))).all(1)
        hit = (offsets == torch.tensor(best)).all(1) & exists
        gather = v[(target[:, 0] * h * w + target[:, 1] * w + target[:, 2]).clamp(0, coords.shape[0] - 1)]
        error = lambda a, m: float((a[m] - z[m]).norm() / z[m].norm()) if bool(m.any()) else None
        row["fixed offset"] = {
            "modal offset (dt, dh, dw)": list(best), "queries with that neighbour": int(exists.sum()),
            "of those, strongest key is the neighbour": int(hit.sum()), "of those, weight on it >= 0.9": int((hit & (top >= 0.9)).sum()),
            "smallest weight on it where it is strongest": float(top[hit].min()),
            "hard gather error, queries with neighbour": error(gather, exists),
            "position-only error, queries with neighbour": error(outputs["position only"], exists),
            "position-only error, queries without neighbour": error(outputs["position only"], ~exists),
        }
        rows.append(row)
        print("head", head, "done", flush=True)
    result = {"spec": args.spec, "layer": args.layer, "tokens": int(angle.shape[0]), "grid": args.grid,
              "scope": "one layer, one prompt:step; each row is one head; every query against every key; "
                       "each cell is [min, median, max] over the query tokens of that head of the attention mass on a key set "
                       "(or of exp(row entropy) for 'effective keys')",
              "source": "raw fp16 captures; attention recomputed in fp32", "rows": rows}
    name = f"kernel-L{args.layer:03d}-{args.spec.replace(':', '-s')}"
    (ROOT / args.out / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n")
    cell = lambda v: f"{v[0]:.3f} / {v[1]:.3f} / {v[2]:.3f}"
    count = lambda v: f"{v[0]:.1f} / {v[1]:.1f} / {v[2]:.1f}"
    lines = [f"Layer {args.layer}, {args.spec}. Attention mass per query on a key set: min / median / max over the {angle.shape[0]} query tokens of one head.", "",
             "| head | logits | self | within 1 cell (≤ 27 keys) | same frame (900 keys) | same site, any frame (12 keys) | effective keys exp(entropy) |", "|---|---|---|---|---|---|---|"]
    for row in rows:
        for label in ("full", "position only"):
            m = row[label]
            lines.append(f"| H{row['head']} | {label} | " + " | ".join(cell(m[name]) for name in SETS) + f" | {count(m['effective keys'])} |")
    lines += ["", "Fixed-offset test (one row per head; counts are query tokens; errors are over the stated query set):", "",
              "| head | modal offset (dt, dh, dw) | queries with that neighbour | strongest key is the neighbour | weight on it ≥ 0.9 | smallest weight on it | hard-gather error | position-only error, with neighbour | position-only error, without |", "|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda x: "n/a" if x is None else f"{x:.4f}"
    for row in rows:
        f = row["fixed offset"]
        lines.append(f"| H{row['head']} | {tuple(f['modal offset (dt, dh, dw)'])} | {f['queries with that neighbour']} | {f['of those, strongest key is the neighbour']} | {f['of those, weight on it >= 0.9']} | "
                     f"{f['smallest weight on it where it is strongest']:.3f} | {fmt(f['hard gather error, queries with neighbour'])} | {fmt(f['position-only error, queries with neighbour'])} | {fmt(f['position-only error, queries without neighbour'])} |")
    text = "\n".join(lines) + "\n"
    (ROOT / args.out / f"{name}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
