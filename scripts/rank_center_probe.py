"""Split post-RoPE Q/K of ONE layer into a position-only part and rotated content.

For one prompt, one denoising step, one layer and each head separately, with
c = mean of the pre-RoPE vectors over all video tokens of that forward:

    R(p) k  =  R(p) c  +  R(p) (k - c)
               position-only   rotated content

R(p)c is the same for any video: it depends on the token position and on c
only. The script reports, per head, the share of energy in the position-only
part and the r90/r99 of each part (eigenvalues of the second moment over all
tokens). Input is a raw fp16 capture written by
`rank_capture.py run --save-raw <layer>`; nothing is pooled over heads, layers,
steps or prompts.

  python scripts/rank_center_probe.py --prompt p03 --step 1 --layer 15
"""
import argparse
import json
from pathlib import Path

import torch

from rank_weights import HEADS, DIM, PAIRS, pair_frequencies

ROOT = Path(__file__).resolve().parents[1]


def angles(grid):
    """[N, 64] RoPE angles for a (t, h, w) token grid in Wan's flattening order."""
    t, h, w = torch.meshgrid(*[torch.arange(n, dtype=torch.float64) for n in grid], indexing="ij")
    position = torch.cat([t.reshape(-1, 1).expand(-1, 22), h.reshape(-1, 1).expand(-1, 21), w.reshape(-1, 1).expand(-1, 21)], dim=1)
    return position * pair_frequencies()


def rotate(x, angle):
    a, b = x.reshape(x.shape[0], PAIRS, 2).unbind(-1)
    c, s = angle.cos(), angle.sin()
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).reshape(x.shape[0], -1)


def ranks(x, center):
    if center:
        x = x - x.mean(0)
    e = torch.linalg.eigvalsh(x.T @ x / x.shape[0]).flip(0).clamp_min(0)
    cum = e.cumsum(0) / e.sum()
    return int((cum >= .9 - 1e-12).float().argmax()) + 1, int((cum >= .99 - 1e-12).float().argmax()) + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acts", default="out/rank-scan/acts")
    ap.add_argument("--out", default="out/rank-scan/figures")
    ap.add_argument("--prompt", default="p03")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--layer", type=int, default=15)
    ap.add_argument("--grid", type=int, nargs=3, default=[12, 30, 30])
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    raw = torch.load(ROOT / args.acts / args.prompt / f"step-{args.step:03d}" / f"layer-{args.layer:03d}-raw.pt")
    angle = angles(args.grid)
    rows = []
    for name in ("k", "q"):
        x = raw[name].double().reshape(-1, HEADS, DIM)
        assert x.shape[0] == angle.shape[0]
        for head in range(HEADS):
            pre = x[:, head]
            center = pre.mean(0)
            post, content, position = rotate(pre, angle), rotate(pre - center, angle), rotate(center.expand_as(pre), angle)
            rows.append({"tensor": name, "head": head,
                         "position_only_energy_share": float(center.square().sum() / pre.square().sum(1).mean()),
                         "pre_centered": ranks(pre, True), "post_centered": ranks(post, True),
                         "post_content": ranks(content, False), "post_position_only": ranks(position, False)})
    result = {"prompt": args.prompt, "step": args.step, "layer": args.layer, "tokens": int(angle.shape[0]), "source": "raw fp16 capture, fp64 statistics",
              "scope": "one prompt, one denoising step, one layer; each row is one head; SVD rows are all video tokens; (r90, r99) of 128", "rows": rows}
    out = ROOT / args.out / f"center-probe-{args.prompt}-step{args.step:03d}-layer{args.layer:03d}.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"| tensor | head | position-only energy share | pre-RoPE centered r90/r99 | post-RoPE centered | post-RoPE content R(p)(x−c) | position-only R(p)c |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        f = lambda v: f"{v[0]} / {v[1]}"
        print(f"| {r['tensor'].upper()} | {r['head']} | {r['position_only_energy_share']:.3f} | {f(r['pre_centered'])} | {f(r['post_centered'])} | {f(r['post_content'])} | {f(r['post_position_only'])} |")


if __name__ == "__main__":
    main()
