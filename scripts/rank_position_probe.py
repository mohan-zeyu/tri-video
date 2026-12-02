"""How much of one head's attention is explained by position alone? ONE layer.

With c_q, c_k the means of a head's pre-RoPE Q and K over all video tokens of
one forward, the logit splits exactly into four terms:

    R(p)q . R(p')k = R(p)c_q . R(p')c_k        position only (same for any video)
                   + R(p)c_q . R(p')(k - c_k)   key content
                   + R(p)(q - c_q) . R(p')c_k   query content
                   + R(p)(q - c_q) . R(p')(k - c_k)

The position-only logit is a sum over the t, h and w rotary pairs, so its
softmax over the full token grid is a product of three 1-D attention kernels.

For each head separately the script replaces the logits by a subset of the
terms, runs softmax and the value product with the true V, and reports the
relative error of the head's output against the full attention,
||z_hat - z||_F / ||z||_F over all video tokens (every query, every key).
Centers come either from the same forward (--calib equal to --test) or from
another prompt:step. Nothing is pooled over heads. Input: raw fp16 captures
from `rank_capture.py run --save-raw`.

  python scripts/rank_position_probe.py --calib p03:5 --test p03:5 --layer 15
"""
import argparse
import json
import math
from pathlib import Path

import torch

from rank_center_probe import angles
from rank_truncation_probe import load, rotate
from rank_weights import HEADS, DIM

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("position only", "position + key content", "position + query content", "all but content-content")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acts", default="out/rank-scan/acts")
    ap.add_argument("--out", default="out/rank-scan/figures")
    ap.add_argument("--calib", required=True, help="prompt:step whose token means are the centers")
    ap.add_argument("--test", required=True)
    ap.add_argument("--layer", type=int, default=15)
    ap.add_argument("--grid", type=int, nargs=3, default=[12, 30, 30])
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    root = ROOT / args.acts
    calib, test = load(root, args.calib, args.layer), load(root, args.test, args.layer)
    angle = angles(args.grid)
    cos, sin = angle.cos().float(), angle.sin().float()
    scale = 1 / math.sqrt(DIM)
    rows = []
    for head in range(HEADS):
        cols = slice(head * DIM, (head + 1) * DIM)
        q, k, v = test["q"][:, cols], test["k"][:, cols], test["v"][:, cols]
        cq, ck = calib["q"][:, cols].mean(0), calib["k"][:, cols].mean(0)
        qr, kr = rotate(q, cos, sin), rotate(k, cos, sin)
        cqr, ckr = rotate(cq.expand_as(q), cos, sin), rotate(ck.expand_as(k), cos, sin)
        full = qr @ kr.T * scale
        position = cqr @ ckr.T * scale
        with_key = cqr @ kr.T * scale      # position + key content
        with_query = qr @ ckr.T * scale    # position + query content
        reference = torch.softmax(full, -1) @ v
        logits = {"position only": position, "position + key content": with_key, "position + query content": with_query,
                  "all but content-content": with_key + with_query - position}
        row = {"head": head,
               "q_center_energy_share": float(cq.square().sum() / q.square().sum(1).mean()),
               "k_center_energy_share": float(ck.square().sum() / k.square().sum(1).mean()),
               # how much of the logit variance (over all query-key pairs of this head) each approximation leaves unexplained
               "logit_residual_variance_share": {n: float((full - l).var() / full.var()) for n, l in logits.items()},
               "output_relative_error": {n: float((torch.softmax(l, -1) @ v - reference).norm() / reference.norm()) for n, l in logits.items()},
               "uniform_attention_error": float((v.mean(0, keepdim=True) - reference).norm() / reference.norm())}
        rows.append(row)
        print("head", head, "done", flush=True)
    result = {"calibration": args.calib, "test": args.test, "layer": args.layer, "tokens": int(angle.shape[0]),
              "scope": "one layer, one test prompt:step; each row is one head; every query against every key; centers are token means of the calibration prompt:step",
              "source": "raw fp16 captures, fp32 arithmetic", "rows": rows}
    name = f"position-L{args.layer:03d}-calib-{args.calib.replace(':', '-s')}-test-{args.test.replace(':', '-s')}"
    (ROOT / args.out / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n")
    lines = [f"Layer {args.layer}, centers from {args.calib}, evaluated on {args.test}. Relative error of each head's attention output, all {angle.shape[0]} tokens.", "",
             "| logits used | " + " | ".join(f"H{h}" for h in range(HEADS)) + " |", "|---|" + "---|" * HEADS]
    for n in VARIANTS:
        lines.append(f"| {n} | " + " | ".join(f"{r['output_relative_error'][n]:.3f}" for r in rows) + " |")
    lines.append("| uniform attention (mean of V) | " + " | ".join(f"{r['uniform_attention_error']:.3f}" for r in rows) + " |")
    lines += ["", "Share of the logit variance (all query-key pairs of one head) NOT explained:", "",
              "| logits used | " + " | ".join(f"H{h}" for h in range(HEADS)) + " |", "|---|" + "---|" * HEADS]
    for n in VARIANTS:
        lines.append(f"| {n} | " + " | ".join(f"{r['logit_residual_variance_share'][n]:.3f}" for r in rows) + " |")
    text = "\n".join(lines) + "\n"
    (ROOT / args.out / f"{name}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
