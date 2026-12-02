"""Does a low-rank [K ; V] latent preserve the attention output? ONE layer.

For one layer, take the joint pre-RoPE [K ; V] activation (N x 3072, all
heads) of a CALIBRATION condition (one prompt, one denoising step), compute
its token mean m and the principal directions U of its covariance, and
compress a TEST condition (one prompt, one step) to rank r:

    [K ; V]_hat = m + ([K ; V]_test - m) U_r U_r^T

Then run the real attention of that layer with the true test Q:
z_hat = softmax(R(p)q . R(p)k_hat / sqrt(128)) v_hat, per head, every query
against every key, and compare with the reference z computed the same way
from the uncompressed tensors. Because m is added back exactly, the
position-only term R(p)m of K is kept exactly.

Reported per head (never pooled over heads):
    relative error  ||z_hat - z||_F / ||z||_F   over all video tokens
Variants: "k+v" compresses both, "k only" keeps V exact, "v only" keeps K
exact. Inputs are raw fp16 captures from `rank_capture.py run --save-raw`.

  python scripts/rank_truncation_probe.py --calib p03:1 --test p03:5 --layer 15
"""
import argparse
import json
import math
from pathlib import Path

import torch

from rank_center_probe import angles
from rank_weights import HEADS, DIM, PAIRS, WIDTH

ROOT = Path(__file__).resolve().parents[1]


def load(root, spec, layer):
    prompt, step = spec.split(":")
    raw = torch.load(root / prompt / f"step-{int(step):03d}" / f"layer-{layer:03d}-raw.pt")
    return {name: raw[name].float() for name in ("q", "k", "v", "z")}


def rotate(x, cos, sin):
    """[N, 128] one head, [N, 64] angles."""
    a, b = x.reshape(x.shape[0], PAIRS, 2).unbind(-1)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).reshape(x.shape[0], -1)


def attend(q, k, v, cos, sin, head):
    """Per-head attention output [N, 128]; one head at a time to bound memory."""
    cols = slice(head * DIM, (head + 1) * DIM)
    logits = rotate(q[:, cols], cos, sin) @ rotate(k[:, cols], cos, sin).T / math.sqrt(DIM)
    return torch.softmax(logits, dim=-1) @ v[:, cols]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acts", default="out/rank-scan/acts")
    ap.add_argument("--out", default="out/rank-scan/figures")
    ap.add_argument("--calib", required=True, help="prompt:step whose statistics define the latent, e.g. p03:1")
    ap.add_argument("--test", required=True, help="prompt:step that is compressed and evaluated")
    ap.add_argument("--layer", type=int, default=15)
    ap.add_argument("--ranks", type=int, nargs="+", default=[64, 128, 256, 512, 1024])
    ap.add_argument("--grid", type=int, nargs=3, default=[12, 30, 30])
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    root = ROOT / args.acts
    calib, test = load(root, args.calib, args.layer), load(root, args.test, args.layer)
    angle = angles(args.grid)
    cos, sin = angle.cos().float(), angle.sin().float()

    joint = torch.cat((calib["k"], calib["v"]), dim=1).double()
    mean = joint.mean(0)
    centered = joint - mean
    values, vectors = torch.linalg.eigh(centered.T @ centered / centered.shape[0])
    values, vectors = values.flip(0).clamp_min(0), vectors.flip(1)
    target = torch.cat((test["k"], test["v"]), dim=1).double() - mean  # test tokens around the CALIBRATION mean
    total_k, total_v = target[:, :WIDTH].square().sum(), target[:, WIDTH:].square().sum()

    reference = [attend(test["q"], test["k"], test["v"], cos, sin, h) for h in range(HEADS)]
    norm = [float(z.norm()) for z in reference]
    # Floor: how far the recomputation from fp16 storage is from the module's own captured output.
    floor = [float((reference[h] - test["z"][:, h * DIM:(h + 1) * DIM]).norm() / test["z"][:, h * DIM:(h + 1) * DIM].norm()) for h in range(HEADS)]
    rows = []
    for rank in args.ranks:
        basis = vectors[:, :rank]
        approx = (target @ basis) @ basis.T
        residual = target - approx
        k_hat, v_hat = (approx[:, :WIDTH] + mean[:WIDTH]).float(), (approx[:, WIDTH:] + mean[WIDTH:]).float()
        row = {"rank": rank, "of": 2 * WIDTH,
               "calibration_energy_fraction": float(values[:rank].sum() / values.sum()),
               "test_k_energy_fraction": float(1 - residual[:, :WIDTH].square().sum() / total_k),
               "test_v_energy_fraction": float(1 - residual[:, WIDTH:].square().sum() / total_v), "relative_error_by_head": {}}
        for label, k, v in (("k+v", k_hat, v_hat), ("k only", k_hat, test["v"]), ("v only", test["k"], v_hat)):
            row["relative_error_by_head"][label] = [float((attend(test["q"], k, v, cos, sin, h) - reference[h]).norm() / norm[h]) for h in range(HEADS)]
        rows.append(row)
        print("rank", rank, "done", flush=True)

    result = {"calibration": args.calib, "test": args.test, "layer": args.layer, "tokens": int(angle.shape[0]),
              "scope": "one layer; latent statistics from the calibration prompt:step, evaluated on the test prompt:step; every query against every key; "
                       "one error per head over all video tokens; energy fractions are of the test tokens centered on the calibration mean",
              "source": "raw fp16 captures; reference attention recomputed in fp32 from the same fp16 tensors",
              "fp16_recompute_error_by_head": floor, "rows": rows}
    name = f"truncation-L{args.layer:03d}-calib-{args.calib.replace(':', '-s')}-test-{args.test.replace(':', '-s')}"
    (ROOT / args.out / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n")
    lines = [f"Layer {args.layer}, latent from {args.calib}, evaluated on {args.test}. Relative error of each head's attention output, all {angle.shape[0]} tokens.", "",
             "| rank of 3072 | K energy kept | V energy kept | variant | " + " | ".join(f"H{h}" for h in range(HEADS)) + " |", "|---|---|---|---|" + "---|" * HEADS]
    for row in rows:
        for label, errors in row["relative_error_by_head"].items():
            lines.append(f"| {row['rank']} | {row['test_k_energy_fraction']:.3f} | {row['test_v_energy_fraction']:.3f} | {label} | " + " | ".join(f"{e:.3f}" for e in errors) + " |")
    lines.append("| fp16 recompute floor | | | | " + " | ".join(f"{e:.4f}" for e in floor) + " |")
    text = "\n".join(lines) + "\n"
    (ROOT / args.out / f"{name}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
