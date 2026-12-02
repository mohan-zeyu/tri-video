"""Activation spectra from the EXISTING full-sweep archive (no model forward).

Reads out/full-sweep-wan-*/<prompt>/step-XXX/layer-XXX.pt as written by
scripts/full_sweep.py ({"q","k"}: [12 heads, 10800 tokens, 128], bf16, the
normalized pre-RoPE Q/K of the verified conditional branch) plus rope.pt, and
writes the same per-layer spectra files as scripts/rank_capture.py so that
scripts/rank_report.py can plot them.

Only Q/K (pre- and post-RoPE) exist in that archive; V, the attention input
and the head outputs need scripts/rank_capture.py. Each output file is ONE
prompt, ONE denoising step, ONE layer; SVD rows are all 10,800 video tokens.
Nothing is averaged over prompts, steps, layers or heads. The archive is bf16,
so spectrum tails below roughly 1e-5 of the total energy are rounding noise.

  python scripts/rank_activations.py --archive out/full-sweep-wan-20261101 \
      --prompts p00 p01 p02 p03 --steps 1 10 20
"""
import argparse
import json
from pathlib import Path
import time

import torch

from rank_metrics import analyze_layer
from rank_weights import HEADS, DIM

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--out", default="out/rank-scan/acts-archive")
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--steps", type=int, nargs="+", required=True, help="1-based denoising steps")
    ap.add_argument("--layers", type=int, nargs="*")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    archive, dest = ROOT / args.archive, ROOT / args.out
    rope = torch.load(archive / "rope.pt")
    cos, sin = rope["cos"].float(), rope["sin"].float()
    config = json.loads((archive / "config.json").read_text())
    prompts = {p["id"]: p["text"] for p in config["prompts"]}
    for pid in args.prompts:
        for step in args.steps:
            sdir = archive / pid / f"step-{step:03d}"
            info = json.loads((sdir / "step.json").read_text())
            for path in sorted(sdir.glob("layer-[0-9][0-9][0-9].pt")):
                layer = int(path.stem.split("-")[1])
                if args.layers and layer not in args.layers:
                    continue
                target = dest / pid / f"step-{step:03d}" / path.name
                if target.exists():
                    continue
                start = time.time()
                raw = torch.load(path)
                assert raw["metadata"]["branch"] == "conditional" and raw["q"].shape[0] == HEADS and raw["q"].shape[2] == DIM
                tokens = raw["q"].shape[1]
                assert cos.shape[0] == tokens
                # [head, token, 128] -> [token, 1536], the layout of the live modules
                flat = {name: raw[name].float().permute(1, 0, 2).reshape(tokens, HEADS * DIM) for name in ("q", "k")}
                result = analyze_layer(flat, cos, sin)
                result["meta"] = {
                    "prompt_id": pid, "prompt": prompts[pid], "step": step, "steps": config["steps"],
                    "model_timestep": info["forwards"][0]["model_timestep"], "layer": layer, "branch": "conditional (embedding verified by full_sweep.py)",
                    "grid": list(raw["metadata"]["grid"]), "tokens": tokens, "token_selection": "all video tokens of this one forward",
                    "dtype": "bfloat16 archive, fp64 statistics", "device": "archive", "validation": None,
                    "seconds": time.time() - start, "seed": config["seed"], "guidance_scale": config["guidance_scale"], "source": str(path.relative_to(ROOT)),
                }
                target.parent.mkdir(parents=True, exist_ok=True)
                torch.save(result, target)
                print(pid, "step", step, "layer", layer, round(time.time() - start, 1), "s", flush=True)


if __name__ == "__main__":
    main()
