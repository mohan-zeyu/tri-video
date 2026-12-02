"""Real-prompt Wan trajectories with per-layer activation spectra (rank scan).

Same generation protocol as scripts/full_sweep.py (configs/full_sweep_wan.json:
45 frames, 480x480 -> 12x30x30 = 10,800 video tokens, 20 steps, CFG 5, seed 0),
conditional branch only, verified against the supplied text embedding on every
transformer call. Unlike the full sweep this also captures the attention input,
V, the per-head attention output and the residual stream.

Each output file is ONE prompt, ONE denoising step, ONE layer; its spectra use
all video tokens of that forward as SVD rows (see scripts/rank_metrics.py).
Nothing is averaged over prompts, steps, layers or heads.

Two stages, so the text encoder and the transformer never share memory:
  python scripts/rank_capture.py encode --prompts p00 p03
  python scripts/rank_capture.py run --prompts p03 --steps 1 10 20
"""
import argparse
import glob
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from rank_metrics import analyze_layer
from rank_weights import HEADS, DIM

ROOT = Path(__file__).resolve().parents[1]


def snapshot_dir(args, cfg):
    if args.snapshot:
        return Path(args.snapshot)
    cache = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub" / ("models--" + cfg["model"].replace("/", "--"))
    return cache / "snapshots" / (cache / "refs/main").read_text().strip()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def encode(args, cfg, snapshot, dest):
    """UMT5 encoding. Weights are held in bf16; with --blockwise-fp32 each
    encoder block is cast to fp32 only while it runs (fits 16 GB CPU RAM)."""
    from diffusers import WanPipeline
    from transformers import UMT5EncoderModel
    encoder = UMT5EncoderModel.from_pretrained(str(snapshot), subfolder="text_encoder", torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
    if args.device == "cpu":
        def before(module, inputs, kwargs):
            module.float()
            cast = lambda v: v.float() if torch.is_tensor(v) and v.is_floating_point() else v
            return tuple(cast(v) for v in inputs), {k: cast(v) for k, v in kwargs.items()}

        def after(module, inputs, output):
            module.to(torch.bfloat16)

        for block in encoder.encoder.block:
            block.register_forward_pre_hook(before, with_kwargs=True)
            block.register_forward_hook(after)
        encoder.encoder.final_layer_norm.float()
    else:
        encoder.to(args.device)
    pipe = WanPipeline.from_pretrained(str(snapshot), text_encoder=encoder, transformer=None, vae=None)
    for prompt in cfg["prompts"]:
        if prompt["id"] not in args.prompts:
            continue
        start = time.time()
        pos, neg = pipe.encode_prompt(prompt=prompt["text"], negative_prompt=cfg["negative_prompt"], do_classifier_free_guidance=True,
                                      device=args.device, num_videos_per_prompt=1, max_sequence_length=512)
        assert not torch.equal(pos, neg) and torch.isfinite(pos.float()).all()
        save(dest / prompt["id"] / "text-embeddings.pt", {"positive": pos.cpu(), "negative": neg.cpu(), "prompt": prompt,
             "encoder": "UMT5 bf16 weights; fp32 block arithmetic on CPU; output rounded to bf16 as in WanPipeline"})
        print(prompt["id"], "encoded", tuple(pos.shape), round(time.time() - start, 1), "s", flush=True)


def run(args, cfg, snapshot, dest):
    from diffusers import WanPipeline
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    pipe = WanPipeline.from_pretrained(str(snapshot), text_encoder=None, tokenizer=None, vae=None, torch_dtype=dtype).to(args.device)
    pipe.set_progress_bar_config(disable=True)
    model = pipe.transformer
    layers = len(model.blocks)
    assert (layers, model.config.num_attention_heads, model.config.attention_head_dim) == (30, HEADS, DIM)
    capture_layers = args.layers if args.layers else list(range(layers))
    capture_steps = set(args.steps)
    for pid in args.prompts:
        pdir = dest / pid
        emb = torch.load(pdir / "text-embeddings.pt")
        pos, neg = emb["positive"].to(args.device, dtype), emb["negative"].to(args.device, dtype)
        state = {"step": 0, "active": False, "calls": 0, "box": {}, "freqs": None, "grid": None, "start": time.time()}
        handles = []

        def start_forward(module, inputs, kwargs):
            seen = kwargs["encoder_hidden_states"]
            branch = "conditional" if torch.equal(seen, pos) else "unconditional" if torch.equal(seen, neg) else None
            assert branch == ("conditional" if state["calls"] % 2 == 0 else "unconditional"), (branch, state["calls"])
            state["calls"] += 1
            state["active"] = branch == "conditional" and (state["step"] + 1) in capture_steps
            state["timestep"] = float(kwargs["timestep"][0])
            lat, patch = kwargs["hidden_states"], model.config.patch_size
            state["grid"] = tuple(int(lat.shape[i + 2] // patch[i]) for i in range(3))

        def got_rope(module, inputs, output):
            state["freqs"] = output

        def grab_output(layer, name):
            def hook(module, inputs, output):
                if state["active"]:
                    state["box"].setdefault(layer, {})[name] = output.detach()[0]
            return hook

        def grab_input(layer, name):
            def hook(module, inputs):
                if state["active"]:
                    state["box"].setdefault(layer, {})[name] = inputs[0].detach()[0]
            return hook

        def consume(layer):
            def hook(attn, inputs, output):
                if not state["active"]:
                    return
                start = time.time()
                box = state["box"].pop(layer)
                box["o"] = output.detach()[0]
                tokens = math.prod(state["grid"])
                assert all(v.shape == (tokens, HEADS * DIM) for v in box.values()), {k: v.shape for k, v in box.items()}
                c, s = state["freqs"]
                cos, sin = c[0, :, 0, 0::2].float(), s[0, :, 0, 1::2].float()
                validation = None
                if layer in args.validate_layers:
                    # Recompute the per-head attention output from the captured
                    # pre-RoPE Q/K and V and compare with the module's own value.
                    def heads(x):
                        return x.reshape(tokens, HEADS, DIM).transpose(0, 1)

                    def rot(x):
                        a, b = heads(x).float().reshape(HEADS, tokens, -1, 2).unbind(-1)
                        return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2).to(x.dtype)

                    ref = F.scaled_dot_product_attention(rot(box["q"])[None], rot(box["k"])[None], heads(box["v"])[None])[0]
                    ref = ref.transpose(0, 1).reshape(tokens, -1)
                    err, scale = float((ref - box["z"]).abs().max()), float(box["z"].abs().max())
                    validation = {"max_abs_err": err, "output_scale": scale, "relative_max_err": err / max(scale, 1e-12),
                                  "check": "SDPA(rotate(q), rotate(k), v) vs captured to_out input, all tokens, all heads"}
                    assert validation["relative_max_err"] <= args.validate_tolerance, validation
                result = analyze_layer({k: v.float().cpu() for k, v in box.items()}, cos.cpu(), sin.cpu())
                result["meta"] = {
                    "prompt_id": pid, "prompt": emb["prompt"]["text"], "step": state["step"] + 1, "steps": cfg["steps"],
                    "model_timestep": state["timestep"], "layer": layer, "branch": "conditional (embedding verified)",
                    "grid": list(state["grid"]), "tokens": tokens, "token_selection": "all video tokens of this one forward",
                    "dtype": args.dtype, "device": args.device, "validation": validation,
                    "seconds": time.time() - start, "seed": cfg["seed"], "guidance_scale": cfg["guidance_scale"],
                }
                path = pdir / f"step-{state['step'] + 1:03d}" / f"layer-{layer:03d}.pt"
                if args.save_raw and layer in args.save_raw:
                    save(path.with_name(path.stem + "-raw.pt"), {k: v.to(torch.float16).cpu() for k, v in box.items()})
                save(path, result)
                if layer in (0, 15, 29) or validation:
                    print(pid, "step", state["step"] + 1, "layer", layer, "analysis", round(time.time() - start, 1), "s", validation and validation["relative_max_err"], flush=True)
            return hook

        def step_end(pipeline, index, timestep, kwargs):
            state["step"] += 1
            print(pid, "finished step", index + 1, "t", float(timestep), "elapsed", round(time.time() - state["start"], 1), flush=True)
            if state["step"] >= max(capture_steps):
                pipeline._interrupt = True  # later steps cannot change captured ones
            return kwargs

        handles.append(model.register_forward_pre_hook(start_forward, with_kwargs=True))
        handles.append(model.rope.register_forward_hook(got_rope))
        for layer in capture_layers:
            block, attn = model.blocks[layer], model.blocks[layer].attn1
            handles += [block.register_forward_pre_hook(grab_input(layer, "h")), attn.register_forward_pre_hook(grab_input(layer, "x")),
                        attn.norm_q.register_forward_hook(grab_output(layer, "q")), attn.norm_k.register_forward_hook(grab_output(layer, "k")),
                        attn.to_v.register_forward_hook(grab_output(layer, "v")), attn.to_out[0].register_forward_pre_hook(grab_input(layer, "z")),
                        attn.register_forward_hook(consume(layer))]
        try:
            pipe(prompt_embeds=pos, negative_prompt_embeds=neg, height=cfg["height"], width=cfg["width"], num_frames=cfg["frames"],
                 num_inference_steps=cfg["steps"], guidance_scale=cfg["guidance_scale"],
                 generator=torch.Generator(device=args.device).manual_seed(cfg["seed"]), output_type="latent", callback_on_step_end=step_end)
        finally:
            for handle in handles:
                handle.remove()
        (pdir / "complete.json").write_text(json.dumps({"prompt_id": pid, "captured_steps": sorted(capture_steps), "layers": capture_layers,
                                                         "elapsed_seconds": time.time() - state["start"], "dtype": args.dtype, "device": args.device}) + "\n")
        print(pid, "COMPLETE", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("encode", "run"))
    ap.add_argument("--config", default="configs/full_sweep_wan.json")
    ap.add_argument("--out", default="out/rank-scan/acts")
    ap.add_argument("--snapshot", default=os.environ.get("WAN_SNAPSHOT"))
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--steps", type=int, nargs="+", default=[1, 10, 20], help="1-based denoising steps to capture")
    ap.add_argument("--layers", type=int, nargs="*")
    ap.add_argument("--validate-layers", type=int, nargs="*", default=[0, 15, 29])
    ap.add_argument("--validate-tolerance", type=float, default=1e-3)
    ap.add_argument("--save-raw", type=int, nargs="*", help="layers whose raw fp16 tensors are also kept")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    cfg = json.loads((ROOT / args.config).read_text())
    torch.manual_seed(cfg["seed"])
    dest = ROOT / args.out
    {"encode": encode, "run": run}[args.stage](args, cfg, snapshot_dir(args, cfg), dest)


if __name__ == "__main__":
    main()
