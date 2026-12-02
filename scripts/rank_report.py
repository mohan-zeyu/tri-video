"""Figures and tables for the rank scan (weights and activations).

Every heatmap cell and every curve is ONE matrix: one layer, or one head of one
layer, or one RoPE pair of one head of one layer (and, for activations, one
prompt and one denoising step, with all video tokens as SVD rows). No value is
averaged over layers, heads, pairs, prompts or steps. Tables give ranges and
name the extreme cells; they never report a mean.

Rank measures, for a spectrum of squared singular values e_1 >= e_2 >= ...:
  r90 / r99   smallest r with sum_{i<=r} e_i >= 0.90 / 0.99 of sum_i e_i
  PR          participation ratio (sum e)^2 / sum e^2
  ratio       e_2 / e_1 expressed as singular values, sigma_2 / sigma_1

Usage:
  python scripts/rank_report.py weights
  python scripts/rank_report.py acts --prompt p03 --step 20
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BLUE = ["#eaf3fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE)
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#6aabf1", "#efefef", "#f08a8a", "#c22f30"])
LINES = LinearSegmentedColormap.from_list("ord_blue", ["#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
INK, MUTED, GRID = "#191919", "#666666", "#dddddd"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.titlesize": 9, "axes.titleweight": "bold", "figure.dpi": 150, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
AXIS_START = {"t": 0, "h": 22, "w": 43}


def energy_rank(e, threshold):
    """Smallest r reaching `threshold` of total energy; e = squared singular values, descending."""
    c = e.cumsum(-1) / e.sum(-1, keepdim=True).clamp_min(1e-300)
    return (c >= threshold - 1e-12).float().argmax(-1) + 1


def participation(e):
    return e.sum(-1).square() / e.square().sum(-1).clamp_min(1e-300)


def heat(ax, values, title, vmin, vmax, cmap=SEQ, xlabel="head", ylabel="layer", annotate=False):
    image = ax.imshow(values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for side in ax.spines.values():
        side.set_visible(False)
    if annotate:
        mid = (vmin + vmax) / 2
        for (i, j), v in np.ndenumerate(values):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=4.6, color="white" if v > mid else INK)
    return image


def pair_axis(ax, rows_label):
    """x axis for 64 RoPE pairs grouped t|h|w, frequency decreasing rightward within each."""
    for start in (22, 43):
        ax.axvline(start - .5, color="white", lw=1.6)
    ax.set_xticks([0, 7, 14, 22, 28, 35, 43, 49, 56, 63])
    ax.set_xticklabels(["t0", "7", "14", "h22", "28", "35", "w43", "49", "56", "63"])
    ax.set_xlabel("RoPE pair (t | h | w; high → low frequency in each)")
    ax.set_ylabel(rows_label)


def layer_head_rows(ax):
    """y axis for 360 rows = layer*12 + head."""
    for layer in range(1, 30):
        ax.axhline(layer * 12 - .5, color="white", lw=.5)
    ax.set_yticks([layer * 12 + 5.5 for layer in range(0, 30, 2)])
    ax.set_yticklabels([f"L{layer}" for layer in range(0, 30, 2)])


def colorbar(fig, image, ax, label):
    bar = fig.colorbar(image, ax=ax, fraction=.035, pad=.02)
    bar.set_label(label, color=MUTED)
    bar.outline.set_visible(False)
    return bar


def footer(fig, text):
    """Provenance line under the figure; offset in inches so short figures do not collide with axis labels."""
    fig.text(.01, -.32 / fig.get_figheight(), text, fontsize=6.5, color=MUTED, va="top", wrap=True)


def save_cells(path, cells):
    """Every plotted cell value, so figures can be redrawn without the raw spectra."""
    np.savez_compressed(path, **{k: np.asarray(v, dtype=np.float32) for k, v in cells.items()})


def extremes(values, names):
    """Min/max cell of a tensor with its index named, for tables."""
    flat = values.flatten()
    out = {}
    for label, index in (("min", int(flat.argmin())), ("max", int(flat.argmax()))):
        coords = np.unravel_index(index, values.shape)
        out[label] = {"value": float(flat[index]), **{n: int(c) for n, c in zip(names, coords)}}
    return out


# ----------------------------------------------------------------------------- weights

def weights(args):
    data = torch.load(ROOT / args.weights)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    gauss = data["gaussian"]
    layers = data["meta"]["layers"]
    cells = {}
    summary = {"scope": data["meta"]["scope"], "definitions": __doc__.split("Rank measures")[1].split("Usage")[0].strip(), "figures": {}, "tables": {}}

    def stack(attn, level, name):
        return torch.stack([data[attn][L][level][name] for L in layers]).double()

    # W1 layer-level spectra, one line per layer.
    for attn, label in (("attn1", "self-attention"), ("attn2", "text cross-attention")):
        names = [("gq", "gain·W_q"), ("gk", "gain·W_k"), ("v", "W_v"), ("o", "W_o"), ("gk+v", "[gain·W_k ; W_v] stacked")]
        fig, axes = plt.subplots(1, 5, figsize=(15, 3.1), sharey=True)
        for ax, (name, title) in zip(axes, names):
            s = stack(attn, "layer", name)
            for i, L in enumerate(layers):
                ax.plot(np.arange(1, s.shape[1] + 1), (s[i] / s[i, 0]).numpy(), color=LINES(i / max(len(layers) - 1, 1)), lw=.8)
            ref = gauss["layer_3072x1536" if "+" in name else "layer_1536x1536"].double()
            ax.plot(np.arange(1, len(ref) + 1), (ref / ref[0]).numpy(), color="#999999", lw=1.2, ls="--")
            ax.set_yscale("log"); ax.set_xscale("log"); ax.set_ylim(1e-3, 1.2); ax.set_title(title, loc="left")
            ax.set_xlabel("singular value index"); ax.grid(color=GRID, lw=.4)
        axes[0].set_ylabel("σ_i / σ_1")
        fig.suptitle(f"Wan2.1-1.3B {label}: singular values of each layer's whole 1536-wide projection — one line per layer (light = layer 0, dark = layer 29); dashed gray = i.i.d. Gaussian of the same shape",
                     x=.01, ha="left", fontsize=9)
        footer(fig, "Source: checkpoint weights only (no data). Each line is one 1536×1536 matrix (3072×1536 for the stack) of one layer, all 12 heads together. Nothing averaged.")
        fig.savefig(out / f"weights-{attn}-layer-spectra.png"); plt.close(fig)

    # W2 head-level r90 heatmaps, layer x head.
    for attn, label in (("attn1", "self-attention"), ("attn2", "text cross-attention")):
        names = [("gq", "gain·W_q rows"), ("gk", "gain·W_k rows"), ("v", "W_v rows"), ("o", "W_o columns"), ("qk-form", "QK form  (gW_q)ᵀ(gW_k)"), ("ov-form", "OV form  W_o W_v")]
        fig, axes = plt.subplots(1, 6, figsize=(16.5, 6.2), sharey=True)
        table = {}
        for ax, (name, title) in zip(axes, names):
            r90 = energy_rank(stack(attn, "head", name).square(), .9).numpy()
            image = heat(ax, r90, title, 0, 128, annotate=True)
            ax.set_xticks(range(12))
            cells[f"{attn}.head.{name}.r90"] = r90
            cells[f"{attn}.head.{name}.r99"] = energy_rank(stack(attn, "head", name).square(), .99).numpy()
            table[name] = {"r90": extremes(torch.tensor(r90), ("layer", "head")),
                           "r99": extremes(energy_rank(stack(attn, "head", name).square(), .99), ("layer", "head")),
                           "heads_with_r90_at_most_32": int((r90 <= 32).sum()), "heads_with_r90_at_most_64": int((r90 <= 64).sum()), "heads_total": int(r90.size)}
        for ax in axes[1:]:
            ax.set_ylabel("")
        colorbar(fig, image, axes, "r90 (of 128)")
        g = int(energy_rank(gauss["head_128x1536"].double().square(), .9)); gf = int(energy_rank(gauss["head_form_128"].double().square(), .9))
        fig.suptitle(f"Wan2.1-1.3B {label}: r90 of every head — dimensions needed for 90% of the squared-singular-value energy. Gaussian reference: {g} for a 128×1536 slice, {gf} for a product form",
                     x=.01, ha="left", fontsize=9)
        footer(fig, "Source: checkpoint weights only. Each cell is ONE head of ONE layer: its 128×1536 slice (rows of to_q/to_k/to_v with the RMSNorm gain applied to Q/K; columns of to_out), "
                    "or the rank-≤128 product of that head's two slices. QK form is the pre-RoPE (zero-offset) bilinear form. Nothing averaged.")
        fig.savefig(out / f"weights-{attn}-head-r90.png"); plt.close(fig)
        summary["tables"][f"{attn}-head"] = table

    # W3 pair-level, 360 (layer,head) rows x 64 pairs. Self-attention only.
    def pairs(name):
        return torch.stack([data["attn1"][L]["pair"][name] for L in layers]).double()  # [30,12,64,2]

    def cap(name):
        return torch.stack([data["attn1"][L]["pair_capture"][name]["rank_for_threshold"] for L in layers]).double()  # [30,12,64,5]

    t90 = data["meta"]["thresholds"].index(.9)
    panels = [
        ("gk", "K rows of the pair: σ₂/σ₁\n(1 = two orthogonal equal rows, 0 = rank 1)", (pairs("gk")[..., 1] / pairs("gk")[..., 0]), 0, 1, "σ₂/σ₁"),
        ("gq", "Q rows of the pair: σ₂/σ₁", (pairs("gq")[..., 1] / pairs("gq")[..., 0]), 0, 1, "σ₂/σ₁"),
        ("qk-form", "pair QK form (gW_q)ᵀ_f (gW_k)_f: σ₂/σ₁\n(rank ≤ 2)", (pairs("qk-form")[..., 1] / pairs("qk-form")[..., 0]), 0, 1, "σ₂/σ₁"),
        ("cap-gk", "layer-level directions of gain·W_k needed\nfor 90% of this pair's row energy", cap("gk")[..., t90], 0, 1000, "rank (of 1536)"),
        ("cap-gq", "layer-level directions of gain·W_q needed\nfor 90% of this pair's row energy", cap("gq")[..., t90], 0, 1000, "rank (of 1536)"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(22, 13), sharey=True)
    table = {}
    for ax, (key, title, values, lo, hi, label) in zip(axes, panels):
        image = heat(ax, values.reshape(-1, 64).numpy(), title, lo, hi)
        pair_axis(ax, "layer (12 head rows per layer)")
        layer_head_rows(ax)
        colorbar(fig, image, ax, label)
        cells[f"attn1.pair.{key}"] = values.numpy()
        table[key] = {"all": extremes(values, ("layer", "head", "pair"))}
        for group, ids in data["meta"]["groups"].items():
            block = values[:, :, ids]
            table[key][group] = {"min": float(block.min()), "median_cell": float(block.flatten().median()), "max": float(block.max()), "cells": block.numel()}
    for ax in axes[1:]:
        ax.set_ylabel("")
    fig.suptitle("Wan2.1-1.3B self-attention weights, every RoPE pair of every head: 360 rows (30 layers × 12 heads) × 64 pairs", x=.01, ha="left", fontsize=10)
    footer(fig, "Source: checkpoint weights only. Each cell is ONE 2×1536 slice (one RoPE pair of one head of one layer) with the RMSNorm gain applied. "
                "Panels 4–5 use the SVD of that layer's whole 1536×1536 matrix and ask how many leading directions rebuild 90% of this one pair's two rows. Nothing averaged.")
    fig.savefig(out / "weights-attn1-pair-maps.png", dpi=110); plt.close(fig)
    summary["tables"]["attn1-pair"] = table

    # W4 group (axis x frequency third) QK-form r90 per head.
    thirds = [f"{a}-{b}" for a in "thw" for b in ("high", "middle", "low")]
    for name, title in (("qk-form", "QK form restricted to one frequency third"), ("gk", "gain·W_k rows of one frequency third")):
        fig, axes = plt.subplots(3, 3, figsize=(11, 11), sharex=True, sharey=True)
        table = {}
        for ax, group in zip(axes.flat, thirds):
            s = torch.stack([data["attn1"][L]["group"][name][group] for L in layers]).double()
            frac = (energy_rank(s.square(), .9) / s.shape[-1]).numpy()
            image = heat(ax, frac, f"{group} frequencies ({s.shape[-1]} dims)", 0, 1)
            ax.set_xticks(range(12))
            cells[f"attn1.third.{name}.{group}.r90_fraction"] = frac
            table[group] = extremes(torch.tensor(frac), ("layer", "head")) | {"dims": s.shape[-1], "heads_below_half": int((frac < .5).sum()), "heads_total": int(frac.size)}
        colorbar(fig, image, axes, "r90 / number of dims in the band")
        fig.suptitle(f"Wan2.1-1.3B self-attention: {title} — r90 as a fraction of the band's dimensions, every head", x=.01, ha="left", fontsize=9)
        footer(fig, "Source: checkpoint weights only. Each cell is ONE head of ONE layer restricted to one RoPE axis and one frequency third (pair IDs as in handoff.md §4). Nothing averaged.")
        fig.savefig(out / f"weights-attn1-thirds-{name}.png"); plt.close(fig)
        summary["tables"][f"attn1-thirds-{name}"] = table

    # W5 same pair index stacked over the 12 heads of one layer.
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True)
    table = {}
    for ax, name in zip(axes, ("gq", "gk")):
        s = torch.stack([data["attn1"][L]["xhead"][name] for L in layers]).double()
        r90 = energy_rank(s.square(), .9).numpy()
        image = heat(ax, r90, f"{'Q' if name == 'gq' else 'K'}: r90 of the 24×1536 stack (one pair index, all 12 heads)", 12, 24)
        pair_axis(ax, "layer")
        cells[f"attn1.crosshead.{name}.r90"] = r90
        table[name] = extremes(torch.tensor(r90), ("layer", "pair"))
    axes[1].set_ylabel("")
    colorbar(fig, image, axes, "r90 (of 24)")
    g = int(energy_rank(gauss["xhead_24x1536"].double().square(), .9))
    fig.suptitle(f"Wan2.1-1.3B self-attention: do the 12 heads of a layer share input directions for the same RoPE pair? Gaussian reference r90 = {g}", x=.01, ha="left", fontsize=9)
    footer(fig, "Source: checkpoint weights only. Each cell is ONE 24×1536 matrix: the two rows of one pair index taken from all 12 heads of one layer (gain applied). Nothing averaged.")
    fig.savefig(out / "weights-attn1-crosshead-pairs.png"); plt.close(fig)
    summary["tables"]["attn1-crosshead"] = table

    # Layer-level table: one row per layer, no pooling.
    rows = []
    for i, L in enumerate(layers):
        row = {"layer": L}
        for attn in ("attn1", "attn2"):
            for name in ("gq", "gk", "v", "o", "gk+v"):
                e = data[attn][L]["layer"][name].double().square()
                row[f"{attn}.{name}"] = {"r90": int(energy_rank(e, .9)), "r99": int(energy_rank(e, .99)), "PR": round(float(participation(e)), 1)}
        rows.append(row)
    summary["tables"]["layer"] = rows
    summary["gaussian"] = {k: {"r90": int(energy_rank(gauss[k].double().square(), .9)), "r99": int(energy_rank(gauss[k].double().square(), .99)), "PR": round(float(participation(gauss[k].double().square())), 1)}
                           for k in ("layer_1536x1536", "layer_3072x1536", "head_128x1536", "head_form_128", "xhead_24x1536")}
    save_cells(out / "weights-cells.npz", cells)
    (out / "weights-summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("wrote weight figures and", out / "weights-summary.json")


# ----------------------------------------------------------------------------- activations

def load_step(root, prompt, step):
    files = sorted((root / prompt / f"step-{step:03d}").glob("layer-[0-9][0-9][0-9].pt"))
    assert files, f"no captures for {prompt} step {step}"
    return {int(f.stem.split("-")[1]): torch.load(f) for f in files}


def acts(args):
    core = args.figures == "core"  # cells and summary are always complete; only fewer PNGs are written
    root = ROOT / args.acts
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    data = load_step(root, args.prompt, args.step)
    layers = sorted(data)
    meta = data[layers[0]]["meta"]
    tag = f"{args.prompt}-step{args.step:03d}"
    where = (f"Source: prompt {args.prompt}, denoising step {args.step}/{meta['steps']} (model timestep {meta['model_timestep']:.0f}), conditional CFG branch, "
             f"{meta['dtype']} on {meta['device']}. SVD rows = all {meta['tokens']} video tokens ({'×'.join(map(str, meta['grid']))} grid) of that single forward.")
    cells = {}
    summary = {"prompt": meta["prompt"], "prompt_id": args.prompt, "step": args.step, "model_timestep": meta["model_timestep"], "tokens": meta["tokens"],
               "layers": layers, "scope": where, "tables": {}, "validation": {L: data[L]["meta"]["validation"] for L in layers if data[L]["meta"]["validation"]}}

    def stack(level, name, key):
        return torch.stack([data[L][level][name][key] for L in layers]).double()

    # A1 layer-level spectra.
    have = set(data[layers[0]]["layer"])  # the full-sweep archive only holds q/k (and their rotated forms)
    names = [("h", "residual stream h"), ("x", "attn input x"), ("q", "Q pre-RoPE"), ("k", "K pre-RoPE"), ("kr", "K post-RoPE"), ("v", "V"), ("z", "head outputs z"), ("o", "attn output o"), ("k+v", "[K ; V] pre-RoPE")]
    names = [n for n in names if n[0] in have]
    for key, word in (("eig_centered", "centered (token mean removed)"), ("eig", "uncentered")):
        fig, axes = plt.subplots(1, len(names), figsize=(3 * len(names), 3.1), sharey=True)
        for ax, (name, title) in zip(axes, names):
            e = stack("layer", name, key)
            for i, L in enumerate(layers):
                ax.plot(np.arange(1, e.shape[1] + 1), (e[i] / e[i].sum()).numpy(), color=LINES(i / max(len(layers) - 1, 1)), lw=.8)
            ax.set_yscale("log"); ax.set_xscale("log"); ax.set_ylim(1e-7, 1); ax.set_title(title, loc="left")
            ax.set_xlabel("component index"); ax.grid(color=GRID, lw=.4)
        axes[0].set_ylabel("share of total energy")
        fig.suptitle(f"Layer-level activation spectra, {word} — one line per layer (light = layer 0, dark = layer 29)", x=.01, ha="left", fontsize=9)
        footer(fig, where + " Each line is ONE layer's N×1536 matrix (N×3072 for [K;V]), all 12 heads together. Nothing averaged.")
        if not (core and key == "eig"):
            fig.savefig(out / f"acts-{tag}-layer-spectra-{'centered' if 'centered' in key else 'uncentered'}.png")
        plt.close(fig)

    # A2 head-level r90, layer x head.
    names = [("q", "Q pre-RoPE"), ("qr", "Q post-RoPE"), ("k", "K pre-RoPE"), ("kr", "K post-RoPE"), ("v", "V"), ("z", "head output z")]
    names = [n for n in names if n[0] in have]
    for key, word in (("eig_centered", "centered"), ("eig", "uncentered")):
        fig, axes = plt.subplots(1, len(names), figsize=(2.75 * len(names), 6.2), sharey=True)
        table = {}
        for ax, (name, title) in zip(axes, names):
            e = stack("head", name, key)
            r90 = energy_rank(e, .9).numpy()
            image = heat(ax, r90, title, 0, 128, annotate=True)
            ax.set_xticks(range(12))
            cells[f"head.{name}.{word}.r90"] = r90
            cells[f"head.{name}.{word}.r99"] = energy_rank(e, .99).numpy()
            table[name] = {"r90": extremes(torch.tensor(r90), ("layer", "head")), "r99": extremes(energy_rank(e, .99), ("layer", "head")),
                           "heads_with_r90_at_most_16": int((r90 <= 16).sum()), "heads_with_r90_at_most_32": int((r90 <= 32).sum()),
                           "heads_with_r90_at_most_64": int((r90 <= 64).sum()), "heads_total": int(r90.size)}
        for ax in axes[1:]:
            ax.set_ylabel("")
        colorbar(fig, image, axes, "r90 (of 128)")
        fig.suptitle(f"Head-level activation rank, {word}: principal components needed for 90% of one head's energy over all tokens", x=.01, ha="left", fontsize=9)
        footer(fig, where + " Each cell is ONE head of ONE layer (N×128). Nothing averaged.")
        if not (core and word == "uncentered"):
            fig.savefig(out / f"acts-{tag}-head-r90-{word}.png")
        plt.close(fig)
        summary["tables"][f"head-{word}"] = table

    # A3 logit-matrix rank per head.
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 6.2), sharey=True)
    table = {}
    for ax, (name, key, title) in zip(axes, (("logit-post-rope", "sv2", "post-RoPE logits"), ("logit-post-rope", "sv2_k_centered", "post-RoPE, K mean removed\n(same attention weights)"),
                                             ("logit-pre-rope", "sv2", "pre-RoPE (no position)"), ("logit-pre-rope", "sv2_k_centered", "pre-RoPE, K mean removed"))):
        e = stack("head", name, key)
        r90 = energy_rank(e, .9).numpy()
        image = heat(ax, r90, title, 0, 128, annotate=True)
        ax.set_xticks(range(12))
        cells[f"head.{name}.{key}.r90"] = r90
        table[f"{name}.{key}"] = {"r90": extremes(torch.tensor(r90), ("layer", "head")), "heads_with_r90_at_most_16": int((r90 <= 16).sum()),
                                  "heads_with_r90_at_most_32": int((r90 <= 32).sum()), "heads_total": int(r90.size)}
    for ax in axes[1:]:
        ax.set_ylabel("")
    colorbar(fig, image, axes, "r90 (of 128)")
    fig.suptitle("Rank of each head's N×N logit matrix Q Kᵀ (r90 of its squared singular values)", x=.01, ha="left", fontsize=9)
    footer(fig, where + " Each cell is ONE head: all N queries × all N keys, full 128-d head, computed exactly from the two 128×128 second-moment matrices. Nothing averaged.")
    fig.savefig(out / f"acts-{tag}-logit-r90.png"); plt.close(fig)
    summary["tables"]["logit"] = table

    # A4 pair-level maps: 360 rows x 64 pairs.
    def pair(name, key):
        return torch.stack([data[L]["pair"][name][key] for L in layers]).double()

    def ratio(name, key):
        e = pair(name, key)
        return (e[..., 1] / e[..., 0].clamp_min(1e-300)).sqrt()

    t90 = 2
    def cap_head(name, label):
        return torch.stack([data[L]["pair_capture_head"][name][label]["rank_for_threshold"] for L in layers]).double()[..., t90]

    def cap_layer(name, label):
        return torch.stack([data[L]["pair_capture_layer"][name][label]["rank_for_threshold"] for L in layers]).double()[..., t90]

    figures = {
        "pair-shape": [("K pre-RoPE, centered: σ₂/σ₁ of the pair's\ntoken cloud (0 = a line, 1 = isotropic)", ratio("k", "eig_centered"), 0, 1, "σ₂/σ₁", SEQ),
                       ("K post-RoPE, centered: σ₂/σ₁", ratio("kr", "eig_centered"), 0, 1, "σ₂/σ₁", SEQ),
                       ("Q pre-RoPE, centered: σ₂/σ₁", ratio("q", "eig_centered"), 0, 1, "σ₂/σ₁", SEQ),
                       ("Q post-RoPE, centered: σ₂/σ₁", ratio("qr", "eig_centered"), 0, 1, "σ₂/σ₁", SEQ),
                       ("K pre-RoPE pair MRL (repo metric)", pair("k", "mrl"), 0, 1, "MRL", SEQ)],
        "pair-energy": [("K pre-RoPE: share of the head's energy in this pair ×64\n(1 = uniform)", pair("k", "energy") / pair("k", "energy").sum(-1, keepdim=True) * 64, 0, 4, "×uniform", SEQ),
                        ("K: share of the head's centered variance ×64", pair("k", "eig_centered").sum(-1) / pair("k", "eig_centered").sum((-1, -2))[..., None] * 64, 0, 4, "×uniform", SEQ),
                        ("K post-RoPE: share of centered variance ×64", pair("kr", "eig_centered").sum(-1) / pair("kr", "eig_centered").sum((-1, -2))[..., None] * 64, 0, 4, "×uniform", SEQ),
                        ("Q pre-RoPE: share of the head's energy ×64", pair("q", "energy") / pair("q", "energy").sum(-1, keepdim=True) * 64, 0, 4, "×uniform", SEQ),
                        ("Q post-RoPE: share of centered variance ×64", pair("qr", "eig_centered").sum(-1) / pair("qr", "eig_centered").sum((-1, -2))[..., None] * 64, 0, 4, "×uniform", SEQ)],
        "pair-capture": [("K pre-RoPE: head PCs needed for 90% of this\npair's centered variance (head has 128)", cap_head("k", "centered"), 0, 128, "rank (of 128)", SEQ),
                         ("K post-RoPE: head PCs for 90%", cap_head("kr", "centered"), 0, 128, "rank (of 128)", SEQ),
                         ("Q post-RoPE: head PCs for 90%", cap_head("qr", "centered"), 0, 128, "rank (of 128)", SEQ),
                         ("K pre-RoPE: LAYER PCs needed for 90% of this\npair's centered variance (layer has 1536)", cap_layer("k", "centered"), 0, 600, "rank (of 1536)", SEQ),
                         ("K post-RoPE: LAYER PCs for 90%", cap_layer("kr", "centered"), 0, 600, "rank (of 1536)", SEQ)],
    }
    def center_share(name):
        """Share of one pair's second moment held by its token mean: |mean|^2 / E|x|^2 (pre-RoPE)."""
        return 1 - pair(name, "eig_centered").sum(-1) / pair(name, "energy").clamp_min(1e-300)

    figures["pair-center-share"] = [
        ("K pre-RoPE: share of the pair's energy in its token mean\n(after RoPE this part depends on position only)", center_share("k"), 0, 1, "|mean|² / E|k_f|²", SEQ),
        ("Q pre-RoPE: share of the pair's energy in its token mean", center_share("q"), 0, 1, "|mean|² / E|q_f|²", SEQ)]
    notes = {"pair-center-share": "Each cell is ONE RoPE pair of ONE head: squared norm of the mean over all N tokens of the pair's 2-d pre-RoPE vector, divided by the mean squared norm.",
             "pair-shape": "Each cell is ONE RoPE pair of ONE head: the 2×2 covariance of that pair's 2-d coordinates over all N tokens.",
             "pair-energy": "Each cell is ONE RoPE pair of ONE head: trace of its 2×2 second moment (or covariance) over all N tokens, divided by the head's total.",
             "pair-capture": "Each cell is ONE RoPE pair of ONE head. PCA of that head's N×128 matrix (panels 1–3) or that layer's N×1536 matrix (panels 4–5), token mean removed; "
                             "the value is how many leading components rebuild 90% of this pair's variance."}
    for key, panels in figures.items():
        fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 13), sharey=True)
        table = {}
        for ax, (title, values, lo, hi, label, cmap) in zip(axes, panels):
            image = heat(ax, values.reshape(-1, 64).numpy(), title, lo, hi, cmap)
            pair_axis(ax, "layer (12 head rows per layer)")
            layer_head_rows(ax)
            colorbar(fig, image, ax, label)
            cells[f"pair.{key}.{title.splitlines()[0]}"] = values.numpy()
            entry = {"all": extremes(values, ("layer", "head", "pair"))}
            for group, ids in (("t-high", range(0, 8)), ("t-middle", range(8, 15)), ("t-low", range(15, 22)), ("h-high", range(22, 29)), ("h-middle", range(29, 36)),
                               ("h-low", range(36, 43)), ("w-high", range(43, 50)), ("w-middle", range(50, 57)), ("w-low", range(57, 64))):
                block = values[:, :, list(ids)]
                entry[group] = {"min": float(block.min()), "median_cell": float(block.flatten().median()), "max": float(block.max()), "cells": block.numel()}
            table[title.replace("\n", " ")] = entry
        for ax in axes[1:]:
            ax.set_ylabel("")
        fig.suptitle(f"Every RoPE pair of every head ({len(layers)} layers × 12 heads rows, 64 pair columns)", x=.01, ha="left", fontsize=10)
        footer(fig, where + " " + notes[key] + " Nothing averaged.")
        if not (core and key not in ("pair-capture", "pair-center-share")):
            fig.savefig(out / f"acts-{tag}-{key}.png", dpi=110)
        plt.close(fig)
        summary["tables"][key] = table

    # A4b one pair index stacked over the 12 heads of the layer (24 coordinates).
    xnames = [n for n in (("q", "Q pre-RoPE"), ("qr", "Q post-RoPE"), ("k", "K pre-RoPE"), ("kr", "K post-RoPE")) if n[0] in data[layers[0]]["xhead"]]
    fig, axes = plt.subplots(1, len(xnames), figsize=(5.2 * len(xnames), 5.2), sharey=True)
    table = {}
    for ax, (name, title) in zip(axes, xnames):
        r90 = energy_rank(stack("xhead", name, "eig_centered"), .9).numpy()
        image = heat(ax, r90, f"{title}: r90 of the N×24 stack", 0, 24)
        pair_axis(ax, "layer")
        cells[f"crosshead.{name}.centered.r90"] = r90
        table[name] = extremes(torch.tensor(r90), ("layer", "pair")) | {"cells_with_r90_at_most_2": int((r90 <= 2).sum()), "cells_with_r90_at_most_4": int((r90 <= 4).sum()), "cells_total": int(r90.size)}
    for ax in axes[1:]:
        ax.set_ylabel("")
    colorbar(fig, image, axes, "r90 (of 24)")
    fig.suptitle("One RoPE pair index across the 12 heads of a layer: principal components for 90% of the centered variance of those 24 coordinates", x=.01, ha="left", fontsize=9)
    footer(fig, where + " Each cell is ONE layer and ONE pair index: the 2 coordinates of that pair taken from all 12 heads (N×24). Nothing averaged.")
    if not core:
        fig.savefig(out / f"acts-{tag}-crosshead-pairs.png")
    plt.close(fig)
    summary["tables"]["crosshead"] = table

    # A5 frequency thirds: head-level r90 within the band (centered), pre and post RoPE.
    thirds = [f"{a}-{b}" for a in "thw" for b in ("high", "middle", "low")]
    for name, title in (("k", "K pre-RoPE"), ("kr", "K post-RoPE"), ("q", "Q pre-RoPE"), ("qr", "Q post-RoPE")):
        fig, axes = plt.subplots(1, 9, figsize=(20, 6.2), sharey=True)
        table = {}
        for ax, group in zip(axes, thirds):
            e = torch.stack([data[L]["group"][name][group]["eig_centered"] for L in layers]).double()
            r90 = energy_rank(e, .9).numpy()
            image = heat(ax, r90, f"{group} ({e.shape[-1]} dims)", 0, 16, annotate=True)
            ax.set_xticks(range(0, 12, 2))
            cells[f"third.{name}.{group}.centered.r90"] = r90
            table[group] = extremes(torch.tensor(r90), ("layer", "head")) | {"dims": e.shape[-1], "heads_with_r90_at_most_2": int((r90 <= 2).sum()), "heads_with_r90_at_most_4": int((r90 <= 4).sum())}
        for ax in axes[1:]:
            ax.set_ylabel("")
        colorbar(fig, image, axes, "r90 (dims)")
        fig.suptitle(f"{title}: rank inside each frequency band — principal components for 90% of the band's centered variance, every head", x=.01, ha="left", fontsize=9)
        footer(fig, where + " Each cell is ONE head restricted to one RoPE axis and frequency third (14 or 16 coordinates). Nothing averaged.")
        if not (core or name in ("q", "qr")):
            fig.savefig(out / f"acts-{tag}-thirds-{name}.png")
        plt.close(fig)
        summary["tables"][f"thirds-{name}"] = table

    # Layer-level table.
    rows = []
    for L in layers:
        row = {"layer": L}
        for name in data[L]["layer"]:
            for key in ("eig", "eig_centered"):
                e = data[L]["layer"][name][key].double()
                row[f"{name}.{'centered' if 'centered' in key else 'uncentered'}"] = {"r90": int(energy_rank(e, .9)), "r99": int(energy_rank(e, .99)), "PR": round(float(participation(e)), 1), "dims": len(e)}
            if "mean_energy_fraction" in data[L]["layer"][name]:
                row[f"{name}.mean_energy_fraction"] = round(float(data[L]["layer"][name]["mean_energy_fraction"]), 4)
        rows.append(row)
    summary["tables"]["layer"] = rows
    save_cells(out / f"acts-{tag}-cells.npz", cells)
    (out / f"acts-{tag}-summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("wrote activation figures for", tag)


def steps(args):
    """Layer x head r90 maps side by side for several denoising steps of ONE prompt.

    Reads the per-step cell files written by `acts`; every cell is still one
    head of one layer at one step (nothing pooled across steps).
    """
    out = ROOT / args.out
    loaded = {step: np.load(out / f"acts-{args.prompt}-step{step:03d}-cells.npz") for step in args.steps}
    summaries = {step: json.loads((out / f"acts-{args.prompt}-step{step:03d}-summary.json").read_text()) for step in args.steps}
    panels = [("head.q.centered.r90", "Q pre-RoPE, centered"), ("head.qr.centered.r90", "Q post-RoPE, centered"), ("head.k.centered.r90", "K pre-RoPE, centered"),
              ("head.kr.centered.r90", "K post-RoPE, centered"), ("head.v.centered.r90", "V, centered"), ("head.z.centered.r90", "head output z, centered"),
              ("head.logit-post-rope.sv2_k_centered.r90", "post-RoPE logit matrix, K mean removed")]
    for key, title in panels:
        if key not in loaded[args.steps[0]]:
            continue
        fig, axes = plt.subplots(1, len(args.steps), figsize=(2.75 * len(args.steps), 6.2), sharey=True)
        for ax, step in zip(np.atleast_1d(axes), args.steps):
            image = heat(ax, loaded[step][key], f"step {step} (t={summaries[step]['model_timestep']:.0f})", 0, 128, annotate=True)
            ax.set_xticks(range(0, 12, 2))
        for ax in np.atleast_1d(axes)[1:]:
            ax.set_ylabel("")
        colorbar(fig, image, axes, "r90 (of 128)")
        fig.suptitle(f"{title}: r90 of every head at each captured denoising step, prompt {args.prompt}", x=.01, ha="left", fontsize=9)
        footer(fig, f"Source: prompt {args.prompt}, conditional CFG branch, one panel per denoising step. Each cell is ONE head of ONE layer at ONE step; SVD rows = all "
                    f"{summaries[args.steps[0]]['tokens']} video tokens of that forward. Nothing averaged across steps, layers or heads.")
        fig.savefig(out / f"acts-{args.prompt}-steps-{key.split('.')[1]}{'-kcentered' if 'sv2' in key else ''}.png"); plt.close(fig)
    print("wrote step comparison for", args.prompt, args.steps)


BANDS = {"t-high": range(0, 8), "t-middle": range(8, 15), "t-low": range(15, 22), "h-high": range(22, 29), "h-middle": range(29, 36),
         "h-low": range(36, 43), "w-high": range(43, 50), "w-middle": range(50, 57), "w-low": range(57, 64)}


def tables(args):
    """Markdown tables across denoising steps of ONE prompt: ranges and counts of cells, never means."""
    out = ROOT / args.out
    cells = {step: np.load(out / f"acts-{args.prompt}-step{step:03d}-cells.npz") for step in args.steps}
    info = {step: json.loads((out / f"acts-{args.prompt}-step{step:03d}-summary.json").read_text()) for step in args.steps}
    lines = []

    def span(rows, key):
        best = sorted((row[key]["r90"], row["layer"]) for row in rows)
        r99 = sorted(row[key]["r99"] for row in rows)
        return f"{best[0][0]} (L{best[0][1]}) – {best[-1][0]} (L{best[-1][1]}) / {r99[0]} – {r99[-1]}"

    names = [("x", "attn input x"), ("k", "K pre-RoPE"), ("kr", "K post-RoPE"), ("v", "V"), ("k+v", "[K;V] pre-RoPE (3072)"), ("kr+v", "[K;V] post-RoPE (3072)"), ("z", "head outputs z")]
    names = [n for n in names if f"{n[0]}.centered" in info[args.steps[0]]["tables"]["layer"][0]]
    lines += ["**Layer level, centered** — each value is one layer's N×1536 (or N×3072) matrix; cell = `min r90 (layer) – max r90 (layer) / min r99 – max r99` over the 30 layers of that step.", "",
              "| step (timestep) | " + " | ".join(t for _, t in names) + " |", "|---|" + "---|" * len(names)]
    for step in args.steps:
        rows = info[step]["tables"]["layer"]
        lines.append(f"| {step} ({info[step]['model_timestep']:.0f}) | " + " | ".join(span(rows, f"{n}.centered") for n, _ in names) + " |")
    heads = [("head.q.centered", "Q pre"), ("head.k.centered", "K pre"), ("head.kr.centered", "K post"), ("head.v.centered", "V"), ("head.z.centered", "head output z"),
             ("head.logit-post-rope.sv2_k_centered", "post-RoPE logits, K mean removed")]
    heads = [h for h in heads if h[0] + ".r90" in cells[args.steps[0]]]
    lines += ["", "**Head level, centered** — each cell of the source map is one head of one layer (N×128); table cell = `min – max r90 of 128 over the 360 heads; heads with r90 ≤ 16 / ≤ 32 / ≤ 64`.", "",
              "| step | " + " | ".join(t for _, t in heads) + " |", "|---|" + "---|" * len(heads)]
    for step in args.steps:
        row = []
        for key, _ in heads:
            v = cells[step][key + ".r90"]
            row.append(f"{int(v.min())} – {int(v.max())}; {int((v <= 16).sum())} / {int((v <= 32).sum())} / {int((v <= 64).sum())}")
        lines.append(f"| {step} | " + " | ".join(row) + " |")
    order = ["t-high", "t-middle", "t-low", "h-high", "h-middle", "h-low", "w-high", "w-middle", "w-low"]
    for name, title in (("kr", "K post-RoPE"), ("k", "K pre-RoPE"), ("qr", "Q post-RoPE"), ("q", "Q pre-RoPE")):
        if f"crosshead.{name}.centered.r90" not in cells[args.steps[0]]:
            continue
        lines += ["", f"**{title}, one pair index across the 12 heads of a layer (N×24), centered** — number of (layer, pair) cells with r90 ≤ 4 of 24; 210 cells per band (240 for t-high).", "",
                  "| step | " + " | ".join(order) + " |", "|---|" + "---|" * 9]
        for step in args.steps:
            v = cells[step][f"crosshead.{name}.centered.r90"]
            lines.append(f"| {step} | " + " | ".join(str(int((v[:, list(BANDS[b])] <= 4).sum())) for b in order) + " |")
    for name, title in (("kr", "K post-RoPE"), ("k", "K pre-RoPE")):
        if f"third.{name}.t-high.centered.r90" not in cells[args.steps[0]]:
            continue
        lines += ["", f"**{title}, inside one frequency third of one head (N×14, N×16 for t-high), centered** — number of heads (of 360) with r90 ≤ 6 dims, then the min – max r90.", "",
                  "| step | " + " | ".join(order) + " |", "|---|" + "---|" * 9]
        for step in args.steps:
            row = []
            for b in order:
                v = cells[step][f"third.{name}.{b}.centered.r90"]
                row.append(f"{int((v <= 6).sum())}; {int(v.min())} – {int(v.max())}")
            lines.append(f"| {step} | " + " | ".join(row) + " |")
    key = "pair.pair-capture.K post-RoPE: head PCs for 90%"
    if key in cells[args.steps[0]]:
        for key, title in ((key, "K post-RoPE"), ("pair.pair-capture.K pre-RoPE: head PCs needed for 90% of this", "K pre-RoPE")):
            lines += ["", f"**{title}: leading head principal components (of 128) needed for 90% of one pair's centered variance** — number of (layer, head, pair) cells needing ≤ 16; 2520 cells per band (2880 for t-high).", "",
                      "| step | " + " | ".join(order) + " |", "|---|" + "---|" * 9]
            for step in args.steps:
                v = cells[step][key]
                lines.append(f"| {step} | " + " | ".join(str(int((v[:, :, list(BANDS[b])] <= 16).sum())) for b in order) + " |")
    text = "\n".join(lines) + "\n"
    (out / f"acts-{args.prompt}-tables.md").write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("weights", "acts", "steps", "tables"))
    ap.add_argument("--weights", default="out/rank-scan/weights-wan.pt")
    ap.add_argument("--acts", default="out/rank-scan/acts")
    ap.add_argument("--out", default="out/rank-scan/figures")
    ap.add_argument("--prompt", default="p03")
    ap.add_argument("--step", type=int, default=20)
    ap.add_argument("--steps", type=int, nargs="+", default=[1, 5, 10, 15, 20], help="for `steps`: denoising steps already rendered with `acts`")
    ap.add_argument("--figures", choices=("all", "core"), default="all", help="for `acts`: core = head and pair-capture maps only")
    args = ap.parse_args()
    {"weights": weights, "acts": acts, "steps": steps, "tables": tables}[args.what](args)


if __name__ == "__main__":
    main()
