"""Pool PR #2's per-pair attention-score attribution over the 64 calibration prompts, per cell.

For every prompt d0000-d0063 (calibration split only; the screen's held-out prompts d0064-d0095 are not used) and
every cell [layer 30, step 20, branch 2, head 12], own_share[f] = var_own[f] / row_var: pair f's own row-centred
logit-contribution variance relative to the variance of the full logit row (both means over all queries, every
key). adv_share[f] = adv[f] / sum_g adv[g] (attention-weighted advantage share). Each is then averaged equally over
the 64 prompts. Prints quantiles and the number of pairs per cell under thresholds, per layer and per frequency
third (t/h/w high 0-7/22-28/43-49, mid 8-13/29-35/50-56, low 14-21/36-42/57-63).
"""
import json, sys
from pathlib import Path
import torch

rec_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
ids = [f"d{i:04d}" for i in range(64)]
own = adv = None
for pid in ids:
    r = torch.load(rec_dir / f"{pid}.pt", map_location="cpu", weights_only=False)
    o = (r["var_own"].double() / r["row_var"].double().unsqueeze(-1))
    a = r["adv"].double(); a = a / a.sum(-1, keepdim=True)
    own = o if own is None else own + o
    adv = a if adv is None else adv + a
own /= len(ids); adv /= len(ids)
torch.save({"own_share": own.float(), "adv_share": adv.float(), "prompts": ids,
            "scope": "per cell [layer, step, branch, head, pair]; var_own/row_var and adv/sum(adv) per prompt, "
                     "equal mean over the 64 calibration prompts; teacher; every query x every key"}, out)
third = torch.zeros(64, dtype=torch.long)
for lo, mid, hi in ((range(0, 8), range(8, 14), range(14, 22)), (range(22, 29), range(29, 36), range(36, 43)),
                    (range(43, 50), range(50, 57), range(57, 64))):
    third[list(mid)] = 1; third[list(hi)] = 2
names = ("high", "mid", "low")
print("own_share sum per cell (should be ~1 + cross terms):", float(own.sum(-1).median()))
for t in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2):
    m = own < t
    per_layer = m.sum(-1).double().mean((1, 2, 3))           # mean over steps x branches x heads
    by_third = [float(m[..., third == k].sum(-1).double().mean()) for k in range(3)]
    print(json.dumps({"threshold": t, "pairs_per_cell_mean": round(float(m.sum(-1).double().mean()), 2),
                      "by_third_mean": [round(x, 2) for x in by_third],
                      "per_layer_mean": [round(float(x), 1) for x in per_layer]}))
q = torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], dtype=torch.float64)
for L in (0, 1, 5, 15, 29):
    print("layer", L, {names[k]: [round(float(x), 5) for x in own[L][..., third == k].flatten().quantile(q)] for k in range(3)})
