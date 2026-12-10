#!/bin/bash
# Combined selections (2026-12-07): A NoPE low third; B zero(attn share<=1e-4) + NoPE low third; C B + means by damage_rel<=theta.
set -euo pipefail
cd /mnt/data/lab-user/tri-video-c16-3bc10ba
P=/dev/shm/tri-center-runtime/bin/python; O=out/lowthird
ZERO='{"criterion": "attn_own_share", "combine": "shared", "threshold": 0.0001, "role": "zero"}'
NOPE='{"criterion": "fixed_low", "combine": "shared", "threshold": 0.5, "role": "content_nope", "among": "unassigned"}'   # exactly the low third minus removed pairs (no top-up)
mean() { echo "{\"criterion\": \"damage_rel\", \"combine\": \"shared\", \"threshold\": $1, \"role\": \"mean\", \"among\": \"unassigned\"}"; }
build() {  # name spec
  echo "$2" > $O/spec-$1.json      # a file: select_pairs.py probes --spec as a path first
  [ -e $O/sel-$1/selection.pt ] || CUDA_VISIBLE_DEVICES= $P -u scripts/select_pairs.py --stats out/distill-pair-stats --out $O/sel-$1 \
     --bypass '{}' --score-shares $O/score-share.pt --spec $O/spec-$1.json > $O/sel-$1.log 2>&1
  CUDA_VISIBLE_DEVICES= $P - $O/sel-$1/selection.pt $1 <<'PY'
import sys, torch
v = torch.load(sys.argv[1], map_location="cpu")["variants"]["policy"]
z, n, q, k = v["mask_zero"], v["mask_nope"], v["mask_q"] & ~v["mask_zero"], v["mask_k"] & ~v["mask_zero"]
assert not (n & (v["mask_q"] | v["mask_k"])).any() and torch.equal(q, k)
c = lambda m: m.sum(-1).double()
print(sys.argv[2], "pairs/cell zero %.2f nope %.2f mean %.2f untouched %.2f" % (c(z).mean(), c(n).mean(), c(q).mean(), 64 - c(z | n | q).mean()))
for name, m in (("zero", z), ("nope", n), ("mean", q)):
    print("  %s per layer:" % name, " ".join("%.1f" % x for x in c(m).mean((1, 2, 3)).tolist()))
PY
}
mkdir -p $O
for t in 0.0003 0.001 0.003; do build C$t "{\"policies\": [$ZERO, $NOPE, $(mean $t)], \"wide\": false}"; done
