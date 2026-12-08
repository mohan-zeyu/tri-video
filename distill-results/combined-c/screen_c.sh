#!/bin/bash
# Screen the three combined C selections (mean mode only; zero pairs fixed at 0, NoPE pairs unrotated), nothing exempt.
set -uo pipefail
cd /mnt/data/lab-user/tri-video-c16-3bc10ba
P=/dev/shm/tri-center-runtime/bin/python; O=out/lowthird; SNAP=/dev/shm/tri-wan-snapshot; TRAJ=out/distill-traj-val
log() { echo "[$(date +%FT%T)] $*"; }
until [ $(ls $TRAJ/*/meta.json 2>/dev/null | wc -l) -ge 32 ] && ! pgrep -f "scripts/dump_teacher_trajectories.py --split val" >/dev/null; do sleep 60; done
log "dump complete: $(ls $TRAJ/*/meta.json | wc -l) prompts"
idle_gpus() {
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | while IFS=', ' read -r i u m g; do
    [ "$i" = 4 ] && continue; echo "$busy" | grep -q "$u" && continue; [ "$m" -lt 32 ] && [ "$g" -eq 0 ] && echo $i; done
}
pending=(C0.0003 C0.001 C0.003); declare -A used
while [ ${#pending[@]} -gt 0 ]; do
  for g in $(idle_gpus); do
    [ ${#pending[@]} -eq 0 ] && break
    [ -n "${used[$g]:-}" ] && kill -0 ${used[$g]} 2>/dev/null && continue
    n=${pending[0]}; pending=("${pending[@]:1}")
    log "screen $n on GPU $g"
    CUDA_VISIBLE_DEVICES=$g WAN_SNAPSHOT=$SNAP $P -u scripts/screen_selections.py --traj $TRAJ --val-prompts 32 \
      --selection $O/sel-$n/selection.pt --statistics $O/sel-$n/pair-statistics.pt --variants policy --modes mean \
      --out $O/screen-$n --bypass '{}' --snapshot $SNAP > $O/screen-$n.log 2>&1 &
    used[$g]=$!; sleep 90
  done
  sleep 30
done
wait
for n in C0.0003 C0.001 C0.003; do log "$n $(cat $O/screen-$n/complete.json 2>/dev/null | head -c 600 || echo MISSING)"; done
log "SCREEN C DONE"
