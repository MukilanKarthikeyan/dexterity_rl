#!/bin/bash
# Queued 2026-12-17: grip-ablation Blender exports + per-checkpoint success curves.
# Starts only after the piano session's queue (runs/after_sort_1217.sh) and any other training/render jobs are done.
cd "$(dirname "$0")/.."; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
log(){ echo "$(date '+%F %T') $*"; }
busy(){ ps -eo comm=,args= | awk '$1 ~ /^(python|blender)/' | grep -qE "ppo\.py|droq|_render\.py|typing_horizon|export_blender|blender" || pgrep -f "^(bash|/bin/bash) .*after_sort_1217" >/dev/null || [ -e runs/HOLD_ABL_QUEUE ]; }   # real python/blender jobs only, not shells that mention them
log "waiting for the machine (piano queue, training, renders; or runs/HOLD_ABL_QUEUE)"
idle=0; while [ $idle -lt 5 ]; do if busy; then idle=0; else idle=$((idle+1)); fi; sleep 60; done
log "machine idle 5 min, starting"
declare -A CK=([A]=runs/abl_A_current_open [B]=runs/abl_B_textbook_open [C]=runs/abl_C_textbook_fixed [D]=runs/abl_D_current_fixed)

# 1) Success of every saved checkpoint (every 50 PPO iterations ~ 0.23M steps): 25 episodes x 4 objects, seed 7, small (trained) + medium (unseen)
for set in small medium; do for a in A B C D; do for ck in ${CK[$a]}/teacher_0*.pt ${CK[$a]}/teacher_last.pt; do
  it=$(basename $ck .pt); it=${it#teacher_}; out=runs/abl_curve/${a}_${set}_${it}
  [ -f $out/eval.json ] || echo "$C 4G $P src/evaluate.py --ckpt $ck --out $out --episodes 25 --videos 0 --seed 7 --obj_set $set"
done; done; done | xargs -P 12 -I{} bash -c "{} > /dev/null 2>&1"
log "evals: $(ls runs/abl_curve/*/eval.json | wc -l) done"
$P src/plot_abl_curve.py && log "chart -> runs/abl_curve/grip_ablation_curve.png"
# 2) Blender exports (held by runs/HOLD_ABL_BLENDER until the user's updated Blender file arrives)
while [ -e runs/HOLD_ABL_BLENDER ]; do sleep 60; done
log "blender exports starting"
# exports: each arm's final checkpoint, all four small objects, same start pose (seed 7)
for a in A B C D; do for o in cube cylinder sphere pill; do
  echo "$C 6G $P src/export_blender.py --task chopsticks --ckpt ${CK[$a]}/teacher_last.pt --obj $o --seed 7 --name abl_${a}_${o}"
done; done | xargs -P 8 -I{} bash -c "{} >> runs/logs/abl_blender_export.log 2>&1"
d=runs/blender/dexterity_blender_grip_ablation; rm -rf $d; mkdir -p $d
cp runs/blender/abl_?_*.motion.json runs/blender/rig_chopsticks.npz blender/dexterity_addon.py blender/README.md $d/
(cd runs/blender && rm -f dexterity_blender_grip_ablation.zip && zip -qr dexterity_blender_grip_ablation.zip dexterity_blender_grip_ablation)
log "blender: $(ls $d/*.motion.json | wc -l) motions -> runs/blender/dexterity_blender_grip_ablation.zip"

log "done"
