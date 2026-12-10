#!/bin/bash
# Evaluate ablation arms (last checkpoint = equal steps) and the main-line teacher-v6-last on small and medium objects, 2 seeds each.
# usage: runs/eval_ablation.sh A B C D v6
cd "$(dirname "$0")/.."; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
declare -A CK=([A]=runs/abl_A_current_open [B]=runs/abl_B_textbook_open [C]=runs/abl_C_textbook_fixed [D]=runs/abl_D_current_fixed)
for arm in "$@"; do
  if [ "$arm" = v6 ]; then ck=/home/mukilan/chopsticks/checkpoints/chopsticks/teacher-v6-last.pt; else ck=${CK[$arm]}/teacher_last.pt; fi
  for set in small medium; do for seed in 7 123; do
    out=runs/eval_abl_${arm}_${set}_s$seed
    [ -f $out/eval.json ] && continue
    $C 12G $P src/evaluate.py --ckpt $ck --out $out --episodes 25 --videos 1 --seed $seed --obj_set $set > runs/logs/eval_abl_${arm}_${set}_s$seed.log 2>&1
    echo "$arm $set seed$seed: $(grep -o 'overall success.*' runs/logs/eval_abl_${arm}_${set}_s$seed.log)"
  done; done
done
