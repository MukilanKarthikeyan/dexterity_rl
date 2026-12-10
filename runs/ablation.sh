#!/bin/bash
# Grip x hand ablation (2x2), step-matched, from scratch, v6 reward (drop 60, slip 2), curriculum lift 3->6 cm then spawn 2->6 cm.
#   A current/open   B textbook/open   C textbook/fixed   D current/fixed
# usage: runs/ablation.sh A D        (arms run one after another)
# 48 envs per arm (same batch, same env seeds 0-47); split 6x8 while the piano PPO run is alive (~7 cores), 12x4 after.
cd "$(dirname "$0")/.."; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
STEPS=${STEPS:-10000000}
mkdir -p runs/logs
declare -A GRIP=([A]=current [B]=textbook [C]=textbook [D]=current) HAND=([A]=open [B]=open [C]=fixed [D]=fixed)
for arm in "$@"; do
  np=$(pgrep -fc "piano_ppo.py --out"); W=12; [ "$np" -gt 0 ] && W=6; [ "$np" -gt 8 ] && W=4   # piano trainers own most cores: stay small
  name=abl_${arm}_${GRIP[$arm]}_${HAND[$arm]}
  echo "$name start $(date) workers=$W"
  $C 24G $P src/ppo.py --out runs/$name --grip ${GRIP[$arm]} --hand ${HAND[$arm]} --drop_pen 60 --slip_pen 2 \
      --workers $W --per_worker $((48 / W)) --max_steps $STEPS --seed 0 > runs/logs/$name.log 2>&1
  echo "$name done $(date) rc=$?"
done
