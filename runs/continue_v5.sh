#!/bin/bash
# after the overnight chain: continue the teacher from the 5 cm curriculum stage on the otherwise idle machine
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped
while pgrep -f overnight.sh >/dev/null; do sleep 60; done
echo "v5 start $(date)"
$C 60G .venv/bin/python src/ppo.py --out runs/teacher_v5 --init runs/teacher_v4/teacher_last.pt --pool data/pinch_states_pitch15.pkl --p_pool 0.3 --lift_start 0.05 --max_minutes 240 > runs/logs/teacher_v5.log 2>&1
T=runs/teacher_v5/teacher_best.pt; [ -f $T ] || T=runs/teacher_v5/teacher_last.pt
$C 16G .venv/bin/python src/evaluate.py --ckpt $T --out runs/eval_teacher_v5 --episodes 25 --videos 2 > runs/logs/eval_teacher_v5.log 2>&1
echo "v5 done $(date)"
