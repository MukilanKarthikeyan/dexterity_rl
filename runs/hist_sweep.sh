#!/bin/bash
# evaluate milestone checkpoints with one protocol for the progress charts; 3 at a time
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
ev(){ [ -f runs/hist/$1/eval.json ] && return; $C 12G $P src/evaluate.py --ckpt $2 --out runs/hist/$1 --episodes 12 --videos 1 > runs/hist/$1.log 2>&1; }
fg(){ [ -f runs/hist/$1/games.json ] && return; $C 12G $P src/flick_games.py --ckpt $2 --out runs/hist/$1 --episodes 30 --videos 1 > runs/hist/$1.log 2>&1; }
ev t_v1_last runs/teacher_v1_pinch_hack/teacher_last.pt & ev t_v2_last runs/teacher_v2_flat_sticks/teacher_last.pt & fg f_v0_last runs/flick_v0_noprec/flick_last.pt & wait
ev t_v4_04000 runs/teacher_v4/teacher_04000.pt & ev t_v4_08050 runs/teacher_v4/teacher_08050.pt & fg f_v1_00500 runs/flick_v1/flick_00500.pt & wait
ev t_v4_09200 runs/teacher_v4/teacher_09200.pt & ev t_v5_02400 runs/teacher_v5/teacher_02400.pt & fg f_v1_01000 runs/flick_v1/flick_01000.pt & wait
ev s_v4_010 runs/student_v4/student_010.pt & ev s_v4_030 runs/student_v4/student_030.pt & fg f_v2_01500 runs/flick_v2/flick_01500.pt & wait
echo "sweep done $(date)"
