#!/bin/bash
# 1) camera student distilled from teacher-v5 (171 min); 2) teacher v6 = teacher-v5 + drop/slip penalties. Each evaluated and registered.
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python; T5=checkpoints/chopsticks/teacher-v5.pt
echo "distill start $(date)"
$C 60G $P src/distill.py --teacher $T5 --out runs/student_v5 --max_minutes 150 > runs/logs/student_v5.log 2>&1
S=runs/student_v5/student_best.pt; [ -f $S ] || S=runs/student_v5/student_last.pt
$C 16G $P src/evaluate.py --ckpt $S --out runs/eval_student_v5 --episodes 25 --videos 2 > runs/logs/eval_student_v5.log 2>&1
$P src/ckpt_registry.py register --task chopsticks --tag student-v5-cams --src $S --eval runs/eval_student_v5/eval.json --inputs "4 RGB cameras 96px + proprioception (84)" --notes "distilled from teacher-v5 (171 min) by DAgger"
echo "distill done $(date)"
$C 60G $P src/ppo.py --out runs/teacher_v6 --init $T5 --pool data/pinch_states_pitch15.pkl --p_pool 0.3 --lift_start 0.06 --spawn_r 0.06 --drop_pen 60 --slip_pen 2 --max_minutes 240 > runs/logs/teacher_v6.log 2>&1
for k in best last; do $C 16G $P src/evaluate.py --ckpt runs/teacher_v6/teacher_$k.pt --out runs/eval_teacher_v6_$k --episodes 25 --videos 2 > runs/logs/eval_teacher_v6_$k.log 2>&1
  $P src/ckpt_registry.py register --task chopsticks --tag teacher-v6-$k --src runs/teacher_v6/teacher_$k.pt --eval runs/eval_teacher_v6_$k/eval.json --inputs "privileged state (142)" --notes "teacher-v5 (171 min) + object-drop penalty 60 and slip penalty 2/step, 4 h ($k checkpoint)"; done
echo "v6 done $(date)"
