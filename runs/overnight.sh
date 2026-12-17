#!/bin/bash
# overnight: v4 teacher fine-tune (lift curriculum) -> student distillation -> eval
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl
C=~/lio_eval/bin/capped
echo "teacher start $(date)"
$C 60G .venv/bin/python src/ppo.py --out runs/teacher_v4 --init runs/teacher_v3_lowlift/teacher_last.pt --pool data/pinch_states_pitch15.pkl --p_pool 0.3 --max_minutes 480 > runs/logs/teacher_v4.log 2>&1
echo "teacher done $(date)"
T=runs/teacher_v4/teacher_best.pt; [ -f $T ] || T=runs/teacher_v4/teacher_last.pt
$C 16G .venv/bin/python src/evaluate.py --ckpt $T --out runs/eval_teacher_v4 --episodes 25 --videos 2 > runs/logs/eval_teacher_v4.log 2>&1
echo "distill start $(date) from $T"
$C 60G .venv/bin/python src/distill.py --teacher $T --out runs/student_v4 --max_minutes 150 > runs/logs/student_v4.log 2>&1
echo "distill done $(date)"
S=runs/student_v4/student_best.pt; [ -f $S ] || S=runs/student_v4/student_last.pt
$C 16G .venv/bin/python src/evaluate.py --ckpt $S --out runs/eval_student_v4 --episodes 25 --videos 2 > runs/logs/eval_student_v4.log 2>&1
echo "all done $(date)"
