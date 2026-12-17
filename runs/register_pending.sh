#!/bin/bash
# registers runs still in progress once they finish: chopsticks/teacher-v5, flicking/flick-v1 (after a games evaluation)
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; P=.venv/bin/python
while pgrep -f continue_v5.sh >/dev/null; do sleep 60; done
T=runs/teacher_v5/teacher_best.pt; [ -f $T ] || T=runs/teacher_v5/teacher_last.pt
[ -f $T ] && $P src/ckpt_registry.py register --task chopsticks --tag teacher-v5 --src $T --eval runs/eval_teacher_v5/eval.json --inputs "privileged state (142)" --notes "teacher-v4 continued 4 h from the 5 cm lift stage"
while pgrep -f flick_run.sh >/dev/null; do sleep 60; done
~/lio_eval/bin/capped 16G $P src/flick_games.py --ckpt runs/flick_v2/flick_last.pt --out runs/flick_v2_games --episodes 40 --videos 2 > runs/logs/flick_v2_games.log 2>&1
$P src/ckpt_registry.py register --task flicking --tag flick-v2 --src runs/flick_v2/flick_last.pt --eval runs/flick_v2_games/games.json --inputs "privileged state + velocity command (109)" --notes "flick-v1 continued with per-game precision curricula, 60% football, low-angle football planner; carrom pocketing + paper-football field goals"
echo "registered all $(date)"
