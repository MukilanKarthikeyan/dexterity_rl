#!/bin/bash
# two-hand typing.  t1 (runs/typing_v1, 21 min) found a loophole: drumming on several keys at once.  t2 continues from t1's weights
# with wrong presses costing more than correct ones earn; prompts lengthen only when >60% complete and >90% accuracy.
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
$C 8G $P src/typing_render.py --loop runs/typing_v2 --every 20 > runs/logs/typing_v2_renders.log 2>&1 &
$C 24G $P src/typing_ppo.py --out runs/typing_v2 --workers 6 --per_worker 8 --horizon 64 --max_minutes 340 --reward_v t2 --init runs/typing_v1/typing_t1_final.pt --tokens 2 --acc_at 0.9 > runs/logs/typing_v2.log 2>&1
$C 8G $P src/typing_render.py --ckpt runs/typing_v2/typing_last.pt --out runs/typing_v2/renders/final >> runs/logs/typing_v2_renders.log 2>&1
$P src/ckpt_registry.py register --task typing --tag typing-t2 --src runs/typing_v2/typing_last.pt --inputs "privileged state (286)" --notes "reward t2 (accuracy-weighted), continued from typing-t1-mash"
echo "typing v2 done $(date)"
