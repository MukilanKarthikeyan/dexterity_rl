#!/bin/bash
# two-hand typing, reward t1: PPO teacher on simulator state, 6 h; periodic renders every 20 min; final render + registration
cd /home/mukilan/chopsticks; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
$C 8G $P src/typing_render.py --loop runs/typing_v1 --every 20 > runs/logs/typing_v1_renders.log 2>&1 &
$C 24G $P src/typing_ppo.py --out runs/typing_v1 --workers 6 --per_worker 8 --horizon 64 --max_minutes 360 --reward_v t1 > runs/logs/typing_v1.log 2>&1
$C 8G $P src/typing_render.py --ckpt runs/typing_v1/typing_last.pt --out runs/typing_v1/renders/final >> runs/logs/typing_v1_renders.log 2>&1
$P src/ckpt_registry.py register --task typing --tag typing-v1 --src runs/typing_v1/typing_last.pt --inputs "privileged state (286)" --notes "two-hand typing, reward t1, prompt-length curriculum"
echo "typing v1 done $(date)"
