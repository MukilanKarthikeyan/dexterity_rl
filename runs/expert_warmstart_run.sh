#!/bin/bash
# Warm-start test (2026-12-16): does starting a per-piece PPO expert from p6 make it cheaper?
# Same settings as runs/expert_ppo_nocturne (from scratch) except --init from p6. Compare by env steps.
# Pass: render F1 >= 0.72 by 4.6M steps (2x faster than scratch). Stop at 9.2M steps or 3 h.
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
echo "warmstart start $(date)"
mkdir -p runs/expert_ppo_nocturne_ws
$C 6G $P src/piano_render.py --loop runs/expert_ppo_nocturne_ws --every 30 --piece nocturne-rousseau > runs/logs/expert_ppo_nocturne_ws_renders.log 2>&1 &
$C 16G $P src/piano_ppo.py --out runs/expert_ppo_nocturne_ws --init runs/piano_v6r/piano_last.pt --piece nocturne-rousseau --reward_v p4 --obs_v events \
   --workers 3 --per_worker 16 --horizon 64 --max_minutes 180 --max_steps 9.2e6 > runs/logs/expert_ppo_nocturne_ws.log 2>&1
$C 8G $P src/piano_render.py --ckpt runs/expert_ppo_nocturne_ws/piano_last.pt --out runs/expert_ppo_nocturne_ws/renders/final --piece nocturne-rousseau >> runs/logs/expert_ppo_nocturne_ws_renders.log 2>&1
echo "warmstart done $(date)"
