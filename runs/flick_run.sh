#!/bin/bash
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl
~/lio_eval/bin/capped 24G .venv/bin/python src/flick_ppo.py --out runs/flick_v2 --workers 6 --per_worker 8 --horizon 64 --max_minutes 300 --init runs/flick_v1/flick_last.pt --task_w 0.4,0.6 > runs/logs/flick_v2.log 2>&1
