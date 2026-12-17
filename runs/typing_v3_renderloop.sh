#!/bin/bash
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl
exec ~/lio_eval/bin/capped 8G .venv/bin/python src/typing_render.py --loop runs/typing_v3 --every 20 --slow 4 >> runs/logs/typing_v3_renders.log 2>&1
