#!/bin/bash
# periodic piano renders (videos + the sound of the keys actually pressed) for runs/piano_v1, every 30 min
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl
exec ~/lio_eval/bin/capped 8G .venv/bin/python src/piano_render.py --loop runs/piano_v1 --every 30 >> runs/logs/piano_v1_renders.log 2>&1
