#!/bin/bash
# robot pianist p1: two Wuji hands on RoboPianist's 88-key piano, RoboPianist's reward (key press + fingering + energy),
# trained on random two-hand five-finger exercises (level 0 -> 4), scored on RoboPianist's pieces every 30 min.
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
$C 8G $P src/piano_render.py --loop runs/piano_v1 --every 30 > runs/logs/piano_v1_renders.log 2>&1 &
$C 24G $P src/piano_ppo.py --out runs/piano_v1 --workers 6 --per_worker 8 --horizon 64 --max_minutes 420 --reward_v p1 > runs/logs/piano_v1.log 2>&1
$C 8G $P src/piano_render.py --ckpt runs/piano_v1/piano_last.pt --out runs/piano_v1/renders/final >> runs/logs/piano_v1_renders.log 2>&1
$P src/ckpt_registry.py register --task pianist --tag piano-p1 --src runs/piano_v1/piano_last.pt --inputs "privileged state (1306)" \
   --notes "reward p1 (RoboPianist's), random five-finger exercises; scored on RoboPianist's pieces"
echo "piano v1 done $(date)"
