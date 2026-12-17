#!/bin/bash
# robot pianist p2: the weighted piano (hidden hammer action: a note sounds only if the key is struck hard enough for its
# hammer to reach the string; loudness = hammer speed). Reward p2 = RoboPianist's terms + strike term. Random two-hand
# five-finger exercises (level 0 -> 4, advance on sounded-note F1), scored on RoboPianist's pieces every 30 min, with sound.
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
$C 8G $P src/piano_render.py --loop runs/piano_v2 --every 30 > runs/logs/piano_v2_renders.log 2>&1 &
$C 24G $P src/piano_ppo.py --out runs/piano_v2 --workers 6 --per_worker 8 --horizon 64 --max_minutes 480 --reward_v p2 --weighted > runs/logs/piano_v2.log 2>&1
$C 8G $P src/piano_render.py --ckpt runs/piano_v2/piano_last.pt --out runs/piano_v2/renders/final >> runs/logs/piano_v2_renders.log 2>&1
$P src/ckpt_registry.py register --task pianist --tag piano-p2-weighted --src runs/piano_v2/piano_last.pt --inputs "privileged state (1306)" \
   --notes "weighted piano (hammer action), reward p2 (RoboPianist's + strike), random five-finger exercises; scored on RoboPianist's pieces"
echo "piano v2 done $(date)"
