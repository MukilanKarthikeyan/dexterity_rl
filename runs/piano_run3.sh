#!/bin/bash
# robot pianist p3 (2026-12-10): unweighted keys first (dynamics later), reward p3 (no free reward for silence; +2 per note down
# on time, -1 per wrong key; fingers steered to their next key; wrist 12 mm lower). Two runs side by side:
#   piano_v3_twinkle: Twinkle (right hand) only, RoboPianist-style, as a check that these hands can play a piece at all
#   piano_v3:         one policy for all music, random five-finger exercises with the level curriculum
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
$C 8G $P src/piano_render.py --loop runs/piano_v3_twinkle --every 30 > runs/logs/piano_v3_twinkle_renders.log 2>&1 &
$C 8G $P src/piano_render.py --loop runs/piano_v3 --every 30 > runs/logs/piano_v3_renders.log 2>&1 &
$C 16G $P src/piano_ppo.py --out runs/piano_v3_twinkle --workers 4 --per_worker 8 --horizon 64 --max_minutes 360 --reward_v p3 --piece twinkle-right > runs/logs/piano_v3_twinkle.log 2>&1 &
$C 24G $P src/piano_ppo.py --out runs/piano_v3 --workers 6 --per_worker 8 --horizon 64 --max_minutes 480 --reward_v p3 > runs/logs/piano_v3.log 2>&1
wait
for r in piano_v3_twinkle piano_v3; do $C 8G $P src/piano_render.py --ckpt runs/$r/piano_last.pt --out runs/$r/renders/final >> runs/logs/${r}_renders.log 2>&1; done
$P src/ckpt_registry.py register --task pianist --tag piano-p3-twinkle --src runs/piano_v3_twinkle/piano_last.pt --inputs "privileged state (1306)" --notes "reward p3, Twinkle (right hand) only"
$P src/ckpt_registry.py register --task pianist --tag piano-p3 --src runs/piano_v3/piano_last.pt --inputs "privileged state (1306)" --notes "reward p3, random five-finger exercises"
echo "piano v3 done $(date)"
