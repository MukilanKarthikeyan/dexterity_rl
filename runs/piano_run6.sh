#!/bin/bash
# robot pianist p6, 2026-12-14: how the robot sees the notes (obs_v "events"), everything else as p5.
#   p1-p5 saw RoboPianist's piano roll: 88 keys x the next 0.4 s as a fixed grid, so the same pattern an octave higher was a
#   different input, and nothing beyond 0.4 s was visible. p6 sees what a real robot could know: proprioception (fingertips in
#   the wrist frame), the 24 keys under each hand as a camera would see them (in the wrist frame), and the next 24 notes up to
#   2 s ahead, each with its key's position in its hand's wrist frame and relative to its assigned fingertip.
#   Reward p4, mix 60% real music / 10% scales / 30% exercises, curriculum bar 0.4 (as p5). From scratch: the input changed.
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
$C 8G $P src/piano_render.py --loop runs/piano_v6 --every 30 > runs/logs/piano_v6_renders.log 2>&1 &
$C 32G $P src/piano_ppo.py --out runs/piano_v6 --workers 12 --per_worker 4 --horizon 64 --max_minutes 600 --reward_v p4 --obs_v events \
   --p_corpus 0.6 --p_scale 0.1 --adv_at 0.4 > runs/logs/piano_v6.log 2>&1
sleep 120
$C 8G $P src/piano_render.py --ckpt runs/piano_v6/piano_last.pt --out runs/piano_v6/renders/final >> runs/logs/piano_v6_renders.log 2>&1
$P src/ckpt_registry.py register --task pianist --tag piano-p6-events --src runs/piano_v6/piano_last.pt --inputs "proprioception + wrist-frame keys + note list (1030)" \
   --notes "reward p4, notes as a list in the wrist frame (2 s ahead), from scratch; 60% real music, curriculum bar 0.4"
echo "piano v6 done $(date)"
