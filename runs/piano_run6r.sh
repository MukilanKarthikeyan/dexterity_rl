#!/bin/bash
# p6 resume after the power loss on 2026-12-14 17:28 PST (iter 6910, 165 of 600 min, curriculum level 2).
# Same settings as piano_run6.sh; weights, normaliser and log_std from piano_v6/piano_last.pt; Adam state restarts.
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
$C 8G $P src/piano_render.py --loop runs/piano_v6r --every 30 > runs/logs/piano_v6r_renders.log 2>&1 &
$C 32G $P src/piano_ppo.py --out runs/piano_v6r --init runs/piano_v6/piano_last.pt --level 2 --workers 12 --per_worker 4 --horizon 64 \
   --max_minutes 435 --reward_v p4 --obs_v events --p_corpus 0.6 --p_scale 0.1 --adv_at 0.4 > runs/logs/piano_v6r.log 2>&1
sleep 120
$C 8G $P src/piano_render.py --ckpt runs/piano_v6r/piano_last.pt --out runs/piano_v6r/renders/final >> runs/logs/piano_v6r_renders.log 2>&1
$P src/ckpt_registry.py register --task pianist --tag piano-p6-events --src runs/piano_v6r/piano_last.pt --inputs "proprioception + wrist-frame keys + note list (1030)" \
   --notes "reward p4, notes as a list in the wrist frame (2 s ahead), from scratch; 60% real music, curriculum bar 0.4; resumed once after a power loss at 165 min"
echo "piano v6 done $(date)" | tee -a runs/logs/piano_run6.log
