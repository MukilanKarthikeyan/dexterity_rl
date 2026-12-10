#!/bin/bash
# robot pianist, 2026-12-10 afternoon. Two runs side by side:
#   piano_v4:      reward p4 = everything ported from typing (50 Hz, ±1 rad finger actions, smoothness, typing proximity,
#                  idle-finger hover, clean/on-time note bonuses, held-key penalty, press hysteresis, start noise,
#                  held-out-key scale practice) + full note bonus only with the score's finger (use all ten fingers).
#                  From scratch (actions and control rate changed).
#   piano_v3_cont: the p3 general policy continued for another 8 h (started separately; this script waits for it).
cd /home/mukilan/chopsticks; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
$C 24G $P src/piano_ppo.py --out runs/piano_v4 --workers 6 --per_worker 8 --horizon 64 --max_minutes 480 --reward_v p4 > runs/logs/piano_v4.log 2>&1
while pgrep -f "piano_pp[o].py --out runs/piano_v3_cont" > /dev/null; do sleep 60; done
for r in piano_v4 piano_v3_cont; do $C 8G $P src/piano_render.py --ckpt runs/$r/piano_last.pt --out runs/$r/renders/final >> runs/logs/${r}_renders.log 2>&1; done
$P src/ckpt_registry.py register --task pianist --tag piano-p4 --src runs/piano_v4/piano_last.pt --inputs "privileged state (1306)" --notes "reward p4 (typing ports + score's finger), exercises + held-out-key scales"
$P src/ckpt_registry.py register --task pianist --tag piano-p3-16h --src runs/piano_v3_cont/piano_last.pt --inputs "privileged state (1306)" --notes "reward p3, continued 8 h from piano-p3"
echo "piano v4 done $(date)"
