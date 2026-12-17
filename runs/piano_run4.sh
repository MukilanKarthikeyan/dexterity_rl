#!/bin/bash
# robot pianist, 2026-12-10 afternoon. Two runs side by side:
#   piano_v4c:     reward p4 (typing ports + score's finger), continued from the first 22 min of piano_v4, now practising on
#                  real music too: 30% excerpts from the music21 corpus (Bach chorales, piano pieces, quartet reductions, folk
#                  tunes; auto-fingered; held-out pieces never trained on), 20% G/A/E scales, 50% five-finger exercises.
#   piano_v3_cont: the p3 general policy continued for another 8 h (started separately; this script waits for it).
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
$C 8G $P src/piano_render.py --loop runs/piano_v4c --every 30 > runs/logs/piano_v4c_renders.log 2>&1 &
$C 24G $P src/piano_ppo.py --out runs/piano_v4c --workers 6 --per_worker 8 --horizon 64 --max_minutes 480 --reward_v p4 \
   --p_corpus 0.3 --p_scale 0.2 --init runs/piano_v4/piano_last.pt > runs/logs/piano_v4c.log 2>&1
while pgrep -f "piano_pp[o].py --out runs/piano_v3_cont" > /dev/null; do sleep 60; done
for r in piano_v4c piano_v3_cont; do $C 8G $P src/piano_render.py --ckpt runs/$r/piano_last.pt --out runs/$r/renders/final >> runs/logs/${r}_renders.log 2>&1; done
$P src/ckpt_registry.py register --task pianist --tag piano-p4-corpus --src runs/piano_v4c/piano_last.pt --inputs "privileged state (1306)" --notes "reward p4, exercises + scales + real-music corpus (auto-fingered)"
$P src/ckpt_registry.py register --task pianist --tag piano-p3-16h --src runs/piano_v3_cont/piano_last.pt --inputs "privileged state (1306)" --notes "reward p3, continued 8 h from piano-p3"
echo "piano v4 done $(date)"
