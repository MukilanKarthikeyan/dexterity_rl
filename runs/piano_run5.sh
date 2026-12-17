#!/bin/bash
# robot pianist p5, 2026-12-13 evening: toward playing arbitrary music.
# Continues piano-p4-corpus (reward p4) with two changes found in p4's logs:
#   - practice mix moved toward real music: 60% corpus excerpts, 10% scales, 30% exercises (p4: 30/20/50);
#   - curriculum bar lowered from training F1 0.7 to 0.4. p4 never passed 0.7, so it practised at level 0 (half tempo)
#     for all 8 h while the held-out tests run at level 2 (1.4x slower than written): it was tested faster than it practised.
# 12 workers x 4 envs (48 envs, as before); render loop every 30 min (RoboPianist's 8 pieces + 4 held-out excerpts).
cd /home/mukilan/chopsticks; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
$C 8G $P src/piano_render.py --loop runs/piano_v5 --every 30 > runs/logs/piano_v5_renders.log 2>&1 &
$C 32G $P src/piano_ppo.py --out runs/piano_v5 --workers 12 --per_worker 4 --horizon 64 --max_minutes 600 --reward_v p4 \
   --p_corpus 0.6 --p_scale 0.1 --adv_at 0.4 --init checkpoints/pianist/piano-p4-corpus.pt > runs/logs/piano_v5.log 2>&1
sleep 120
$C 8G $P src/piano_render.py --ckpt runs/piano_v5/piano_last.pt --out runs/piano_v5/renders/final >> runs/logs/piano_v5_renders.log 2>&1
$P src/ckpt_registry.py register --task pianist --tag piano-p5-music --src runs/piano_v5/piano_last.pt --inputs "privileged state (1306)" \
   --notes "reward p4, continued from piano-p4-corpus: 60% real-music excerpts, curriculum bar F1 0.4"
echo "piano v5 done $(date)"
