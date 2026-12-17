#!/bin/bash
# Per-song expert cost, SAC vs PPO, queued behind p6 (2026-12-14). Question: what does one per-song expert cost on our setup,
# ahead of training many experts and distilling them into a transformer generalist?
# 4 runs in parallel, 6 h each, identical env: reward p4, p6's event observation, 50 Hz, one piece, no curriculum.
#   twinkle-right      (easy, right hand; PPO reached 0.77 on it in p3 with the grid observation)
#   nocturne-rousseau  (hard, both hands)
# SAC: DroQ-style critics (dropout 0.01 + layer norm), 12 envs, 12 critic updates per vector step (UTD 1).
# PPO: same PPO as p1-p6, 48 envs. Each run has a render loop on its own piece every 60 min.
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
until grep -q "piano v6 done" runs/logs/piano_run6.log 2>/dev/null; do
  pgrep -f "bash runs/piano_run6r?.sh" > /dev/null || break; sleep 60; done
echo "expert cost start $(date)"
for song in twinkle-right nocturne-rousseau; do
  s=${song%%-*}
  $C 6G $P src/piano_render.py --loop runs/expert_sac_$s --every 60 --piece $song > runs/logs/expert_sac_${s}_renders.log 2>&1 &
  $C 6G $P src/piano_render.py --loop runs/expert_ppo_$s --every 60 --piece $song > runs/logs/expert_ppo_${s}_renders.log 2>&1 &
  $C 16G $P src/piano_sac.py --out runs/expert_sac_$s --piece $song --reward_v p4 --obs_v events --workers 3 --per_worker 4 --max_minutes 360 \
     > runs/logs/expert_sac_$s.log 2>&1 & T="$T $!"
  $C 16G $P src/piano_ppo.py --out runs/expert_ppo_$s --piece $song --reward_v p4 --obs_v events --workers 3 --per_worker 16 --horizon 64 \
     --max_minutes 360 > runs/logs/expert_ppo_$s.log 2>&1 & T="$T $!"
done
wait $T                                   # the trainers (render loops stop on their own once checkpoints go stale)
for r in expert_sac_twinkle expert_ppo_twinkle expert_sac_nocturne expert_ppo_nocturne; do
  song=$([ "${r##*_}" = twinkle ] && echo twinkle-right || echo nocturne-rousseau)
  $C 8G $P src/piano_render.py --ckpt runs/$r/piano_last.pt --out runs/$r/renders/final --piece $song >> runs/logs/${r}_renders.log 2>&1
done
echo "expert cost done $(date)"
