#!/bin/bash
# Full-tempo benchmark for every remaining piano model (2026-12-16), for the precision/recall Pareto plot.
cd /home/mukilan/dexterity_rl; P=.venv/bin/python
echo "bench-all start $(date)"
~/lio_eval/bin/capped 40G $P -I src/piano_bench.py eval --procs 12 \
  --ckpt runs/piano_v1/piano_last.pt --ckpt runs/piano_v2/piano_last.pt --ckpt checkpoints/pianist/piano-p3.pt \
  --ckpt checkpoints/pianist/piano-p3-twinkle.pt --ckpt runs/piano_v4/piano_last.pt --ckpt runs/piano_v6/piano_last.pt \
  --ckpt runs/expert_ppo_twinkle/piano_04100.pt --ckpt runs/expert_ppo_twinkle/piano_last.pt \
  --ckpt runs/expert_ppo_nocturne/piano_04000.pt --ckpt runs/expert_ppo_nocturne/piano_last.pt \
  --ckpt runs/expert_sac_twinkle/piano_last.pt --ckpt runs/expert_sac_nocturne/piano_last.pt \
  --ckpt runs/expert_ppo_nocturne_ws/piano_last.pt
echo "bench-all done $(date)"
