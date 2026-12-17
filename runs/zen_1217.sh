#!/bin/bash
# Zen-mode (run-to-stall) long-horizon typing test, after the t4 staircase finishes: t4 (touch typing) then t3 (hunt-and-peck),
# 4 sequences each of held-out prose, random words and original stories; every trial types fresh text until it stalls
# (cap 5000 words, then censored), 20000 words per sequence.
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; C=~/lio_eval/bin/capped; P=.venv/bin/python
while [ ! -f runs/horizon_t4/trials.json ]; do sleep 30; done
for m in "t4 checkpoints/typing/typing-t4-touch.pt" "t3 checkpoints/typing/typing-t3-corpus.pt"; do set -- $m
  $C 24G $P src/typing_horizon.py --ckpt $2 --out runs/zen_$1 --zen --cap 5000 --budget 20000 --kinds prose,words,story --seqs 4 --jobs 12 > runs/logs/zen_$1.log 2>&1
done
echo "zen done $(date)"
