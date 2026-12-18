#!/bin/bash
# After typing_v5 finishes: zen (run-to-stall) test on t5, same settings as t4/t3, then release the peer's grip-ablation hold.
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; C=~/lio_eval/bin/capped; P=.venv/bin/python
until grep -q "^done " runs/logs/typing_t5_run.log; do sleep 60; done
echo "zen t5 start $(date)"
$C 24G $P src/typing_horizon.py --ckpt runs/typing_v5/typing_last.pt --out runs/zen_t5 --zen --cap 5000 --budget 20000 --kinds prose,words,story --seqs 4 --jobs 12 > runs/logs/zen_t5.log 2>&1
echo "zen t5 exit $? $(date)"
rm -f /home/mukilan/dexterity_rl/.claude/worktrees/grip-ablation/runs/HOLD_ABL_QUEUE
echo "released ablation hold $(date)"
