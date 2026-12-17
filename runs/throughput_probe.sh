#!/bin/bash
# Throughput probe (2026-12-16): how many PPO piano experts can share this machine before each slows down.
# k trainers on the Nocturne for 6 min each round; reports per-run and total env steps/s. sort_v1 (chopsticks) shares the CPU until ~21:40.
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
echo "probe start $(date)"
for k in 2 4 6; do
  for i in $(seq 1 $k); do
    $C 12G $P src/piano_ppo.py --out runs/probe/k${k}_$i --piece nocturne-rousseau --reward_v p4 --obs_v events --workers 3 --per_worker 16 \
      --horizon 64 --max_minutes 6 --seed $i > runs/logs/probe_k${k}_$i.log 2>&1 &
  done
  wait
  tot=0; for i in $(seq 1 $k); do f=$(tail -1 runs/probe/k${k}_$i/train_log.csv | cut -d, -f4); tot=$(python3 -c "print($tot+$f)"); echo "k=$k run $i fps $f"; done
  echo "k=$k total fps $tot  load $(cut -d' ' -f1 /proc/loadavg)"
done
echo "probe done $(date)"
