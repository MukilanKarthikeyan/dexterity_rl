#!/bin/bash
# Deadline: all jobs finished by 04:30 PST Fri Dec 11 (a guard kills stragglers from 04:20).
# At 03:30 stop pickup_v2 cleanly (teacher_last.pt is saved every iteration), then render its progress clips; done well before 04:15.
cd "$(dirname "$0")/.."; export MUJOCO_GL=egl
until [ "$(date +%Y%m%d%H%M)" -ge 202612110330 ]; do sleep 30; done
echo "stopping pickup_v2 $(date)"
pkill -TERM -f "src/ppo.py --task pickup --out runs/pickup_v2" ; sleep 20
grep "^iter" runs/logs/pickup_v2.log | tail -1
timeout 2400 .venv/bin/python -W ignore src/render_pickup.py --run runs/pickup_v2 > runs/logs/render_pickup_v2.log 2>&1
echo "pickup_v2 clips done $(date) rc=$?"
