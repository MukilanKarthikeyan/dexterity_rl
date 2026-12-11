#!/bin/bash
# Chopstick pick-up stage (src/pickup_env.py): reverse curriculum from "sticks knocked loose in the grip" to "both sticks on the table".
# Starts once ablation arm C has finished training; 48 envs split by the piano load like runs/ablation.sh.
cd "$(dirname "$0")/.."; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
RUN=${RUN:-pickup_v1}; INIT=${INIT:+--init $INIT}
until grep -q "abl_C_textbook_fixed done" runs/logs/ablation_queue.log 2>/dev/null; do sleep 60; done
np=$(pgrep -fc "piano_ppo.py --out"); W=12; [ "$np" -gt 0 ] && W=6; [ "$np" -gt 8 ] && W=4
echo "$RUN start $(date) workers=$W"
$C 24G $P src/ppo.py --task pickup --out runs/$RUN $INIT --workers $W --per_worker $((48 / W)) --horizon 96 --max_minutes 600 --seed 0 > runs/logs/$RUN.log 2>&1
echo "$RUN done $(date) rc=$?"
