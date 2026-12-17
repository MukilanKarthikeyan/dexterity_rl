#!/bin/bash
# Typing t5: full keyboard (number row, punctuation, both Shifts; capitals and symbols as Shift chords), touch-typing fingers,
# posture + finger-joint smoothness (as t4). From scratch (t4 showed fine-tuning keeps old habits), token curriculum 1 -> 40,
# all cores, 6 h. Waits for the long-horizon typing tests (src/typing_horizon.py) to finish first.
# usage: setsid nohup bash runs/typing_t5_run.sh > runs/logs/typing_t5_run.log 2>&1 &
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
echo "waiting for the horizon tests $(date)"
while pgrep -f "src/typing_horizon.py" > /dev/null || [ ! -f runs/horizon_t3_story/trials.json ]; do sleep 60; done
echo "start $(date)"
$C 8G $P src/typing_render.py --loop runs/typing_v5 --every 60 --slow 4 > runs/logs/typing_v5_renders.log 2>&1 & R="$!"
$C 32G $P src/typing_ppo.py --out runs/typing_v5 --workers 12 --per_worker 8 --horizon 64 --max_minutes 360 --reward_v t5 \
   --tokens 1 --max_tokens 40 --p_passage 0.5 --p_letters 0.2 --acc_at 0.85 > runs/logs/typing_v5.log 2>&1
kill $R 2>/dev/null; sleep 5
$C 8G $P src/typing_render.py --ckpt runs/typing_v5/typing_last.pt --out runs/typing_v5/renders/final --slow 4 >> runs/logs/typing_v5_renders.log 2>&1
echo "done $(date)"
