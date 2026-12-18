#!/bin/bash
# 2026-12-18: 1 h "repeat" fine-tune of t5-ss (every repeated key and same-finger pair, --focus repeat), started when the
# machine is free (peer's sort_v5 + camera student, until ~16:00 PST): waits for load avg < 3 for 10 min in a row and no
# runs/HOLD_TYPING file. Then zen on all six kinds, the standard eval, and the 60 s excerpt + Blender export.
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; C=~/lio_eval/bin/capped; P=.venv/bin/python
TXT="$(cat runs/typing_excerpt_60s.txt)"
echo "waiting $(date)"; ok=0
while [ $ok -lt 10 ]; do
  l=$(cut -d' ' -f1 /proc/loadavg)
  if [ ! -e runs/HOLD_TYPING ] && awk "BEGIN{exit !($l < 3)}"; then ok=$((ok+1)); else ok=0; fi
  sleep 60
done
echo "start $(date)"
$C 32G $P src/typing_ppo.py --out runs/typing_v5_rep --init runs/typing_v5_ss/typing_last.pt --workers 12 --per_worker 8 --horizon 64 --max_minutes 60 \
   --reward_v t5 --tokens 40 --max_tokens 40 --p_passage 0.5 --p_letters 0.2 --lr 1e-4 --focus repeat --p_focus 0.12 > runs/logs/typing_v5_rep.log 2>&1
echo "ft done $(date)"
$C 24G $P src/typing_horizon.py --ckpt runs/typing_v5_rep/typing_last.pt --out runs/zen_t5rep --zen --cap 5000 --budget 20000 \
   --kinds prose,words,story,storyfull,prosefull,mixed --seqs 4 --jobs 12 > runs/logs/zen_t5rep.log 2>&1
echo "zen done $(date)"
$C 8G $P src/typing_eval.py --out reports/typing/eval.json --seeds 5 --jobs 3 t5rep=runs/typing_v5_rep/typing_last.pt > runs/logs/typing_eval_t5rep.log 2>&1 &
$C 8G $P src/typing_render.py --ckpt runs/typing_v5_rep/typing_last.pt --out runs/typing_excerpt/t5rep --slow 1 --no_test --prompt "$TXT" > runs/logs/excerpt_t5rep.log 2>&1 &
$C 8G $P src/export_blender.py --task typing --ckpt runs/typing_v5_rep/typing_last.pt --prompt "$TXT" --name typing_excerpt_t5rep > runs/logs/excerpt_blender_t5rep.log 2>&1 &
wait
echo "done $(date)"
