#!/bin/bash
# Overnight 2026-12-16 -> 00:10 PST (03:10 EST) hard stop, own jobs only:
#   full DroQ (UTD 20) on the Nocturne, plus K PPO experts on the first K wave-1 FürElise clips (data/expert_clips.json).
#   Every job is wrapped in `timeout` to end by 00:05 PST; experts stop training at 23:40 for final renders.
# usage: bash runs/overnight_1216.sh K
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python; K=${1:-4}
END=$(date -d "today 00:05" +%s); [ $END -lt $(date +%s) ] && END=$(date -d "tomorrow 00:05" +%s)
TRAIN_END=$((END - 25*60)); left() { echo $(( $1 - $(date +%s) )); }
mins=$(( ( TRAIN_END - $(date +%s) ) / 60 ))
echo "overnight start $(date), K=$K experts, training $mins min"
timeout $(left $END) $C 16G $P src/piano_sac.py --out runs/droq_nocturne --piece nocturne-rousseau --reward_v p4 --obs_v events \
   --workers 3 --per_worker 4 --utd 20 --max_minutes $mins > runs/logs/droq_nocturne.log 2>&1 & T="$!"
timeout $(left $END) $C 6G $P src/piano_render.py --loop runs/droq_nocturne --every 60 --piece nocturne-rousseau --no_video > runs/logs/droq_nocturne_renders.log 2>&1 & R="$!"
CLIPS=$($P -c "import json;c=json.load(open('data/expert_clips.json'));print(' '.join([k for k,v in c.items() if v['wave']==1][:$K]))")
for clip in $CLIPS; do
  timeout $(left $END) $C 12G $P src/piano_ppo.py --out runs/expert_$clip --piece $clip --reward_v p4 --obs_v events --workers 3 --per_worker 16 \
     --horizon 64 --max_minutes $mins > runs/logs/expert_$clip.log 2>&1 & T="$T $!"
  timeout $(left $END) $C 6G $P src/piano_render.py --loop runs/expert_$clip --every 60 --piece $clip --no_video > runs/logs/expert_${clip}_renders.log 2>&1 & R="$R $!"
done
wait $T                     # trainers only; then stop the hourly render loops (they would idle 10 min before exiting)
kill $R 2>/dev/null; sleep 5
for clip in $CLIPS; do      # final renders with video (best-by-render is chosen afterwards from the hourly renders)
  timeout $(left $END) $C 6G $P src/piano_render.py --ckpt runs/expert_$clip/piano_last.pt --out runs/expert_$clip/renders/final --piece $clip >> runs/logs/expert_${clip}_renders.log 2>&1 &
done
timeout $(left $END) $C 6G $P src/piano_render.py --ckpt runs/droq_nocturne/piano_last.pt --out runs/droq_nocturne/renders/final --piece nocturne-rousseau >> runs/logs/droq_nocturne_renders.log 2>&1 &
wait
echo "overnight done $(date)"
