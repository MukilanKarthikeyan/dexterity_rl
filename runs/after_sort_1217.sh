#!/bin/bash
# 2026-12-17, the user's list, run right after the chopstick session's sort_v4 ends (it has all cores until ~05:41 PST):
#  1. Blender exports of the 27 git-picked clips + re-renders with the single-hand style + github_archive/ (src/export_picks.py)
#  2. Retrain wave-1 experts with correct fingers + posture/smoothness (reward p4s), resumed from their p4 weights, 4 h each
# usage: setsid nohup bash runs/after_sort_1217.sh > runs/logs/after_sort_1217.log 2>&1 &
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
echo "waiting for sort_v4 $(date)"
while pgrep -f "src/ppo.py --task sort" > /dev/null; do sleep 60; done
echo "sort_v4 gone (no ppo.py --task sort), starting $(date)"; uptime

# ---- 1a. re-render the picked piano / typing clips with render_style.style_hands (6 at a time)
RR=runs/github_rerender; mkdir -p $RR
pr() { # id ckpt piece
  [ -f $RR/$1.webm ] && return
  $C 6G $P src/piano_render.py --ckpt $2 --out $RR/_$1 --piece $3 --slow 1 > $RR/_$1.log 2>&1 && cp $RR/_$1/$3.webm $RR/$1.webm; }
tr() { # id ckpt prompt
  [ -f $RR/$1.webm ] && return
  $C 6G $P src/typing_render.py --ckpt $2 --out $RR/_$1 --prompt "$3" --no_test --slow 1 > $RR/_$1.log 2>&1 && cp $RR/_$1/p0_${3// /_}.webm $RR/$1.webm; }
pr ex_ppo_nocturne runs/expert_ppo_nocturne/piano_04000.pt nocturne-rousseau &
pr ex_ppo_twinkle runs/expert_ppo_twinkle/piano_04100.pt twinkle-right &
pr ex_sac_twinkle runs/expert_sac_twinkle/piano_last.pt twinkle-right &
pr p6_c-major-scale-both runs/piano_v6r/piano_last.pt c-major-scale-both &
pr p6_chord-progression runs/piano_v6r/piano_last.pt chord-progression &
pr p6_twinkle-right runs/piano_v6r/piano_last.pt twinkle-right &
wait
pr pn_p4_c-major-scale-both checkpoints/pianist/piano-p4-corpus.pt c-major-scale-both &
pr pn_p4_chord-progression checkpoints/pianist/piano-p4-corpus.pt chord-progression &
pr pn_p4_twinkle-right checkpoints/pianist/piano-p4-corpus.pt twinkle-right &
tr ty_typing_v1_it00700_p1 runs/typing_v1/typing_00700.pt "and you" &
tr ty_typing_v1_it00700_p5 runs/typing_v1/typing_00700.pt "hello world" &
tr ty_typing_v2_it00700_p5 runs/typing_v2/typing_00700.pt "hello world" &
wait
ls $RR/*.webm | wc -l; echo "re-renders done $(date)"

# ---- 1b. Blender motions for every pick (6 processes), then pack github_archive/
$C 24G $P src/export_picks.py --jobs 6 --only export
$P src/export_picks.py --only pack
du -sh github_archive/*; echo "archive done $(date)"

# ---- 2. correct fingers + posture: resume the 6 started wave-1 experts with reward p4s for 4 h (6 runs x 3 workers x 16 envs)
mins=240
CLIPS=$($P -c "import json;c=json.load(open('data/expert_clips.json'));print(' '.join([k for k,v in c.items() if v['wave']==1][:6]))")
T=""; R=""
for clip in $CLIPS; do
  out=runs/expert_${clip}_p4s
  $C 12G $P src/piano_ppo.py --out $out --piece $clip --reward_v p4s --obs_v events --workers 3 --per_worker 16 --horizon 64 \
     --init runs/expert_$clip/piano_last.pt --max_minutes $mins > runs/logs/expert_${clip}_p4s.log 2>&1 & T="$T $!"
  $C 6G $P src/piano_render.py --loop $out --every 60 --piece $clip --no_video > runs/logs/expert_${clip}_p4s_renders.log 2>&1 & R="$R $!"
done
wait $T; kill $R 2>/dev/null; sleep 5
for clip in $CLIPS; do
  $C 6G $P src/piano_render.py --ckpt runs/expert_${clip}_p4s/piano_last.pt --out runs/expert_${clip}_p4s/renders/final --piece $clip >> runs/logs/expert_${clip}_p4s_renders.log 2>&1 &
done
wait
echo "after_sort done $(date)"
