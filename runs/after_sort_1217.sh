#!/bin/bash
# 2026-12-17, the user's list, run right after the chopstick session's sort_v4 ends (it has all cores until ~05:41 PST):
#  1. Blender exports of the 27 git-picked clips + re-renders with the single-hand style + github_archive/ (src/export_picks.py)
#  2. Typing with the touch-typing finger per key + posture/smoothness (reward t4), 4 h: fine-tune t3 and from scratch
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

# ---- 2. touch typing (reward t4): the standard finger for every key + relaxed idle fingers + smooth finger joints, 4 h, 2 arms
#   A: fine-tune the hunt-and-peck typist t3 (perfect at 228 wpm, but only 31-53% of keys with the right finger, posture 0.44)
#   B: from scratch with the token curriculum, in case t3's habits don't unlearn (piano: warm start lost to scratch)
mins=240
$C 24G $P src/typing_ppo.py --out runs/typing_v4_ft --workers 6 --per_worker 8 --horizon 64 --max_minutes $mins --reward_v t4 \
   --init checkpoints/typing/typing-t3-corpus.pt --tokens 4 --max_tokens 40 --p_passage 0.5 --p_letters 0.2 --acc_at 0.85 > runs/logs/typing_v4_ft.log 2>&1 & T="$!"
$C 24G $P src/typing_ppo.py --out runs/typing_v4_scratch --workers 6 --per_worker 8 --horizon 64 --max_minutes $mins --reward_v t4 \
   --tokens 1 --max_tokens 40 --p_passage 0.5 --p_letters 0.2 --acc_at 0.85 > runs/logs/typing_v4_scratch.log 2>&1 & T="$T $!"
R=""
for r in typing_v4_ft typing_v4_scratch; do
  $C 8G $P src/typing_render.py --loop runs/$r --every 60 --slow 4 > runs/logs/${r}_renders.log 2>&1 & R="$R $!"
done
wait $T; kill $R 2>/dev/null; sleep 5
for r in typing_v4_ft typing_v4_scratch; do
  $C 8G $P src/typing_render.py --ckpt runs/$r/typing_last.pt --out runs/$r/renders/final --slow 4 >> runs/logs/${r}_renders.log 2>&1 &
done
wait
echo "after_sort done $(date)"
