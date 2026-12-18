#!/bin/bash
# 2026-12-17 evening: (A) 60 s excerpt video + Blender export of t5 now (light, beside the peer's grip-ablation run);
# (B) after the peer's run: 1 h "ss" fine-tune of t5, full-keyboard + lowercase zen tests, then the same excerpt from the fine-tune.
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; C=~/lio_eval/bin/capped; P=.venv/bin/python
TXT="$(cat runs/typing_excerpt_60s.txt)"
excerpt() {   # $1 ckpt, $2 tag
  nice -n 5 $C 8G $P src/typing_render.py --ckpt $1 --out runs/typing_excerpt/$2 --slow 1 --no_test --prompt "$TXT" > runs/logs/excerpt_$2.log 2>&1 &
  nice -n 5 $C 8G $P src/export_blender.py --task typing --ckpt $1 --prompt "$TXT" --name typing_excerpt_$2 > runs/logs/excerpt_blender_$2.log 2>&1 &
  wait
}
echo "A start $(date)"
$P src/export_blender.py --task typing --rig --ckpt runs/typing_v5/typing_last.pt --name rig_typing_full.npz > runs/logs/excerpt_rig.log 2>&1
excerpt runs/typing_v5/typing_last.pt t5
echo "A done $(date)"
while pgrep -f "[a]fter_piano_abl.sh" > /dev/null; do sleep 60; done
echo "B start $(date)"
$C 32G $P src/typing_ppo.py --out runs/typing_v5_ss --init runs/typing_v5/typing_last.pt --workers 12 --per_worker 8 --horizon 64 --max_minutes 60 \
   --reward_v t5 --tokens 40 --max_tokens 40 --p_passage 0.5 --p_letters 0.2 --lr 1e-4 --focus s --p_focus 0.12 > runs/logs/typing_v5_ss.log 2>&1
echo "ft done $(date)"
$C 24G $P src/typing_horizon.py --ckpt runs/typing_v5_ss/typing_last.pt --out runs/zen_t5ss --zen --cap 5000 --budget 20000 \
   --kinds prose,words,story,storyfull,prosefull,mixed --seqs 4 --jobs 12 > runs/logs/zen_t5ss.log 2>&1
$C 24G $P src/typing_horizon.py --ckpt runs/typing_v5/typing_last.pt --out runs/zen_t5full --zen --cap 5000 --budget 20000 \
   --kinds storyfull,prosefull,mixed --seqs 4 --jobs 12 > runs/logs/zen_t5full.log 2>&1
excerpt runs/typing_v5_ss/typing_last.pt t5ss
echo "done $(date)"
