#!/bin/bash
# typing t3: same reward as t2, prompts from a typing-test corpus (data/typing_corpus_train.txt) plus random words and letter strings,
# prompt length 4 -> 40 words; renders every 20 min with a 1/4-speed clip and the held-out 2000-character typing test.
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
while pgrep -f "typing_render[.]py --ckpt runs/typing_v2" >/dev/null; do sleep 20; done     # let t2's final render finish first
$C 8G $P src/typing_render.py --loop runs/typing_v3 --every 20 --slow 4 > runs/logs/typing_v3_renders.log 2>&1 &
$C 24G $P src/typing_ppo.py --out runs/typing_v3 --workers 6 --per_worker 8 --horizon 64 --max_minutes 300 --reward_v t2 \
   --init runs/typing_v2/typing_last.pt --tokens 4 --max_tokens 40 --p_passage 0.5 --p_letters 0.2 --acc_at 0.85 > runs/logs/typing_v3.log 2>&1
$C 8G $P src/typing_render.py --ckpt runs/typing_v3/typing_last.pt --out runs/typing_v3/renders/final --slow 4 >> runs/logs/typing_v3_renders.log 2>&1
$P src/ckpt_registry.py register --task typing --tag typing-t3-corpus --src runs/typing_v3/typing_last.pt --inputs "privileged state (286)" \
   --notes "reward t2, trained on typing-test passages + random words/letters, prompts up to 40 words; continued from typing-t2"
echo "typing v3 done $(date)"
