#!/bin/bash
# Full-tempo benchmark (RP1M's 20 GiantMIDI songs, 27.5 s), CPU only, queued after the FürElise labelling (user's order, 2026-12-15).
# Also waits for p6 to finish so its final checkpoint is included.
cd /home/mukilan/dexterity_rl; P=.venv/bin/python
until grep -q "furelise labels done\|download failed" runs/logs/furelise_labels.log 2>/dev/null; do sleep 60; done
until grep -q "piano v6 done" runs/logs/piano_run6.log 2>/dev/null; do sleep 60; done
echo "bench start $(date)"
~/lio_eval/bin/capped 16G $P -I src/piano_bench.py eval --procs 3 \
  --ckpt checkpoints/pianist/piano-p3-16h.pt --ckpt checkpoints/pianist/piano-p4-corpus.pt --ckpt checkpoints/pianist/piano-p5-music.pt \
  --ckpt runs/piano_v5/piano_22800.pt --ckpt runs/piano_v6r/piano_09600.pt --ckpt runs/piano_v6r/piano_13800.pt --ckpt runs/piano_v6r/piano_15800.pt --ckpt runs/piano_v6r/piano_last.pt
echo "bench done $(date)"
