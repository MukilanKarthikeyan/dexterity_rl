#!/bin/bash
# After the A/D chain finishes: train B and C, then evaluate all arms + teacher-v6-last.
cd "$(dirname "$0")/.."
while pgrep -f "ablation.sh A D" > /dev/null; do sleep 60; done
runs/ablation.sh B C
runs/eval_ablation.sh A D B C v6
