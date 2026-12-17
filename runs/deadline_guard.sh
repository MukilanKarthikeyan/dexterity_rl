#!/bin/bash
# Hard stop for every training/eval/render job on this machine (all sessions), so everything is finished by
# 06:30 CST = 04:30 PST on Fri 2026-12-11. Run by a systemd user timer at 04:20 and again at 04:28 PST.
# Order: wrapper scripts first (so they cannot start a next stage), then the python jobs (SIGTERM, then SIGKILL).
# ppo.py / piano_ppo.py save *_last.pt every iteration, so a stop loses at most one iteration.
U=$(id -un)
LOG=/home/mukilan/dexterity_rl/runs/logs/deadline_guard.log
echo "=== deadline guard $(date)" >> $LOG
pat_sh='bash (\./)?runs/[A-Za-z0-9_./-]+\.sh'
pat_py='python[0-9.]* (-u )?src/[A-Za-z0-9_]*(ppo|train|distill|student|render|eval|ablation|pickup)[A-Za-z0-9_]*\.py'
pgrep -af -u "$U" "$pat_sh"  | grep -v deadline_guard >> $LOG
pgrep -af -u "$U" "$pat_py" >> $LOG
for p in $(pgrep -u "$U" -f "$pat_sh"); do [ "$p" != "$$" ] && kill -TERM "$p" 2>/dev/null; done
pkill -TERM -u "$U" -f "$pat_py"
for i in $(seq 60); do pgrep -u "$U" -f "$pat_py" > /dev/null || break; sleep 1; done
pkill -KILL -u "$U" -f "$pat_py" && echo "SIGKILL needed" >> $LOG
echo "left: $(pgrep -fc -u "$U" "$pat_py") training processes" >> $LOG
