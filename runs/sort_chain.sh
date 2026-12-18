#!/bin/bash
# After sort_v5 ends: evaluate it (+ clips), train the camera student on it at its final help, evaluate the student (+ clips).
cd "$(dirname "$0")/.."; export MUJOCO_GL=egl; C=~/lio_eval/bin/capped; P=.venv/bin/python
log(){ echo "$(date '+%F %T') $*"; }
while pgrep -f "ppo.py --task sort --level 2 --out runs/sort_v5" >/dev/null; do sleep 30; done
H=$($P -c "import torch;print(torch.load('runs/sort_v5/teacher_last.pt',weights_only=False)['help'])"); log "v5 done, final help $H"
$C 30G $P -W ignore src/sort_eval.py --ckpt runs/sort_v5/teacher_last.pt --name v5 --levels 0,1,2 --helps 1,$H,0 --episodes 100 --clips 3 --clip_help $H,0 2>&1 | grep -v "WARN\|^$"
# the last checkpoint that PASSED a help level (>45% in training) is the fallback teacher if the final one is mid-adaptation
HC=$(ls runs/sort_v5/teacher_help*.pt | sort | head -1); HB=$(basename $HC .pt); HB=${HB#teacher_help}; HB=$($P -c "print(float('$HB'))")
$C 30G $P -W ignore src/sort_eval.py --ckpt $HC --name v5_passed_h$HB --levels 2 --helps $HB --episodes 100 2>&1 | grep -v "WARN\|^$"
SL=$($P -c "import json;print([r['success'] for r in json.load(open('runs/sort_eval/v5.json'))['summary'] if r['level']==2 and r['help']==$H][0])")
SP=$($P -c "import json;print(json.load(open('runs/sort_eval/v5_passed_h$HB.json'))['summary'][0]['success'])")
TCH=runs/sort_v5/teacher_last.pt
if $P -c "import sys;sys.exit(0 if $SL >= 0.40 or $SL >= $SP - 0.05 else 1)"; then :; else TCH=$HC; H=$HB; fi
log "student teacher: $TCH at help $H (final ckpt L2 success $SL at help; passed-level ckpt $SP)"
$P -c "import json,glob;json.dump([{k:d[k] for k in ('name','ckpt','summary')} for d in map(lambda f:json.load(open(f)),sorted(glob.glob('runs/sort_eval/*.json')))],open('runs/compare/sort_eval.json','w'))"
log "student starting (help $H)"
$C 40G $P -W ignore src/distill.py --task sort --level 2 --assist 0.3 --sort_help $H --teacher $TCH --out runs/sort_student_v1 --workers 12 --per_worker 3 --rounds 100000 --max_minutes 180 > runs/logs/sort_student_v1.log 2>&1
log "student done"
ck=runs/sort_student_v1/student_best.pt; [ -f $ck ] || ck=runs/sort_student_v1/student_last.pt
$C 30G $P -W ignore src/sort_eval.py --ckpt $ck --name student_v1 --levels 0,1,2 --helps $H --episodes 100 --clips 3 2>&1 | grep -v "WARN\|^$"
$P -c "import json,glob;json.dump([{k:d[k] for k in ('name','ckpt','summary')} for d in map(lambda f:json.load(open(f)),sorted(glob.glob('runs/sort_eval/*.json')))],open('runs/compare/sort_eval.json','w'))"
log "chain done"
