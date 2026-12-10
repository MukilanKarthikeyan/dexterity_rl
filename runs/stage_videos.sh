#!/bin/bash
# Progress videos: every ablation arm at the same training stages, same object + seed, tiled into one grid
# (rows = arms A B C D, columns = ~0 / 1 / 2.5 / 5 / 7.5 / 10 M env steps; 4608 steps per iteration, checkpoints every 50 iters).
# usage: runs/stage_videos.sh [object] [seed]      -> runs/stage_videos/grid_<object>.mp4
cd "$(dirname "$0")/.."; export MUJOCO_GL=egl; P=.venv/bin/python; FF=third_party_dl/ffmpeg/ffmpeg
OBJ=${1:-cube}; SEED=${2:-7}; OUT=runs/stage_videos; mkdir -p $OUT
ITERS="00000 00200 00550 01100 01650 last"; LABELS=("0M" "0.9M" "2.5M" "5.1M" "7.6M" "10M")
ARMS="A_current_open B_textbook_open C_textbook_fixed D_current_fixed"
for arm in $ARMS; do for it in $ITERS; do
  ck=runs/abl_$arm/teacher_$it.pt; [ "$it" = last ] && ck=runs/abl_$arm/teacher_last.pt
  d=$OUT/${arm}_$it
  [ -f $ck ] || continue
  [ "$it" = last ] && ! grep -q "abl_${arm} done" runs/logs/ablation_*.log && continue    # still training: "last" is not 10M yet
  ls $d/${OBJ}_0_*.webm > /dev/null 2>&1 && continue
  $P -W ignore src/evaluate.py --ckpt $ck --out $d --episodes 1 --videos 1 --seed $SEED --objs $OBJ > /dev/null 2>&1
done; done
# tile: pad each clip to the longest by freezing its last frame, label it, stack
inputs=(); filt=""; n=0; layout=""; labels=""
for r in 0 1 2 3; do arm=$(echo $ARMS | cut -d' ' -f$((r + 1)))
  c=0; for it in $ITERS; do
    f=$(ls $OUT/${arm}_$it/${OBJ}_0_*.webm 2>/dev/null | head -1); [ -z "$f" ] && f=$OUT/blank.webm
    [ -f $OUT/blank.webm ] || $FF -loglevel error -f lavfi -i color=c=black:s=480x480:r=12:d=1 -c:v libvpx $OUT/blank.webm
    res=$(basename "$f" .webm | sed 's/.*_//'); [ "$f" = $OUT/blank.webm ] && res="not yet"
    inputs+=(-i "$f")
    filt+="[$n:v]tpad=stop_mode=clone:stop_duration=20,scale=240:240[v$n];"
    labels+="$((c * 240)),$((r * 240)),${arm%%_*} ${LABELS[$c]}: ${res};"
    layout+="$((c * 240))_$((r * 240))|"; n=$((n + 1)); c=$((c + 1))
  done
done
ins=""; for i in $(seq 0 $((n - 1))); do ins+="[v$i]"; done
$P - "$labels" $OUT/labels.png <<'PY'
import sys
from PIL import Image, ImageDraw, ImageFont
im = Image.new("RGBA", (1440, 960), (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
try: font = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
except Exception: font = ImageFont.load_default()
for item in filter(None, sys.argv[1].split(";")):
    x, y, t = item.split(",", 2); x, y = int(x), int(y)
    col = (90, 220, 120, 255) if "success" in t else (240, 110, 90, 255) if "fail" in t else (200, 200, 200, 255)
    w = dr.textlength(t, font=font); dr.rectangle([x + 4, y + 4, x + 10 + w, y + 24], fill=(0, 0, 0, 170)); dr.text((x + 7, y + 6), t, fill=col, font=font)
im.save(sys.argv[2])
PY
inputs+=(-loop 1 -i $OUT/labels.png)
$FF -loglevel error -y "${inputs[@]}" -filter_complex "${filt}${ins}xstack=inputs=$n:layout=${layout%|}[g];[g][$n:v]overlay=0:0[out]" -map "[out]" -t 10 -c:v libx264 -pix_fmt yuv420p $OUT/grid_$OBJ.mp4
echo "wrote $OUT/grid_$OBJ.mp4"
