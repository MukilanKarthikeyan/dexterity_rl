#!/bin/bash
# 2026-12-18: after typing_rep_1218.sh, a Blender demo kit for the newest model: full 49-key rig with legends, the 60 s
# story excerpt and the 12 test-B passages (the typing test), each its own motion + monitor image sequence.
cd /home/mukilan/dexterity_rl; export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; C=~/lio_eval/bin/capped; P=.venv/bin/python
until grep -q "^done" runs/logs/typing_rep_1218.log; do sleep 60; done
echo "start $(date)"; CK=runs/typing_v5_rep/typing_last.pt; TAG=t5rep; K=runs/blender/typing_demo_${TAG}_kit
$P src/export_blender.py --task typing --rig --ckpt $CK --name rig_typing_full.npz > runs/logs/demo_rig.log 2>&1
$P - > runs/blender/typing_test_passages.txt <<'PY'
import sys; sys.path.insert(0, "src"); import typing_eval as E
print("\n".join(E.passages("story")))
PY
i=0; while IFS= read -r line; do i=$((i+1)); n=$(printf "%02d" $i)
  $C 4G $P src/export_blender.py --task typing --ckpt $CK --prompt "$line" --name typing_test_${TAG}_$n > runs/logs/demo_test_$n.log 2>&1 &
  [ $((i % 6)) -eq 0 ] && wait
done < runs/blender/typing_test_passages.txt; wait
rm -rf $K; mkdir -p $K/test
cp runs/blender/rig_typing_full.npz $K/rig_typing.npz; cp blender/dexterity_addon.py blender/README.md $K/
cp -r runs/blender/typing_excerpt_${TAG}.motion.json runs/blender/typing_excerpt_${TAG}_seq $K/
for f in runs/blender/typing_test_${TAG}_??.motion.json; do cp -r $f ${f%.motion.json}_seq $K/test/; done
cp runs/blender/typing_test_passages.txt $K/test/passages.txt; cp $K/rig_typing.npz $K/test/
third_party_dl/ffmpeg/ffmpeg -loglevel error -y -i runs/typing_excerpt/${TAG}/p0_*.webm -c:v libx264 -crf 26 -pix_fmt yuv420p $K/reference_video.mp4
cp $K/reference_video.mp4 reports/typing/media/typing_${TAG}_excerpt_60s.mp4
$P src/typing_demo_howto.py $TAG $K > $K/HOWTO.txt
(cd runs/blender && rm -f $(basename $K).zip && zip -qr $(basename $K).zip $(basename $K))
echo "done $(date)"; ls -la $K.zip
