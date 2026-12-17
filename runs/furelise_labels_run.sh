#!/bin/bash
# waits for the FürElise download (third_party_dl/for_elise/dataset.zip, 47 GB) to finish, then derives the finger labels
cd /home/mukilan/dexterity_rl; D=third_party_dl/for_elise
until grep -q "curl rc=" $D/download.log 2>/dev/null; do sleep 60; done
grep -q "curl rc=0" $D/download.log || { echo "download failed: $(cat $D/download.log)"; exit 1; }
echo "download done $(date), $(stat -c %s $D/dataset.zip) bytes"
~/lio_eval/bin/capped 24G .venv/bin/python -I src/furelise_labels.py
echo "furelise labels done $(date)"
