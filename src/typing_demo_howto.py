"""HOWTO.txt for a typing Blender demo kit: python src/typing_demo_howto.py <tag> <kit dir>"""
import json, glob, os, sys
tag, kit = sys.argv[1:3]
def ep(p): return json.load(open(p))["episode"]
ex = ep(glob.glob(f"{kit}/typing_excerpt_{tag}.motion.json")[0])
print(f"""Typing demo kit, full-keyboard policy {tag}. Commercial use OK (generated words and our own typing corpus; the stories are test-only).

Contents
  rig_typing.npz             hands, forearms and the 49-key keyboard with printed legends (built by the add-on)
  typing_excerpt_{tag}.motion.json + _seq/   60 s story excerpt: {ex['correct']} chars correct, {ex['presses']-ex['correct']} stray keys, {ex['seconds']} s
  reference_video.mp4        the same excerpt from the simulator's own renderer (the simulation is deterministic)
  test/typing_test_{tag}_NN.motion.json + _seq/   the 12 passages of the standard typing test B (passages.txt)""")
for p in sorted(glob.glob(f"{kit}/test/*.motion.json")):
    e = ep(p); n = os.path.basename(p).split("_")[-1].split(".")[0]
    print(f"    {n}: {e['correct']}/{len(e['prompt'])} chars, {e['presses']-e['correct']} stray, {e['seconds']} s, {e['correct']/5/max(e['seconds'],1e-6)*60:.0f} wpm")
print("""
1. Unzip anywhere. Open Blender (3.6 or 4.x), Scripting tab, open dexterity_addon.py from THIS folder, Run Script.
2. 3D view sidebar (N) > Dexterity > "Build office set" (optional desk, monitor, lights), then "Import motion" and pick a
   .motion.json. The rig is built from the rig_typing.npz beside it (test/ has its own copy). Keycaps glow amber while pressed; the monitor plays the matching _seq/ folder.
3. 50 fps. Frame with the camera dex_cam_typing or your own, then Render > Render Animation.
See README.md for materials, the office set and troubleshooting.""")
