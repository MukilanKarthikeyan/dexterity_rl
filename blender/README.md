# Rendering demos in Blender

Simulated episodes of the three tasks (**chopsticks**, **typing**, **piano**) are exported from MuJoCo as **motion files** and
played back on **rigs** inside your own Blender scene. Everything Blender needs is computed at export time: poses, key
light-up colours, and the images shown on the monitor and the piano's notes panel. Blender only consumes it.

Rigs are built once and saved in your `.blend`. Every later demo only rewrites keyframes, so materials, shading, lighting,
props, cameras and render settings are never changed by an import. The hands move exactly as they did in simulation
however the scene is dressed.

```
training machine (MuJoCo)                              your computer (Blender)
src/export_blender.py --kit  ─────────────►  dexterity_blender_kit.zip      once: add-on, 3 rigs, README, 3 samples
src/export_blender.py --task ... ─────────►  <name>.motion.json + <name>_seq/   per demo  ─►  File > Import > Dexterity motion
```

## What you get in the scene

**Office set** (built once): a 1.8 × 0.9 m walnut desk against the back wall (desk top at Z = 0), a monitor on the desk, and an
upright piano across the room facing the desk. Lighting is warm 3000 K throughout: a pendant over the desk, a floor lamp and a
lamp over the piano, plus a dim daylight fill from the side wall. There is an oak floor, three walls, and one camera per task
(`dex_cam_chopsticks`, `dex_cam_typing`, `dex_cam_piano`).

| Task | Where it sits | Moving parts | Extra channels from the export |
|---|---|---|---|
| chopsticks | on the desk, right of the keyboard | 22 hand links, 2 chopsticks, the target object (shape and size per episode), forearm | none |
| typing | the keyboard on the desk, in front of the monitor; the typist faces the monitor | 2 × 22 hand links, 27 keycaps (t1-t4) or 49 with digits, punctuation and both Shift keys (t5, full keyboard), each with its printed legend, 2 forearms | **monitor**: the prompt and every key exactly when it is pressed (correct green, wrong red), the key just pressed shown large; **keycaps glow amber** while held |
| piano | across the room, on the upright piano | 2 × 22 hand links, 88 keys (they travel when pressed), 2 forearms | **keys light up**: blue = queued by the song now, green = pressed and queued, red = pressed but not in the song; **notes panel** above the keys: falling bars of what the song queues next, over a keyboard strip of what is pressed |

Each task's parts are named `<task>:<part>` (e.g. `piano:key_39`, `typing:l_index_finger_distal`) and parented to an empty
`anchor_<task>`. Move or rotate the anchor to move the whole task. Motion stays relative to it.

## Files

| File | Made by | Holds |
|---|---|---|
| `dexterity_addon.py` | `blender/` in this repo | the Blender add-on: *Build office set*, *Build rig*, *Import motion* |
| `rig_chopsticks.npz`, `rig_typing.npz`, `rig_piano.npz` | `export_blender.py --kit` (or `--task T --rig`) | every visible part's mesh in its own frame, its material class, the pose of fixed parts (keyboard base, piano frame), and the task's office placement |
| `<name>.motion.json` | `export_blender.py --task ...` | one episode: per-frame pose of every moving part, key colour changes, forearm tracks, metadata |
| `<name>_seq/00001.png ...` | same | one image per frame for the task's display: the monitor (typing) or the notes panel (piano) |

Keep a motion file and its `_seq` folder side by side, with the `rig_<task>.npz` files in the same folder if the rig is not
built yet.

## 1. Export (training machine)

From the repository root:

```bash
# once: the kit for a new computer (add-on, three rigs, this README, one sample per task), zipped
MUJOCO_GL=egl .venv/bin/python src/export_blender.py --kit                      # -> runs/blender/dexterity_blender_kit.zip

# chopsticks: any checkpoint, object (cylinder | cube | sphere | pill), seed; --obj_set medium for 3-5 cm objects
MUJOCO_GL=egl .venv/bin/python src/export_blender.py --task chopsticks --ckpt checkpoints/chopsticks/teacher-v6-last.pt --obj pill --seed 7 --name v6_pill

# typing: any text (lower-case letters and spaces)
MUJOCO_GL=egl .venv/bin/python src/export_blender.py --task typing --ckpt checkpoints/typing/typing-t3-corpus.pt --prompt "the quick brown fox" --name typing_fox
# full keyboard (t5): the rig must come from a t5 checkpoint (49 keys); rename the file to rig_typing.npz in the kit folder
MUJOCO_GL=egl .venv/bin/python src/export_blender.py --task typing --rig --ckpt runs/typing_v5/typing_last.pt --name rig_typing_full.npz
MUJOCO_GL=egl .venv/bin/python src/export_blender.py --task typing --ckpt runs/typing_v5/typing_last.pt --prompt "$(cat runs/typing_excerpt_60s.txt)" --name typing_excerpt_t5
# prompts over 200 characters: the monitor scrolls (typed text green, next character underlined, a wrong key flashes red)

# piano: a named piece (c-major-scale-right, d-major-scale-both, twinkle-right, chord-progression, ... or a held-out corpus excerpt)
MUJOCO_GL=egl .venv/bin/python src/export_blender.py --task piano --ckpt checkpoints/pianist/piano-p4-corpus.pt --piece twinkle-right --name piano_twinkle
```

Output goes to `runs/blender/`. The policy runs deterministically (action mean) and is recorded at its own control rate:
25 fps for chopsticks and piano, 50 fps for typing. The last pose is held for one second. The exporter prints the outcome:
success and lift (chopsticks), characters correct and wrong presses (typing), F1, precision and recall (piano).

## 2. Copy to your computer

Windows 11 has OpenSSH built in. From PowerShell:

```powershell
scp mukilan@thor-dev:~/dexterity_rl/runs/blender/dexterity_blender_kit.zip .
scp mukilan@thor-dev:~/dexterity_rl/runs/blender/piano_twinkle.motion.json .
scp -r mukilan@thor-dev:~/dexterity_rl/runs/blender/piano_twinkle_seq .
```

Adjust the path if you exported from a worktree (e.g. `~/dexterity_rl/.claude/worktrees/grip-ablation/runs/blender/`).

## Quick start: run the script

Unzip the kit, open `dexterity_addon.py` in Blender's **Scripting** tab (Text > Open), and press **Run Script**
(or run `blender --python dexterity_addon.py` from the kit folder). In one go this:

- registers the add-on's buttons and importer for this session;
- builds the office set;
- builds every `rig_<task>.npz` in the folder;
- imports every sample `*.motion.json`. All three tasks play at once, each on its own parts.

A popup lists what was done, including any error; the same lines are printed to the system console
(Window > Toggle System Console on Windows). Then render, or follow the steps below to install it permanently and import
your own demos.

## 3. One-time setup in Blender (4.2 or newer)

1. Unzip the kit somewhere permanent, e.g. `C:\Users\you\dexterity_blender`.
2. **Edit > Preferences > Add-ons**, drop-down at the top right, **Install from Disk...**, choose `dexterity_addon.py`, and enable **Dexterity RL motion**.
   If an older version is installed, remove it first.
3. In a new file, open the 3D viewport sidebar (**N**) and select the **Dexterity** tab.
4. **Build office set**: the room, desk, monitor, piano, lights and cameras. It also sets up Cycles: GPU via OptiX on RTX
   cards, 128 samples, denoised, 1920×1080. It runs once; pressing it again leaves an existing set alone.
5. **Build rig**: once per task, pick `rig_chopsticks.npz`, `rig_typing.npz` and `rig_piano.npz`. Parts that already exist are kept.
   This step is optional: the first import of a task builds its rig automatically from the `rig_<task>.npz` beside the motion file.
6. Save as your own `.blend`, then restyle freely.

## 4. Each demo

1. **File > Import > Dexterity motion (.json)** (or the sidebar button) and pick a `*.motion.json`.
   - *Start frame* (default 1) places the demo on the timeline, so several demos can play one after another.
   - *Set frame range and fps* (on by default) sets the scene to the episode's length and rate.
   - *Switch to the task's camera* (on by default) makes `dex_cam_<task>` the active camera, if it exists.
2. **Render > Render Animation**.

What an import changes, and nothing else:

- location and rotation keyframes of that task's parts;
- colour keyframes of its keys or keycaps;
- the chopstick target's mesh (its object-linked material is kept);
- the material of the display surface: `monitor_display` (or `typing:screen` if there is no office monitor) and
  `piano:notes_panel` get an emissive image-sequence material named `dex_display_*`.

## Rules that keep the motion identical

- Rig part transforms and key colours are overwritten on every import: do not keyframe them yourself.
- Attach extra geometry by **parenting** it to a part or to the task's anchor.
- Do not rename parts; tracks are matched by `<task>:<part>` name.
- You may replace a part's mesh with a nicer model if you keep the object's origin and orientation.
- Key glow comes from the object colour (an Object Info node drives the emission colour; black means off) in the
  `dex_keycap`, `dex_key_white` and `dex_key_black` materials. Keep that link if you restyle the keys, or the light-up
  disappears.

## Motion file format (`dexterity-motion/2`)

```json
{
  "format": "dexterity-motion/2", "task": "piano", "fps": 25, "frames": 454,
  "tracks":    {"key_39": [[x, y, z, qw, qx, qy, qz], ...], "l_index_finger_distal": [...], "forearm_l": [...]},
  "colors":    {"key_39": [[frame, r, g, b, a], ...]},
  "sequences": [{"target": "piano:notes_panel", "fallback": "piano:notes_panel", "dir": "piano_twinkle_seq", "frames": 454, "size": [1600, 420]}],
  "target_object": {"type": "cube", "verts": [...], "faces": [...]},
  "episode":   {"ckpt": "...", "piece": "twinkle-right", "f1": 0.488}
}
```

- Poses are in the task's own coordinates (the anchor maps them into the office). Quaternions are (w, x, y, z) and
  sign-continuous between frames.
- `colors` lists only changes. Alpha 0 means off.
- `target_object` appears only for chopsticks.
- A rig `.npz` stores `<part>|v`, `<part>|f`, `<part>|cls` (`hand`, `housing`, `stick`, `keycap`, `key_white`, `key_black`,
  `base`), `<part>|pose` for fixed parts, and `meta` (task, placement, forearm names).

## Troubleshooting

- **"not a dexterity-motion/2 file"**: the file came from the older single-task exporter. Re-export it.
- **"rig parts missing ... and no rig_<task>.npz"**: build the rig, or put `rig_<task>.npz` beside the motion file.
- **Monitor or panel stays dark**: the `_seq` folder must sit next to the motion file with its original name. Check the
  image path in the `dex_display_*` material.
- **Parts in the wrong place**: a part was moved, rotated or re-parented by hand. Clear its transform and re-import, or
  check the task's anchor.
- **Renders on the CPU**: Edit > Preferences > System > Cycles Render Devices > OptiX, then tick the GPU.

## Quick MuJoCo previews without Blender

For quick test videos on the training machine, `src/render_style.py` gives the MuJoCo renderer the same look for
chopsticks: a uniform blue hand, collision meshes hidden (they caused the purple tint and flicker), a sky and floor,
shadows, anti-aliasing, and no near-plane clipping. `src/render_stages.py` uses it, through
`ChopstickEnv(..., pretty=True)` plus `render_style.style_model(m)` and `render_style.scene_option()`. Physics and the
student policies' camera images are unchanged.
