# Rendering demos in Blender

Simulated episodes are exported from MuJoCo as **motion files** and played back on a **hand rig** inside your own Blender scene.
The rig is built once and saved in your `.blend`; every later demo only rewrites the rig's keyframes. Materials, shading,
lighting, props, the camera and render settings are never touched by an import, so the hand moves exactly as it did in
simulation however the scene is dressed.

```
training machine (MuJoCo)                         your computer (Blender)
src/export_blender.py --kit  ─────────────►  dexterity_blender_kit.zip  (once: add-on, rig.npz, README, sample)
src/export_blender.py --ckpt ...  ────────►  <name>.motion.json        (per demo)  ─►  File > Import > Dexterity motion
```

## Files

| File | Made by | What it holds |
|---|---|---|
| `blender/dexterity_addon.py` | this repo | Blender add-on: *Build hand rig*, *Build office set*, *Import motion* |
| `rig.npz` | `export_blender.py --kit` | meshes of the 22 Wuji links (named by link, e.g. `r_index_finger_distal`) and the two chopsticks, plus the workspace centre |
| `<name>.motion.json` | `export_blender.py --ckpt ...` | one episode: per-frame pose of every part, the target object's mesh, episode metadata |

Everything is in metres with Z up; the desk top (simulation table) is at Z = 0.

## 1. Export (training machine)

From the repository root, with the project venv:

```bash
# once: the kit for a new computer (rig + add-on + README + a sample motion), zipped
MUJOCO_GL=egl .venv/bin/python src/export_blender.py --kit
#   -> runs/blender/dexterity_blender_kit.zip

# per demo: any checkpoint, object (cylinder | cube | sphere | pill), seed, optional medium objects
MUJOCO_GL=egl .venv/bin/python src/export_blender.py --ckpt checkpoints/chopsticks/teacher-v6-last.pt --obj pill --seed 7 --name v6_pill
MUJOCO_GL=egl .venv/bin/python src/export_blender.py --ckpt runs/abl_C_textbook_fixed/teacher_last.pt --obj cube --seed 7 --obj_set medium --name C_medium_cube
#   -> runs/blender/<name>.motion.json  (0.1-0.5 MB)
```

The exporter runs the policy deterministically (action mean) on the same episode start the evaluator uses for that object
and seed, records every control step (25 fps), and holds the last pose for one second. It prints the outcome and lift height.
The checkpoint's own environment options (grip, fixed or free fingers, object set) are applied automatically.

## 2. Copy to your computer

Windows 11 has OpenSSH built in. From PowerShell on your computer:

```powershell
scp mukilan@thor-dev:~/dexterity_rl/runs/blender/dexterity_blender_kit.zip .
scp mukilan@thor-dev:~/dexterity_rl/runs/blender/v6_pill.motion.json .
```

Adjust the path if you exported from a worktree (for example `~/dexterity_rl/.claude/worktrees/grip-ablation/runs/blender/`).

## 3. One-time setup in Blender (4.2 or newer)

1. Unzip the kit somewhere permanent, e.g. `C:\Users\you\dexterity_blender`.
2. **Edit > Preferences > Add-ons**, drop-down at the top right, **Install from Disk...**, choose `dexterity_addon.py`, and enable **Dexterity RL motion**.
3. In a new file, open the 3D viewport sidebar (**N**) and select the **Dexterity** tab.
4. **Build hand rig**: pick `rig.npz`. This creates the collection *Dexterity Rig*:
   - 22 hand links (anodised blue, dark palm and mount) and two bamboo chopsticks;
   - `target_object`, a placeholder whose shape is replaced by each demo's object;
   - `wrist`, an empty that follows the wrist, with a robot forearm parented to it.
5. **Build office set** (optional): walnut desk, walls, window light, monitor, keyboard, mug, a camera matching the
   simulator's hero view, and Cycles settings (GPU via OptiX on RTX cards, 128 samples, denoised, 1920×1080). It only runs
   once; pressing it again leaves an existing set untouched.
6. Save as your own `.blend`, then restyle freely.

## 4. Each demo

1. **File > Import > Dexterity motion (.json)** (or the sidebar button) and pick a `*.motion.json`.
   - *Start frame* (default 1) lets you place several demos one after another on the timeline.
   - *Set frame range and fps* (on by default) sets the scene to 25 fps and the episode's length.
2. **Render > Render Animation**. Output goes wherever your scene's output path points.

If the rig is missing when you import (a brand-new file), the add-on builds it automatically from a `rig.npz` sitting next to the motion file.

## Rules that keep the motion identical

- Rig part transforms are overwritten on every import: do not keyframe or move them yourself.
- Attach extra geometry by **parenting** it to a part (or to `wrist`).
- Do not rename rig parts; motion tracks are matched by name.
- You may replace a part's mesh with a nicer model if you keep the object's origin and orientation: the motion drives the object, not its mesh.
- `target_object` keeps its material through mesh swaps because its material slot is linked to the *object*. Keep it that way if you change the material.

## Motion file format (`dexterity-motion/1`)

```json
{
  "format": "dexterity-motion/1",
  "fps": 25,
  "frames": 77,
  "units": "metres, Z up, desk top at Z=0",
  "tracks": {
    "r_index_finger_distal": [[x, y, z, qw, qx, qy, qz], ...],
    "cs_upper": [...],
    "cs_lower": [...],
    "target_object": [...],
    "wrist": [...]
  },
  "target_object": {"type": "cube", "size_m": [hx, hy, hz], "verts": [...], "faces": [...]},
  "episode": {"ckpt": "...", "env": {...}, "object": "cube", "seed": 7, "success": true, "lift_cm": 23.1}
}
```

Each track holds world poses of the part's mesh frame, one per frame. Quaternions are (w, x, y, z), sign-continuous
between frames so interpolation never spins. `rig.npz` stores `<part>|v` (vertices in that same mesh frame),
`<part>|f` (triangles) and `<part>|cls` (`hand`, `housing` or `stick`).

## Troubleshooting

- **"not a dexterity-motion/1 file"**: the JSON came from something else, or from an older exporter.
- **"rig parts missing ... and no rig.npz next to the motion file"**: run *Build hand rig* first, or put `rig.npz` beside the motion file.
- **Parts sit in the wrong place**: a part was moved, rotated or re-parented by hand. Clear its transform and re-import.
- **Renders on the CPU**: Edit > Preferences > System > Cycles Render Devices > OptiX, tick the GPU.

## Quick MuJoCo previews without Blender

For quick test videos on the training machine, `src/render_style.py` gives the MuJoCo renderer the same look: a uniform
blue hand, collision meshes hidden (they caused the purple tint and flicker), a sky and floor, shadows, anti-aliasing, and no
near-plane clipping. `src/render_stages.py` uses it, through `ChopstickEnv(..., pretty=True)` plus
`render_style.style_model(m)` and `render_style.scene_option()`. Physics and the student policies' camera images are unchanged.
