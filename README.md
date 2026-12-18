# Wuji hand dexterity in MuJoCo

Simulated Wuji 20-joint hands learning dexterous skills with reinforcement learning, in roadmap order:
chopsticks → flicking (carrom, paper football) → typing with two hands → robot pianist → scissors → nut on a bolt → two-hand juggling.

- `src/` environments, trainers (PPO teacher, DAgger camera student, flick PPO, typing PPO), evaluation and the report builder
- `runs/*.sh` the exact training chains that were run; `runs/*/train_log.csv` curves; `runs/eval*/eval.json` evaluations
- `checkpoints/` tagged checkpoint records (`MANIFEST.json`, one `.json` per tag). The `.pt` weights are not in git; they live beside the records on the training machine.
- `site/` the results report (`python src/build_site.py` regenerates `data.json` and `media/`)
- Not in git: `.venv/`, `third_party_dl/` (Wuji hand description, retargeting, mjlab), `data/videos/` (CC0 Wikimedia chopstick clips), `data/models/` (MediaPipe hand landmarker)

Rendering needs `MUJOCO_GL=egl`.

## Rendering demos in Blender

Export an episode with `src/export_blender.py`, then play it back on a persistent hand rig in your own Blender scene with
the add-on `blender/dexterity_addon.py`. Imports only rewrite the rig's keyframes, so scene, material and lighting
changes never alter the motion. Full instructions, covering export, copying to Windows, one-time setup, importing demos and the
file format, are in [`blender/README.md`](blender/README.md).
<img width="1920" height="1080" alt="chopstick_hand" src="https://github.com/user-attachments/assets/efc0d3fb-54f3-4d9f-a9da-1a8d879aa031" />




https://github.com/user-attachments/assets/b8d42b26-47c2-4ff7-a06e-f19722107a29


