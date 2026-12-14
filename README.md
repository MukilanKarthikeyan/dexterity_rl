# Wuji hand dexterity in MuJoCo

Simulated Wuji 20-joint hands learning dexterous skills with reinforcement learning, in roadmap order:
chopsticks → flicking (carrom, paper football) → typing with two hands → robot pianist → scissors → nut on a bolt → two-hand juggling.

- `src/` environments, trainers (PPO teacher, DAgger camera student, flick PPO, typing PPO), evaluation and the report builder
- `runs/*.sh` the exact training chains that were run; `runs/*/train_log.csv` curves; `runs/eval*/eval.json` evaluations
- `checkpoints/` tagged checkpoint records (`MANIFEST.json`, one `.json` per tag). The `.pt` weights are not in git; they live beside the records on the training machine.
- `site/` the results report (`python src/build_site.py` regenerates `data.json` and `media/`)
- Not in git: `.venv/`, `third_party_dl/` (Wuji hand description, retargeting, mjlab), `data/videos/` (CC0 Wikimedia chopstick clips), `data/models/` (MediaPipe hand landmarker)

Rendering needs `MUJOCO_GL=egl`.
<img width="1920" height="1080" alt="chopstick_hand" src="https://github.com/user-attachments/assets/efc0d3fb-54f3-4d9f-a9da-1a8d879aa031" />
