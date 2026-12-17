# Project queue (updated 2026-12-16)

## Done overnight 2026-12-16 (results in reports/piano/NEXT_EXPERIMENT.md log)
1. Throughput probe: 2, 4, 6 PPO experts at once (`runs/throughput_probe.sh`).
2. Full DroQ (UTD 20) on the Nocturne (`runs/overnight_1216.sh`, out `runs/droq_nocturne`).
3. Expert wave 1 started on the first K FürElise clips (same script; K from the probe). Each stops by 23:40 and resumes later.

## Next
- Picker: user marks git / no git in the clip-picker artifact; re-render the picked clips with the single-hand visual fix
  (`render_style.style_hands`: collision meshes hidden, blue links) and pack them with the charts for GitHub.
- Expert wave 1: resume the 6 started experts (render F1 0.62–0.81 after 3.5 h) with --init from their piano_last.pt, and start the other 7; finish to F1 ≥ 0.9 or ~8 h each, keep the best checkpoint by render; leave out experts under 0.8.
- Student transformer: BC then DAgger on wave 1, on the GPU while the CPU trains waves 2–4.
- Expert waves 2–4 up to 50 clips (`data/expert_clips.json`); score the benchmark after each wave.
- Fine-tune the student on its own best rollouts (CPL or AWR), once a student exists.
- p7 generalist: full tempo earlier; less penalty for wrong notes, or a missed-note penalty.
- PIG (when it arrives): compare fingerings; fingering-annotator transformer.

## Typing v4: touch typing (new, from the user 2026-12-16)
Typing v1–v3 learned hunt-and-peck. Train a policy that types the standard way:
- **Finger assignment per key** (home row ASDF / JKL;): each key gets its standard finger, as the piano score assigns
  fingers. Reward the assigned finger, like piano p4's ×0.4 for the wrong finger.
- **Character set:** a–z, A–Z via Shift (opposite-hand pinky holds Shift while the other hand strikes), 0–9.
  Shift + key is a timed two-key chord; the env needs Shift state and capital-letter scoring.
- **Curriculum:** home row → full lowercase → digits → capitals with Shift → mixed text.
- **Metrics:** WPM, character accuracy, assigned-finger rate; compare with v3 on the same test prompts.
- Runs on CPU between expert waves, which also leaves time to review the student transformer and waves 2–4.
