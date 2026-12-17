# Piano project: shorthand

## Metrics
| Term | Meaning |
|---|---|
| **P** (precision) | Of the keys the robot had down, the share that should have been down. Counted per (key, 20 ms control step). |
| **R** (recall) | Of the keys that should have been down, the share the robot had down. Same counting. |
| **F1** | 2·P·R / (P + R): one score that is low if either P or R is low. RoboPianist's and RP1M's main metric, so ours is comparable. |
| **sF1** | "Sounded" F1 on the weighted piano (p2): a note counts only if its hammer strikes the string. |
| **Training F1** | F1 averaged over recent training episodes, at the curriculum's current level and tempo. Optimistic. |
| **Render F1** | F1 from one deterministic play-through of a full piece (`piano_render.py`). |
| **Benchmark F1** | Mean F1 on the 20 RP1M out-of-distribution songs, first 27.5 s, full recorded tempo (`piano_bench.py`). Our headline number from 2026-12-15. |
| **As written / Wuji-adapted** | Benchmark variants: all notes as written, or notes octave-shifted and thinned so a Wuji hand can reach them. |
| **Score's finger %** | Share of correct notes pressed by the finger the fingering assigned. |
| **OOD** | Out of distribution: pieces never seen in training. |

## Hypotheses
| Term | Meaning |
|---|---|
| **H1** | A transformer generalist trained by supervised learning (DAgger) from per-piece RL experts, reading the score as a note list with fingering, can sight-read unseen pieces. Already shown in published work (RP1M, OmniPianist), so not novel by itself. |
| **H1′** | Sharpened H1: with a precomputed plan as input (fingering and wrist path learned from FürElise human data) and wrist-frame perception, a distilled generalist reaches the published OOD level (~0.5 F1) with **≥10× fewer experts** than RP1M/OmniPianist. Test: OOD F1 against number of experts, with and without the plan inputs. |

## Runs and versions
| Term | Meaning |
|---|---|
| **p1–p6** | Our piano training versions (`runs/piano_v1`…`v6r`). Full table in NOTES.md. |
| p1 | RoboPianist's reward. |
| p2 | Weighted keys with hammers; reward for strikes. Found the "silence pays" loophole. |
| p3 | Silence not paid; +2 per correct note, −1 per wrong one; exercises only. |
| p4 | Typing-task ports: 50 Hz, ±1 rad fingers, smoothness, proximity, bonuses, hover; 30% real music. |
| p5 | p4 with 60% real music and a curriculum bar of 0.4. |
| p6 | p5 with the **events** observation: notes as a list in the wrist frame, no 88-key grid. |
| **obs_v grid / events** | Observation versions: grid = RoboPianist's 88 keys × 0.4 s piano roll (p1–p5, 1306 dims); events = p6 (1030 dims). |
| **Level 0–4** | Curriculum level: tempo and difficulty. See "Training formula and curriculum" below. |
| **Expert** | A policy trained on one piece only (Step 0 runs `runs/expert_*`). |
| **Generalist** | A policy meant to play any piece (p3–p6, and the planned transformer). |
| **Step −1 / Step 0** | Plan steps in NEXT_EXPERIMENT.md. −1: build a comparable benchmark (done). 0: measure the cost of one expert (done). |

## Algorithms
| Term | Meaning |
|---|---|
| **PPO** | Proximal Policy Optimization: on-policy RL, our default (`src/piano_ppo.py`). |
| **SAC** | Soft Actor-Critic: off-policy RL with a replay buffer; more sample-efficient, slower per wall-clock minute here. |
| **DroQ** | SAC variant with dropout Q-networks and many updates per step; what RoboPianist and RP1M use. Our `src/piano_sac.py` follows it. |
| **GAE** | Generalised advantage estimation (γ = 0.99, λ = 0.95) in PPO. |
| **KL** | PPO's policy-change size; the learning rate adapts to keep it near 0.01. |
| **DAgger** | Dataset Aggregation: the student plays, experts label what they would have done, the student trains on those labels. |
| **BC** | Behaviour cloning: supervised learning on expert actions (DAgger's first round). |
| **Viterbi** | Our dynamic-programming fingering annotator (`src/piano_fingering.py`). |
| **OT fingering** | Optimal-transport fingering: RP1M lets the policy choose fingers, matched to notes by minimum movement. |
| **DP-T** | Diffusion Policy Transformer, RP1M's distilled generalist. |

## Datasets and licences
| Term | Meaning |
|---|---|
| **RP1M** | Robot Piano 1 Million (CoRL 2024): ~2k DroQ experts, 1M trajectories. Source of our 20-song benchmark list. |
| **FürElise** | 10 h of human piano motion capture with MIDI, 153 pieces (SIGGRAPH Asia 2024). CC BY-NC 4.0. |
| **PIG** | Piano fingering dataset (Nakamura et al.): 150 pieces with expert fingerings. On request; not here yet. |
| **GiantMIDI** | 10k piano pieces transcribed from YouTube; benchmark song source. |
| **Essen** | Folk-song collection in the music21 corpus; non-commercial licence. Makes p4–p6 research-only. |
| **NON-COMMERCIAL / commercial OK** | Licence label on every checkpoint, from its strictest training data source (`checkpoints/LICENSES.json`). |

## Training formula and curriculum (p4 reward, p5/p6 settings; from `src/piano_env.py`, `src/piano_music.py`, `src/piano_ppo.py`)
Per 20 ms step: **r = key press + notes + fingering + hover − smoothness − energy**
- Key press: mean over goal keys of tol(1 − depression, 0.05, 0.5) − 0.2 per wrong key held. From RoboPianist and the typing task.
- Notes: per new correct press (+3 if no wrong key since the last good one, else +2) + 1·max(0, 1 − |lateness| / 0.1 s);
  ×0.4 if the wrong finger pressed it; −1 per new wrong press. Keys re-arm only above half travel. From typing t2.
- Fingering: for fingers with a note within 0.2 s, tol(tip-to-key, 1 cm, 10 cm) + 0.3·(1 − tanh(d / 2 cm)). RoboPianist + typing.
- Hover: idle fingers, 0.1·(1 − tanh(max(0, height − 1 cm) / 2 cm)). Ours.
- Smoothness −0.01·Σ(a − a_prev)² (typing); energy 0.005·Σ|τ·q̇| (RoboPianist).

PPO: clipped objective (0.2), GAE γ 0.99 λ 0.95, 5 epochs × 4 minibatches, value weight 1.0, gradient clip 1.0,
Adam 3e-4 with KL-adaptive learning rate (target 0.01), 48 envs × 64 steps per update, 8 s episodes.

Episode mix (p5/p6): 60% real-music excerpts, 10% major scales (G, A, E), 30% random five-finger exercises.
Advance one level when ≥ 300 episodes were played at the current level and training F1 > 0.4.

| Level | Corpus tempo (× piece tempo) | Exercise beat (s per eighth) | Black keys | Chords | Position shifts |
|---|---|---|---|---|---|
| 0 | 2.0 (half speed) | 0.60 | 0 | 0 | 0 |
| 1 | 1.7 | 0.50 | 0.10 | 0.05 | 0.06 |
| 2 | 1.4 | 0.40 | 0.15 | 0.12 | 0.10 |
| 3 | 1.2 | 0.33 | 0.20 | 0.18 | 0.14 (+ leaps of 3–4) |
| 4 | 1.0 (full speed) | 0.28 | 0.25 | 0.25 | 0.18 |

A piece's own tempo is our estimate (score files carry no performance tempo): the 10th-percentile gap between onsets is set
to 0.18 s, clipped to 0.35–1.2 s per quarter note, ×U(0.9, 1.1) per episode. The level numbers were hand-set, not tuned.
