# Robot pianist: model, bottleneck, and what each version tried

Shorthand (F1, H1′, p1–p6, …), the training formula and the curriculum: [GLOSSARY.md](GLOSSARY.md).

![progress](progress.png)

`progress.png` / `progress.svg` come from `python src/piano_progress_plot.py` (gruvbox colours, one per version). Rerun it after
each new run. F1 = precision/recall over (key, control step) pairs: are the right keys down at the right time (0–1).

## The model (same for every skill)

All skills (chopsticks, flicking, typing, piano) train the same class, `ActorCritic` in `src/ppo.py`, with PPO:

- **Policy:** an MLP from observation to action means, 512 → 256 → 128 with ELU activations. The last layer starts near
  zero, so the first actions are the ready pose.
- **Value:** a separate MLP of the same shape.
- **Inputs:** normalised by running mean and std, kept inside the checkpoint.
- **Actions:** a Gaussian with one learned log-std per action dimension, starting at e^-1.2 ≈ 0.30.

Each skill and each version is its own instance. Nothing is shared between skills, and only the input and output sizes
differ. The piano's is about 1.6M parameters (1,306 inputs, 52 actions). The chopsticks camera student is the only other
architecture: a CNN distilled from the teacher by DAgger.

Piano observation, p1–p5 (`obs_v="grid"`, 1,306 dims):
- joints and velocities;
- fingertip positions in world coordinates;
- depression and on/off of all 88 keys;
- RoboPianist's piano roll: 88 keys × the next 10 control rows (0.4 s);
- per finger, the next key the score assigns to it, as a vector from the fingertip;
- wrist slide command and position, and the previous action.

## The bottleneck: sight-reading

The policy is never trained on the test pieces. Every episode is a new 8 s clip of:
- one of 2,311 corpus pieces (232 more are held out);
- a scale;
- or a generated exercise.

So it can't memorise anything. It has to learn a general mapping from any note sequence to finger motion. Evidence that this,
not the PPO setup, is the limit:

| Setting | F1 |
|---|---|
| One piece only (p3 Twinkle), memorising | 0.75 in training |
| Sight-reading the practice mix (p4, p5) | 0.37–0.42 in training |
| Sight-reading test pieces it never saw | about 0.44 on RoboPianist's 8 pieces, 0.25–0.30 on held-out real music |

Same algorithm, same network: about twice the score when it can memorise.

Suspected causes, in order:
1. **Input representation.** The 88-key grid gives every key position its own input, so a pattern shifted by an interval is a
   different input and must be learned separately. The grid also only shows 0.4 s ahead: too late to start hand shifts,
   thumb-unders and leaps.
2. **RL alone for a mapping problem.** The reward says after the fact that a note was missed, not what motion would have hit
   it. Learning from experts with supervision (distillation) is the standard route to generalists (e.g. PianoMime).
3. **Curriculum.** p4 needed training F1 0.7 to speed up and never got there. It practised at half tempo for 8 h while the
   held-out tests run 1.4× faster (level 2). p5 lowered the bar to 0.4 and reached level 1 only after 5.5 h.

Held-out F1 also peaks and then declines late in every long run (p3-cont at 4.3 h, p5 at 7–9 h). Register by test score,
not the last checkpoint.

## What each version tried

| Version | Run | Change | Result | Where it got stuck |
|---|---|---|---|---|
| p1 | `piano_v1` | RoboPianist's reward and keys | F1 0.02 after 20 min | Stopped early to move to weighted keys. |
| p2 | `piano_v2` | Weighted keys with hammers; reward for hammer strikes (loudness) | Sounded F1 0.15 at 4.5 h; 0 notes sounded on real pieces | **Reward loophole:** RoboPianist pays 0.5 per step for "no wrong key", so an idle policy earned 235 per piece, the same as training return. It learned to hover. |
| p3 | `piano_v3` (+`_cont` 8 h) | Silence no longer paid; +2 per correct note, −1 per wrong; dynamics postponed until notes are reliable; exercises only | 0.33 on the 8 pieces at 8 h; best 0.385 / held-out 0.30 at about 12 h | Slow climb on exercises; held-out declines after its peak. |
| p3 Twinkle | `piano_v3_twinkle` | Same reward, one piece | 0.75 training F1 | Memorises; doesn't transfer (0.10 on the 8 pieces). |
| p4 | `piano_v4` → `piano_v4c` | Typing ports (50 Hz, finger range ±1 rad, smoothness, proximity, clean/on-time bonus, hover), bonus ×0.4 unless the score's finger plays; 30% real-music corpus | 0.44 on the 8 pieces, 0.25 held-out; score's finger 39% → 61% | Training F1 plateau about 0.4; curriculum never advanced (bar 0.7). |
| p5 | `piano_v5` | From p4: 60% real music, curriculum bar 0.4 | 0.41–0.44 on the 8 pieces; held-out best 0.30, final 0.23; score's finger 68% | Same plateau; level 1 only at 5.5 h; held-out declines late. |
| p6 | `piano_v6` | **How the robot sees the notes** (`obs_v="events"`, 1,030 dims), from scratch; otherwise as p5 | running (started 2026-12-14 14:42, 10 h) | — |

### p6 observation: what a real robot could know

On a real robot, proprioception gives the hand and arm, and a camera gives the keys. Keys can be expressed in the wrist
frame. So p6 drops the 88-key grid and world coordinates:

- **Proprioception:** joints, velocities, and fingertips in their own wrist's frame.
- **Keys under each hand (camera):** the 24 keys nearest each wrist. For each key: depression, on, whether the score wants it
  down now, and its position in the wrist frame.
- **The score as a list:** the next 24 notes up to 2 s ahead, soonest first. For each note:
  - the key's position in its hand's wrist frame;
  - the vector from the assigned fingertip to the key;
  - onset and release time;
  - held-now flag, black-key flag, and finger one-hot.
- **Wrist and action:** wrist slide position and command, and the previous action.

A pattern played an octave higher now looks the same, and the policy sees five times further ahead.

## Next steps under consideration

1. **Expert → generalist distillation:**
   - train per-piece experts with RL (memorising is easy), possibly SAC/DroQ for sample efficiency;
   - distill them into one generalist by supervised learning (DAgger);
   - use a transformer over the note list as the student.
2. **Precomputed plan:**
   - score → fingering annotator (rule-based Viterbi now, 58% agreement; a learned model once PIG arrives);
   - a planned wrist path for the whole piece, given as input or reward, so playing becomes tracking.
3. **Dynamics (weighted keys, loudness):** once note accuracy is reliable.

## Working hypothesis (2026-12-14)

**H1.** A transformer generalist trained by supervised learning (DAgger) from many per-piece RL experts can sight-read
pieces it has never seen. It reads the score as a note list with fingering annotations, and its experts play those
annotations.

H1 holds if, on held-out pieces that no expert was trained on:
1. the student beats the best pure-RL sight-reader (p5 held-out 0.30, or p6's), clearly, by more than run-to-run noise;
2. the student gets close to what a dedicated expert reaches on the same pieces. The test: train experts on a few held-out
   pieces after the fact, as a ceiling.

H1 fails if the student matches its experts on their pieces but stays near the RL baseline on new ones (memorised, not
read). Or it fails if experts are too expensive to train in the numbers needed.

Step 0 (queued behind p6, `runs/expert_cost_run.sh`): the cost of one expert, SAC (DroQ-style) vs PPO. Both run on
Twinkle (right hand) and the Nocturne (both hands), 6 h each, same reward and event observation.

Design of the next experiment (FürElise fingering + transformer student): see NEXT_EXPERIMENT.md (running note).
