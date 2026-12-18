# Two-hand robotic typing in simulation: models, evaluation protocol and results

*Dexterity RL project, typing phase. Written 2026-12-17, updated 2026-12-18. Every number below is reproducible with the commands in §7.*

## Abstract

We train a single policy to type arbitrary text on a simulated keyboard with two 20-joint robot hands (Wuji hand2) on
6-DoF wrists, using PPO from privileged state, no demonstrations. Six models trace the project:
- **First policy (t1):** mashed keys, 68% press accuracy.
- **Accuracy reward (t2):** 99.4% accuracy at 111 words per minute (wpm).
- **Training-corpus passages (t3):** 237 wpm.
- **Touch typing (t4):** the standard QWERTY finger on 98.8% of keys at 194 wpm. Fine-tuning t3 under the same reward
  could not unlearn its hunt-and-peck habit.
- **Full keyboard (t5):** capitals, digits, punctuation and Shift chords; 216 wpm, 99.4% accuracy and 98.4% correct
  fingers on held-out story text.
- **One-hour drill fine-tune (t5-ss):** 99.6% accuracy at 230 wpm on lowercase prose; 99.4% at 225 wpm on stories.

A run-until-stall test of over 250,000 words per model finds no growing failure rate with length (no "horizon"). The
remaining failures are a skill gap on pressing the same key twice. That holds on the full keyboard too (§4.4): digits,
symbols and Shift are not where the models stall. A one-letter drill fixed that letter but moved the weak spot to
another (§5).

## 1. Task and simulator

| | |
|---|---|
| Simulator | MuJoCo; physics 500 Hz (2 ms), policy 50 Hz (10 substeps per action) |
| Hands | 2 × Wuji hand2 (MJCF from `third_party_dl/wuji-description`), 5 fingers × 4 joints each, position-controlled |
| Wrists | 6-DoF per hand: x, y, z slides (kp 400) and 3 rotations (kp 30), position-controlled |
| Action (52) | per hand: 20 finger joint targets (±0.7 rad about a relaxed ready pose) + 6 wrist targets; layout L fingers 0–19, L wrist 20–25, R fingers 26–45, R wrist 46–51 |
| Keyboard | ANSI geometry: 19.05 mm key pitch, 18 mm caps, 4 mm travel, spring 275 N/m. A key **registers** when pushed 2.0 mm down and re-arms above 1.2 mm. t1–t4: 26 letters + space (27 keys). t5: 49 keys (number row, punctuation, both Shift keys); capitals and shifted symbols are chords |
| Observation (286; t5 333) | hand joint positions and velocities, 10 fingertip positions (keyboard frame) and fingertip-to-target-key vectors, every key's depression and down flag, the next 3 characters (key position, space flag, hand side, valid; t5 + needs-Shift), time since the last correct character, previous action. Privileged state, no vision |
| Episode | one prompt. Ends when the prompt is finished, or after **1.5 s without a correct character (a stall)**. A wrong key does not advance the prompt and there is no backspace, so after a mistake the hands must press the right key |

## 2. Training

**Algorithm.** PPO (`src/typing_ppo.py`):
- **Networks:** separate policy and value MLPs (512-256-128, ELU), running observation normalisation, state-independent
  Gaussian std (initial log std −1.2); 629k parameters.
- **Rollouts:** horizon 64 steps × N parallel environments (6 × 8 = 48 for t1–t4, 12 × 8 = 96 for t5).
- **Update:** γ 0.99, GAE λ 0.95, clip 0.2, 5 epochs × 4 minibatches, value coefficient 1.0, gradient-norm clip 1.0, no
  entropy bonus.
- **Learning rate:** Adam at 3e-4, adapted to a KL target of 0.01 (÷1.5 above 0.02, ×1.5 below 0.005, bounded 1e-5 to 1e-3).
- **Hardware:** a single NVIDIA Jetson Thor (14 CPU cores run the simulation; its GPU does the update). One training seed
  per model.

**Curriculum.** Prompt length in tokens (words) starts at `--tokens`. It grows by one when ≥300 episodes at the current
length finish more than 60% of prompts with press accuracy above `--acc_at`, up to `--max_tokens`.

**Training prompts** (all generated on the fly; none of the test text below is ever used):
- **t1, t2:** random common words (755-word list) and random 2–5 letter strings (30%).
- **t3, t4:** 50% runs of consecutive words from 25 training passages (`data/typing_corpus_train.txt`, 887 words); else
  words or letter strings (20%). Up to 40 words.
- **t5:** 50% training passages in sentence case with commas and end punctuation. The rest are token mixes: words,
  Capitalised, CAPS, letter strings, numbers, years, times, prices, percentages, phone numbers, fractions, #n, brackets and
  quotes, `a@b`, `x^2`, and ~16% words with a doubled letter. Up to 40 tokens.

**Rewards** (`REWARD_VERSIONS` in `src/typing_env.py`; each builds on the previous one):

| version | adds |
|---|---|
| t1 | reach shaping (nearest fingertip of the right hand to the target key), +5 per correct key (+ speed bonus), −2 per wrong key, −0.05 per wrongly held key, −0.02 per step, +10 on finishing |
| t2 | wrong key −6 (more than a correct key earns); the full +5 only for a clean character (no wrong key since the last correct one), otherwise +2 |
| t4 | touch typing: each key has its standard QWERTY finger (home row ASDF / JKL; space either thumb). Reach counts only that finger; a correct key pressed by another finger earns ×0.3. Posture: −0.3·mean(a²) over idle fingers, −0.05·mean(a²) for the working finger. Joint speed: −0.0005·mean(finger joint velocity²) |
| t5 | t4 on the full keyboard. A shifted character needs the opposite hand's pinky on Shift (reach split between the key and Shift, +0.05 per step while the right Shift is held) |

**Models**

| model | init | reward | train time | env steps | envs | prompts (max tokens) | checkpoint |
|---|---|---|---|---|---|---|---|
| t1 | scratch | t1 | 21 min | 2.4 M | 48 | words + letters (6) | `checkpoints/typing/typing-t1-mash.pt` |
| t2 | t1 | t2 | 35 min | 3.9 M | 48 | words + letters (2) | `checkpoints/typing/typing-t2.pt` |
| t3 | t2 | t2 | 300 min | 40.2 M | 48 | + training passages (40) | `checkpoints/typing/typing-t3-corpus.pt` |
| t4-ft | t3 | t4 | 240 min | 34.3 M | 48 | as t3 (40) | `runs/typing_v4_ft/typing_last.pt` |
| **t4** | scratch | t4 | 240 min | 29.5 M | 48 | as t3 (40) | `checkpoints/typing/typing-t4-touch.pt` |
| **t5** | scratch | t5 | 360 min | 87.9 M | 96 | full-keyboard mix (40) | `runs/typing_v5/typing_last.pt` |
| **t5-ss** | t5 | t5 | 60 min | 14.3 M | 96 | as t5, ~12% of tokens replaced by "ss" drills; lr 1e-4 (40) | `runs/typing_v5_ss/typing_last.pt` |

All models are licensed for commercial use: their training data is generated text plus our own typing corpus
(`data/LICENSES.json`).

## 3. Evaluation protocol

All tests use text the models never trained on. Scripts: `src/typing_eval.py` (tests A and B) and
`src/typing_horizon.py` (test C).

**Test A, prose (all models).** The 12 held-out passages of `data/typing_corpus_test.txt`: lowercase letters and spaces,
2,052 characters (31–37 words each).

**Test B, stories (full-keyboard models).** The opening of each of 12 original short stories
(`data/typing_stories.txt`), cut at the last word boundary before character 175 and typed exactly as written: capitals,
digits, punctuation, 2,036 characters.

**Procedure, per model and test:**
- Each passage starts from a fresh reset, with both hands at the ready pose.
- The policy acts deterministically (mean action, no sampling).
- A passage ends when it is finished, after a stall (1.5 s without a correct character), or at 1.2 s per character + 5 s.
  The next passage then starts fresh.
- Figures are totals over the 12 passages.

**Determinism and uncertainty.** Simulator and policy are deterministic, so **seed 0 is the result**: any re-run
reproduces it keystroke for keystroke. Two further measures give an uncertainty:
1. **95% bootstrap interval over passages:** 4,000 resamples of the 12 passages. This captures the sensitivity to which
   text is typed.
2. **Robustness check:** 4 further runs (seeds 1–4), each moving both wrists by an offset drawn from N(0, 4 mm) per axis
   at every reset.

**Metrics.**
- **Characters correct:** correct characters typed / characters in the test. Passages finished out of 12.
- **Accuracy:** correct characters / key presses; Shift presses are not counted. 99.4% means 6 stray key presses per
  1,000; for t5 on test B that is 12 stray presses in 2,048.
- **Speed:** wpm = (correct characters / 5) / minutes. Each passage is timed from its start to its last correct
  character (or the stall), so hesitations and corrections count against it.
- **Correct finger:** the share of correct characters pressed by the touch-typing finger. The finger is the fingertip
  nearest the key when it registers. Shifted characters also need the opposite hand's Shift. Measured the same way for
  every model, including t1–t3, which were not trained for it.
- **Posture:** mean squared finger action over all 10 fingers and all steps. 0 is the relaxed ready pose; 1 would be
  every finger at the edge of its range. **Lower is more relaxed.**

**Test C, long horizon (zen mode).** Does a model keep typing indefinitely, or does its failure rate grow with length?
- **Setup:** each trial types fresh continuous text until it stalls, or reaches 5,000 words and is censored. 4 sequences
  of each text kind type 20,000 words each.
- **Text kinds:**
  - prose: held-out passages, reshuffled.
  - words: random common words.
  - story: the 12 stories, lowercased with punctuation removed.
  - Full keyboard only: storyfull (stories as written), prosefull (held-out prose in sentence case with punctuation) and
    mixed (generated like t5 prompts).
- **Analysis:** reported as stalls per 1,000 words typed, with exact Poisson intervals. Every stall's context is read
  before any long-horizon model is fitted (see `HORIZON.md`).

## 4. Results

### 4.1 Test A, held-out prose (2,052 characters, lowercase)

| model | chars correct | finished | accuracy (95% CI) | wpm (95% CI) | correct finger | posture ↓ | wrist offsets ±4 mm (4 runs): chars / finished / accuracy / wpm |
|---|---|---|---|---|---|---|---|
| t1 | 1862 (90.7%) | 9/12 | 67.8% (66.4–69.0) | 126.5 (123–130) | 50.9% | 0.080 | 1804–1935 / 9–11 / 66.8–68.2% / 126–127 |
| t2 | 2052 | 12/12 | 99.42% (99.13–99.71) | 110.9 (107–115) | 33.4% | 0.155 | 1951–2052 / 11–12 / 99.4–99.7% / 112–113 |
| t3 | 2052 | 12/12 | 99.27% (99.08–99.47) | 237.2 (235–240) | 51.7% | 0.428 | 2052 / 12 / 99.1–99.4% / 236–237 |
| t4-ft | 2052 | 12/12 | 99.76% (99.61–99.90) | **254.1** (251–257) | 52.1% | 0.408 | 1918–2052 / 11–12 / 99.4–99.7% / 250–254 |
| **t4** | 2052 | 12/12 | 99.18% (98.59–99.66) | 193.9 (190–197) | **98.8%** | **0.270** | 2052 / 12 / 99.1–99.5% / 194–197 |
| **t5** | 2052 | 12/12 | 98.56% (98.41–98.71) | 215.4 (212–219) | **98.8%** | 0.280 | 2052 / 12 / 98.7–98.8% / 215–218 |
| **t5-ss** | 2052 | 12/12 | 99.61% (99.37–99.85) | 230.0 (228–232) | **98.8%** | 0.332 | 2052 / 12 / 99.4–99.6% / 228–230 |

### 4.2 Test B, held-out stories as written (2,036 characters: capitals, digits, punctuation)

| model | chars correct | finished | accuracy (95% CI) | wpm (95% CI) | correct finger (incl. Shift hand) | posture ↓ | wrist offsets (4 runs): accuracy / wpm |
|---|---|---|---|---|---|---|---|
| **t5** | 2036 | 12/12 | 99.41% (99.12–99.71) | 216.1 (213–219) | 98.4% | 0.285 | 99.3–99.4% / 216–217 |
| **t5-ss** | 2036 | 12/12 | 99.41% (99.12–99.71) | 225.3 (224–227) | 98.4% | 0.332 | 99.1–99.3% / 225–226 |

t1–t4 cannot take this test: their keyboard has no Shift, digits or punctuation.

### 4.3 Test C, long horizon (zen mode, lowercase kinds: prose, words, story)

| model | words typed | stalls | stalls on a doubled letter (2nd press) | other stalls per 1,000 words | mean words between other stalls |
|---|---|---|---|---|---|
| t3 | 244,968 | 85 | 54 (mostly "rr") | 0.127 (0.086–0.180) | ~7,900 |
| t4 | 255,001 | 209 | 204 (mostly "nn") | 0.020 (0.006–0.046) | ~51,000 |
| t5 | 254,522 | 50 | 49 (all "ss") | 0.004 (0.0001–0.022) | ~250,000 (1 stall) |
| t5-ss | 249,754 | 9 | 9 (all "ee" in one story's "seemed") | 0 (0–0.015) | no other stall |

- **No horizon.** Outside doubled letters, the failure rate does not rise with the number of words typed.
- **Doubled-letter stalls.** To type the same key twice, a finger must lift far enough for the key to re-arm. Each model
  has one or two letters where it does not lift far enough, and then stalls every time:
  - t3: "ww" and "rr";
  - t4: "nn";
  - t5: "ss", 42 times on one story's "kindness", which every story sequence reaches.
- **How t5 got here.** Adding doubled-letter words to the t5 prompts removed the t3 and t4 failures.
- **t5-ss.** The "ss" drill removed the "ss" stall, but the same weakness moved to "ee" ("seemed").

### 4.4 Test D, long horizon on the full keyboard (zen mode)

Same procedure as test C, on three full-keyboard text kinds: **storyfull** (the held-out stories exactly as written),
**prosefull** (held-out prose with random sentence case, commas and end punctuation) and **mixed** (500-token prompts
generated like the t5 training mix: words, capitals, digits, phone numbers, prices, times, symbols and random letter
strings; generator seed offset 3000). A trial ends at 5,000 words or the first stall. The failing character is the
26th character of the stored 40-character context.

| model | kind | words typed | stalls | words per stall | accuracy | wpm | where it stalls |
|---|---|---|---|---|---|---|---|
| t5 | storyfull | 86,786 | 37 | 2,346 | 99.04% | 213 | all 37: 2nd "s" of "kindness" |
| t5 | prosefull | 80,000 | 0 | no stall | 98.70% | 215 | none |
| t5 | mixed | 81,877 | 134 | 611 | 97.85% | 181 | almost all a repeated key: "ww" (powwow, glowworm), "qq" in random strings, "ss" (mess), "55"/"22" in numbers, "%" after a 5 |
| t5-ss | storyfull | 91,521 | 7 | 13,074 | 99.29% | 226 | "ee" in "seemed" (4) and "teenage" (3) |
| t5-ss | prosefull | 83,345 | 4 | 20,836 | 99.44% | 225 | all 4: the space after "a" in one passage ("In a line") |
| t5-ss | mixed | 90,474 | 20 | 4,524 | 98.35% | 196 | "jh" (same finger, adjacent keys) and "ww" in random letter strings; one "=" |
| t5-ss | lowercase prose / words | 160,000 | 0 | no stall | 99.4% | 218–232 | none |

- **Digits, symbols and Shift are not the bottleneck.** Nearly every full-keyboard stall is the same key pressed twice
  (or, for t5-ss, two keys under one finger). This is the doubled-letter re-arming failure of test C.
- **The single-letter drill moves the weak spot instead of removing it:** t5's "ss" is gone, t5-ss stalls on "ee".
  The next fine-tune should drill every repeated key and same-finger pair at once.
- **Statistics caveat.** A pooled Weibull fit across all stalls gives a misleading *decreasing* hazard, because it mixes
  a near-certain failure point with a near-zero background rate. Always inspect failure contexts first (`HORIZON.md`).

## 5. Progression and findings

1. **t1 → t2: accuracy before speed.** Under t1, mashing several keys at once paid: 105–127 wpm at 47–68% accuracy. Making a
   wrong key cost more than a correct key earns (t2) gave 99.4% accuracy within 35 minutes of fine-tuning.
2. **t2 → t3: speed from realistic text.** Training on real passages up to 40 words doubled the speed (111 → 237 wpm) at the
   same accuracy. t3 used only about half of its fingers in the textbook way, with idle fingers at extreme angles
   (posture 0.43).
3. **t4: touch typing has to be learned from the start.** Under the touch-typing reward, a fresh policy reached the
   standard finger on 98.8% of keys and relaxed idle fingers (posture 0.27). Fine-tuning t3 under the same reward did
   not: it kept t3's fingering (52%) and got faster (254 wpm). The reward makes the wrong finger costly, but the
   entrenched habit stayed in place for 4 hours.
4. **t5: full keyboard.** One policy types capitals, digits and punctuation with correct Shift chords. It is faster than
   t4 (216 vs 194 wpm) with the same fingering. Its lowercase accuracy (98.6%) is slightly below t4's: most stray presses
   are a neighbouring key on a missed press.
5. **Long horizon.** All three models tested keep typing indefinitely except on specific doubled letters. That is a
   motor-skill gap (re-arming a key), not drift or accumulating error.

6. **t5-ss: a 1-hour drill helps overall.** Fine-tuning t5 for 60 minutes with ~12% of tokens replaced by "ss" words
   (kindness, guess, class, ...) and random "xssx" strings (`--focus s --p_focus 0.12 --lr 1e-4`) raised lowercase
   accuracy from 98.56% to 99.61% and speed from 215 to 230 wpm (test A), kept story accuracy at 99.41% while speeding
   up to 225 wpm (test B), and cut full-keyboard stalls about fivefold (test D). Costs: posture rose from 0.28 to 0.33,
   and the doubled-letter stall moved from "ss" to "ee".

## 6. Limitations

- **Privileged state.** The policy reads joint and fingertip positions and the next 3 characters directly; there is no
  vision or touch sensing.
- **One training seed per model.** Differences between models of a few wpm or tenths of a percent are within the
  bootstrap intervals and should not be over-read. The large effects (finger use, posture, accuracy t1 → t2) are far
  outside them.
- **Deterministic environment.** The intended wrist jitter at reset is overwritten by the ready-pose loop
  (`TypingEnv.reset`). Every training episode therefore starts from the same pose; text is the only variation. The
  wrist-offset runs in §4 test robustness to this.
- **Finger attribution is geometric.** It credits the fingertip nearest the key at registration, which can misattribute
  a press when two fingertips are close.
- **No backspace.** Accuracy counts stray presses; the text is never corrected.
- **Small fixed tests.** 2,052 and 2,036 characters. The zen test supplies the long-run evidence.
- **Different texts in tests A and B.** Test A (lowercase prose) and test B (stories with capitals and punctuation) use
  different texts, so compare models within a table, not across tables.
- **Earlier progress messages:** the "posture" row there was mislabelled "higher is better". It is lower-is-better, as
  defined in §3. Also, single-run "test" figures quoted before this report used the same passages, but without intervals.

## 7. Reproduce

```bash
cd ~/dexterity_rl && export MUJOCO_GL=egl OMP_NUM_THREADS=1
# training (examples; the exact command of every run is in runs/typing_run*.sh, runs/after_sort_1217.sh, runs/typing_t5_run.sh)
.venv/bin/python src/typing_ppo.py --out runs/typing_v4_scratch --workers 6 --per_worker 8 --horizon 64 --max_minutes 240 \
   --reward_v t4 --tokens 1 --max_tokens 40 --p_passage 0.5 --p_letters 0.2 --acc_at 0.85
.venv/bin/python src/typing_ppo.py --out runs/typing_v5 --workers 12 --per_worker 8 --horizon 64 --max_minutes 360 \
   --reward_v t5 --tokens 1 --max_tokens 40 --p_passage 0.5 --p_letters 0.2 --acc_at 0.85
# tests A and B (seed 0 = the result; seeds 1-4 = wrist offsets) -> reports/typing/eval.json
.venv/bin/python src/typing_eval.py --out reports/typing/eval.json --seeds 5 --jobs 3 \
   t1=checkpoints/typing/typing-t1-mash.pt t2=checkpoints/typing/typing-t2.pt t3=checkpoints/typing/typing-t3-corpus.pt \
   t4_ft=runs/typing_v4_ft/typing_last.pt t4=checkpoints/typing/typing-t4-touch.pt t5=runs/typing_v5/typing_last.pt \
   t5ss=runs/typing_v5_ss/typing_last.pt
# t5-ss fine-tune
.venv/bin/python src/typing_ppo.py --out runs/typing_v5_ss --init runs/typing_v5/typing_last.pt --workers 12 --per_worker 8 \
   --horizon 64 --max_minutes 60 --reward_v t5 --tokens 40 --max_tokens 40 --p_passage 0.5 --p_letters 0.2 --lr 1e-4 \
   --focus s --p_focus 0.12
# test C (zen) and its statistics
.venv/bin/python src/typing_horizon.py --ckpt runs/typing_v5/typing_last.pt --out runs/zen_t5 --zen --cap 5000 --budget 20000 \
   --kinds prose,words,story --seqs 4 --jobs 12
# test D (full-keyboard zen); for t5-ss the lowercase kinds were included in the same run
.venv/bin/python src/typing_horizon.py --ckpt runs/typing_v5/typing_last.pt --out runs/zen_t5full --zen --cap 5000 --budget 20000 \
   --kinds storyfull,prosefull,mixed --seqs 4 --jobs 12
.venv/bin/python src/typing_horizon_stats.py t5=runs/zen_t5
# video and Blender export of the 60 s story excerpt
.venv/bin/python src/typing_render.py --ckpt runs/typing_v5/typing_last.pt --out runs/typing_excerpt/t5 --slow 1 --no_test --prompt "$(cat runs/typing_excerpt_60s.txt)"
.venv/bin/python src/export_blender.py --task typing --ckpt runs/typing_v5/typing_last.pt --prompt "$(cat runs/typing_excerpt_60s.txt)" --name typing_excerpt_t5
```

Per-passage results, stall contexts and the protocol text are stored in `reports/typing/eval.json`.

**Media.**
- `reports/typing/media/typing_t5_excerpt_60s.mp4`: t5 typing 1,104 characters of a held-out story; 214 wpm, 9 stray
  keys, 62 s.
- `runs/blender/typing_excerpt_t5_kit.zip`: the same episode for Blender, with the rig, add-on, motion, monitor images
  and a HOWTO.
- `reports/typing/media/typing_t5ss_excerpt_60s.mp4`: t5-ss on the same excerpt; 227 wpm, 12 stray keys. Blender motion:
  `runs/blender/typing_excerpt_t5ss.motion.json` and `typing_excerpt_t5ss_seq/`.
