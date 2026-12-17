# Next experiment: FürElise-labelled fingering + transformer generalist distilled from experts (running note)

Shorthand (F1, H1′, p1–p6, …), the training formula and the curriculum: [GLOSSARY.md](GLOSSARY.md).

Started 2026-12-15. A running note: add to it as facts arrive, and date each change in the log at the end.
Mark what's verified ✅, what's from memory or unverified ❓, and what's still open ⏳.

## Goal (H1, from NOTES.md)
H1 says a transformer generalist, trained by supervised learning (DAgger) from per-piece RL experts and reading the
score as a note list with fingering, can sight-read pieces it has never seen.
- **Pass:** on held-out pieces, it clearly beats the best pure-RL sight-reader and gets close to a dedicated expert's
  ceiling.
- **Fail:** it matches its experts but stays near the RL baseline on new music.

New since H1: use **FürElise** for fingering and wrist plans now, instead of waiting for PIG. PIG becomes a later
cross-check.

## Baselines to beat (held-out real music, F1 over (key, step), tempo level 2)
| model | RoboPianist's 8 pieces | held-out | notes |
|---|---|---|---|
| p5 final (registered `piano-p5-music`) | 0.44 | 0.23 | best checkpoint, iter 22800: held-out 0.30 |
| p6 events obs, 9600 after restart | 0.54 | **0.29** | best p6 held-out so far ✅ |
| p6 events obs, 11700 after restart | 0.58 | 0.26 | memorising practice pieces? ⏳ watch the last renders |
| per-piece PPO expert, Twinkle (p3, grid obs) | — | 0.77 on its own piece | the per-piece ceiling reference |

⏳ Pick the p6 checkpoint to register as the RL sight-reading baseline (last vs best held-out).

## Step 0: what one expert costs (running after p6, `runs/expert_cost_run.sh`)
- SAC (DroQ) vs PPO, Twinkle right hand and the Nocturne, 6 h each, event observation, reward p4.
- ✅ Done 2026-12-16 (4 runs in parallel on one machine, 360 min each). Training F1 is smoothed; render F1 is on the full piece.

  | Run | Env steps | F1 ≥ 0.7 | F1 ≥ 0.8 | F1 ≥ 0.9 | Best render F1 | Final render F1 |
  |---|---|---|---|---|---|---|
  | PPO Twinkle | 14.4 M | 23 min / 0.84 M | 34 min / 1.2 M | 53 min / 2.0 M | 0.991 @ 4100 | 0.975 |
  | SAC Twinkle | 2.3 M | 36 min / 0.24 M | 54 min / 0.35 M | 90 min / 0.58 M | 0.988 (final) | 0.988 |
  | PPO Nocturne | 15.4 M | 290 min / 12.4 M | never | never | 0.785 @ 4000 (~290 min) | 0.620 |
  | SAC Nocturne | 2.4 M | never (0.64 at end) | never | never | 0.680 (final) | 0.680 |

  - Per wall-clock minute PPO is faster (about 1.5× on Twinkle). Per env step SAC is about 3–4× more efficient
    (Twinkle F1 0.8 at 0.35 M vs 1.2 M steps; at SAC's 2.4 M steps PPO Nocturne was only at F1 0.10).
  - PPO Nocturne peaked and then degraded (0.785 → 0.62 render) in the last hour: keep the best checkpoint by render, not the last.
  - SAC was still improving at the cut (Nocturne 0.43 → 0.68 in the last 3 h), so its 6 h figure is a lower bound.
  - SAC render curve, recovered after a render-loop bug (text sort skipped checkpoints past 97000; fixed in src/piano_render.py): Nocturne 0.08, 0.33, 0.43 (165 min), 0.55 (225), 0.64 (285), 0.66 (345), 0.68 (360). Twinkle 0.82, 0.91, 0.98 (180), 0.99 (240), 0.98, 0.99. Nocturne gains were slowing in the last hour.
  - Cost per expert on this machine: an easy piece ~1 h; a real piece (Nocturne) ≥ 5 h and still < 0.8. Too slow for 100+ experts from scratch.
- This sets how many experts we can afford. For example, 100 pieces × 6 h on one machine is 25 days: too many.
  Experts must be shorter (a ~20 s clip like FürElise, or excerpts) or cheaper (SAC, warm-started from p6).
- Warm start ❌ (tested 2026-12-16, `runs/expert_warmstart_run.sh`, out `runs/expert_ppo_nocturne_ws`): PPO Nocturne from
  p6's final weights, otherwise identical to the from-scratch run; compared at equal env steps. Pass bar was render F1
  0.72 by 4.6 M steps (2× faster). **Failed.**

  | Env steps | Warm start, training F1 | From scratch, training F1 | Render F1 |
  |---|---|---|---|
  | 0 | n/a | n/a | p6 0.13 |
  | 0.92 M | 0.18 | 0.002 | warm 0.16 |
  | 2.2 M | 0.20 | 0.08 | scratch 0.24 |
  | 3.7 M | 0.28 | 0.30 | warm 0.31 |
  | 4.6 M | 0.31 | 0.41 | |
  | 5.8 M | 0.35 | 0.51 | scratch 0.65 |
  | 6.2 M | 0.37 | 0.53 | warm 0.43 |
  | 9.15 M | 0.45 (end) | 0.62 | warm 0.48 (end); scratch 0.72 (at 9.2 M) |

  - Ahead only for the first ~3 M steps; from scratch passes it at ~3.5 M and leads by ~0.15 from then on.
  - p6 brings a cautious habit: precision 0.85–0.9 but recall ~0.3, and less exploration (action std 0.22 vs ~0.29).
  - Plan experts from scratch (~5 h of PPO per real piece). Cut cost with short clips and a lower bar instead.
  - Untested variant: warm start with log_std reset to the default (−1.2), to restore exploration.

## FürElise dataset (rcwang/for_elise): facts
✅ From the HF card and the paper (arXiv 2410.05791):
- **Size:** ~10 h, 153 pieces, 15 professional pianists, classical. The paper's conclusion says 8 h / 11 pianists / 98
  pieces, which contradicts its abstract; check `metadata.json` after the download.
- **Files:**
  - `dataset.zip`, 47 GB, one archive.
  - Per piece: `motion.pkl`, `midi.mid`, `audio.mp3`, `vis/pressed_keys.pkl`, `vis/metadata.json`.
  - Top-level `metadata.json` (name, composer, piece_id, subject_id).
- **motion.pkl:** per hand,
  - `joints` N×21×3;
  - `mano_params`: `global_translation` N×3, `global_rotation` N×3×3, `pose` N×45 (PCA), `shape` 10, `verts` N×778×3.
- **Motion:** 59.94 fps. Markerless (5 GoPros, HaMeR keypoints, triangulation, MANO fit), then IK refined toward the MIDI
  key presses.
- **Motion vs MIDI agreement:** precision 0.886, recall 0.925, F1 0.865. So derived finger labels will be noisy.
- **No fingering labels.** Finger per note must be derived from fingertip positions.
- **Licence:** CC BY-NC 4.0, so research only. ⏳ Confirm the project is non-commercial, or ask the owner.
- **Disk:** 47 GB zip plus about as much unzipped. There's 1.5 TB free on /.

## FürElise method (for contrast, and what to borrow)
- Simulated human hands, 27 DoF each with a 6-DoF wrist, IsaacGym, 60 Hz control.
- A diffusion model (EDGE-style), shared across pieces, makes 2 s windows of reference motion. Retrieval from the dataset
  picks the matching windows. PPO plus two discriminators then imitates them, **one policy per piece** (1–3 days per
  ~20 s clip on one A5000). F1 > 0.8 on 14 test pieces after that per-piece training.
- They list fingering mistakes (no finger crossing) as a weakness. Explicit fingering input is our planned fix.
- Their policy sees 5 upcoming key goals; ours sees 24 notes over 2 s with finger, onset and release.
- Borrow: the 2 s planning window, and retrieval of reference wrist paths.
- Skip: discriminators on human finger motion, because Wuji's kinematics differ.

## PIG dataset ✅ (checked 2026-12-15)
- Nakamura, Saito and Yoshii, "Statistical Learning and Estimation of Piano Fingering" (arXiv 1904.10237).
- 150 pieces, 309 fingering annotations by 1–6 annotators per piece, about 100k finger tags on about 49k notes.
- Access by request, through the PIG Dataset page linked from statpianofingering.github.io. HMM baseline code is public.
- Higher-order HMMs did best in the paper. Later work (LSTM/GNN pre-trained elsewhere, then fine-tuned on PIG) beats them.
- RP1M took its sheet music partly from PIG. RoboPianist's ETUDE-12 pieces come from PIG.
- Role for us: the ground-truth test for the fingering annotator, plus more labels. It no longer blocks this experiment.

## Prior work on generalist piano policies ✅ (searched 2026-12-15) — read before claiming novelty
**H1 has already been tested, and it works, given enough experts.** Three papers distil per-song experts into one
multi-song policy:

| paper | hands | experts | generalist | unseen-song F1 |
|---|---|---|---|---|
| RP1M (CoRL 2024, arXiv 2408.11048) | 2× Shadow, RoboPianist | ~2089 DroQ experts, **21 GPU-h each (43,869 GPU-h)**, OT fingering computed during RL (no fingering input) | BC on expert rollouts: MLP, BeT, diffusion U-Net / transformer | 20 OOD GiantMIDI songs, by number of training songs 12→150: DP-T **0.19→0.32**, DP-U 0.18→0.26, MLP 0.08→0.19. Gap to the RL specialists remains. |
| PianoMime (CoRL 2024, arXiv 2407.18178) | RoboPianist hands + forearm z-slide | per-clip PPO, residual on IK from YouTube fingertip tracks (60 songs, 431 × 30 s clips) | two-stage diffusion: notes→fingertips, then fingertips→joints; goal encoder pre-trained on GiantMIDI | 12 unseen clips **0.56–0.57**, but **0.33 on classical ETUDE-12** (mostly pop in training). Multi-song RL baseline 0.13. ~15 Hz inference. |
| OmniPianist / RP1M++ (arXiv 2511.02504) | Shadow (also Allegro, ORCA) | same ~2000 DroQ experts, data relabelled DAgger-style | flow-matching transformer, 12 layers, BC | **0.55 on 100 novel songs**. In-distribution ~0.86 at 12 songs, ~0.80 at 900. OOD rises steadily with the number of songs. |

What this means for us:
1. "Distil experts into a transformer and it generalises" is **not new**. The open question is how cheaply.
   - They needed ~1000 songs and ~44k GPU-h for 0.55 OOD.
   - At 150 songs they were at ~0.3, which is where p6's pure RL already is.
2. **The literature's gaps, which are our angle:**
   - (a) All three are proprioception-only with a global piano roll. Both RP1M papers list "no vision" and "real robot
     untested" as limitations. p6's wrist-frame keys and notes are built for a real perception stack.
   - (b) None gives the policy a fingering or a wrist plan: RP1M computes fingering during RL, FürElise learns it.
     PianoMime's two-stage notes→fingertips is the closest thing, and it was its biggest gain (one-stage 0.26 vs
     two-stage 0.56).
   - (c) A real robot hand, Wuji, instead of Shadow.
   - (d) Data efficiency: as far as these papers go, nobody has shown a generalist with tens of experts, not thousands.
3. **Sharpened hypothesis, H1′:** giving the policy a precomputed plan (fingering + wrist path, learned from FürElise
   human data), in wrist-frame robot perception, lets a distilled generalist reach the published OOD level (~0.5) with
   **≥10× fewer experts** than RP1M/OmniPianist. The test is the RP1M-style curve, OOD F1 against number of experts,
   with and without the plan inputs.
4. **Our scores are not on their protocol (see below).** Fix that first, or no comparison holds.

## Evaluation protocol gap ⚠️ (found 2026-12-15)
- Our "held-out" score: **4 excerpts × 12 s, at tempo level 2 = 1.4× slower than written** (`corpus_tests` in
  piano_music.py), from music21's corpus.
- The literature's score: 20–100 GiantMIDI songs, 27.5 s clips (550 steps at 20 Hz), at full written tempo. PianoMime
  also reports ETUDE-12.
- So p6's 0.29 is on an easier, slower test with only 4 pieces: noisy and not comparable.
- ⏳ **Step −1:** build a fixed benchmark.
  - 20+ held-out pieces at full tempo and 27.5 s, ideally the same GiantMIDI or ETUDE pieces RP1M/OmniPianist list
    (RP1M Table 10).
  - Score p5, p6 and every later model on it.
  - Keep the 4 slow excerpts only as a quick training-time check.
- RP1M's PPO note: PPO on MJX (1024 envs) did 40M steps in 2 h on Twinkle but scored worse F1 than DroQ. That is
  relevant to tonight's SAC vs PPO runs.
- RP1M++ and PianoMime data are said to be released. RP1M uses Shadow hands, so their actions don't transfer to Wuji, but
  their clip lists and MIDI do (useful for the benchmark).

## Our embodiment: constraints for label transfer ✅ (src/piano_fingering.py, src/piano_corpus.py)
- Fingers 0–4 are right thumb to pinky; 5–9 are left.
- Wuji fingertip spacing is ~24 mm, about one white key (KEYW 0.0235 m). The span limit is **2 white keys** of spread
  in a chord (MAX_SPREAD). A human hand reaches about an octave, so many human fingerings (octaves, wide chords) are not
  playable by Wuji.
- Each hand's reach: right hand MIDI 57–96, left 33–72 (wrist slide ±0.3 m). Corpus pieces are moved by octaves into
  range and chords trimmed to 5 notes.
- Current annotator: Viterbi with hand-written costs, 58% agreement with RoboPianist's annotated fingering.
- So FürElise labels need **re-fingering for Wuji**, not a direct copy. Options:
  - (a) Use human labels where the Wuji span allows and fall back to Viterbi where not.
  - (b) Train the annotator on human labels with Wuji's span as a hard constraint at decode time.
  - (c) Use the human labels only to learn costs for the Viterbi.

## Pipeline sketch (draft, ⏳ to decide)
1. **Download and parse FürElise.**
   - For each note onset, find the fingertip (MANO joints 4/8/12/16/20, thumb to pinky) nearest the pressed key.
   - Keep it only if the nearest tip is clearly closer than the second-nearest, and the key is in `pressed_keys.pkl`.
   - Output: `data/furelise_notes.json` with notes (pitch, start, end, finger, confidence) plus the wrist path per hand.
2. **Check the label quality.**
   - Share of notes kept.
   - Agreement between pianists on the same piece.
   - Agreement with our Viterbi annotator, and with RoboPianist's fingering on overlapping pieces (Für Elise and
     Clementi may overlap ⏳).
3. **Fingering annotator:** a small transformer over the note list, trained on the FürElise labels. It predicts the
   finger per note, then a Wuji-span-constrained decode.
   - Test on held-out FürElise pieces, and later on PIG.
   - Target: beat Viterbi's 58%.
4. **Wrist plan:** human wrist x-position (across the keyboard) per hand, scaled to the Wuji reach.
   - Give it as observation features (the planned wrist x at the note's onset).
   - Or as a reward term (track the plan).
5. **Experts:** RL experts on N clips (FürElise and the corpus), fingering from the annotator, warm-started from p6.
   - N is set by Step 0's cost.
6. **Student:**
   - A transformer over the note-event tokens (the 24 notes, 21 features each, already in the event obs), plus a
     proprioception token and the 24 key tokens. It outputs 52 actions.
   - Trained by behaviour cloning from the experts, then DAgger (student drives, expert labels).
   - Comparison: the same data with an MLP student, to separate "transformer" from "distillation".
7. **Test (per H1):**
   - Held-out FürElise and corpus pieces, no expert trained on them.
   - Compare to p6 and p5.
   - Expert ceiling: train experts on 2–3 held-out pieces afterwards.

## Open decisions ⏳
- How many experts, and how long each clip (driven by Step 0).
- Whether the clips are FürElise-only (human fingering) or FürElise plus the corpus (Viterbi fingering for the corpus).
- Student input: the current event observation plus a finger channel (already there) plus wrist-plan features.
  Tokenisation and context length to decide.
- Licence check for the CC BY-NC data.
- Compute: the experts and the student compete for one GPU. Schedule them in sequence.

## Risks
- Labels: the MANO motion is 86% F1 against the MIDI, so expect 10–20% wrong or uncertain finger labels. Filter by
  confidence.
- Embodiment gap: human fingerings that need more span than Wuji has. Re-fingering might lose what made the human
  fingering good.
- Expert cost: if experts stay at hours each, the student sees few pieces and H1 can't be tested fairly.
- DAgger needs the experts to recover from the student's states. Experts trained only on their own clean rollouts may not.
  Add noise during expert training.

## Log
- 2026-12-17: **Overnight 12-16 (20:09–00:00 PST).** Throughput probe: 2/4/6 PPO experts at once = 1740/2620/3140 env steps/s
  total (870/655/520 each); 6 chosen. Expert wave 1, first 6 FürElise clips, 211 min each (~6.4 M steps), render F1 1 h → 2 h → 3 h → final:
  Grieg Berceuse 0.37/0.69/0.78/**0.81**; Mahler 0.29/0.57/0.64/0.77; Gershwin 0.29/0.67/0.68/0.74; Bach BWV 808 iv 0.24/0.54/0.63/0.70;
  BWV 808 ii 0.17/0.49/0.60/0.65; Chopin op. 28 no. 7 0.23/0.40/0.57/0.62. All still rising; resume each to F1 ≥ 0.9 (8 h cap).
  These 24 s clips learn ~2× faster per step than the 35 s Nocturne (0.65 at 5.8 M). Full DroQ (UTD 20): 9 env steps/s,
  118 k steps in 3.5 h, render 0.03; not viable in wall-clock time on this machine. Licence: experts are NON-COMMERCIAL (FürElise).
- 2026-12-16: warm start from p6 failed (render 0.48 vs from-scratch 0.72 at 9.2 M steps). Fixed the render loop's
  checkpoint sort, which had hidden SAC's last 3 h; recovered the SAC curve. Added GLOSSARY.md.
- 2026-12-16: Step 0 done (table above). Easy piece ≈ 1 h; Nocturne doesn't reach 0.8 in 6 h with either algorithm.
  PPO wins on wall-clock, SAC on steps; PPO degraded late. Warm start from p6 and shorter clips are now the priority.
- 2026-12-15: **Relabelled with the descent cue** (cost = distance − 1.0 × tip drop around the onset). The first labels
  are kept in data/furelise_notes_nearest.json.
  - The pressing tip drops ~12 mm around the onset; other tips drop ~4 mm.
  - 4.2% of labels changed. Confident labels went from 82.9% to 88.5% (299,887).
  - The ring finger barely moved (R 5.9 → 6.2%, L 2.8 → 3.2%).
  - Geometry check: each labelled finger sits centred on its key (median offset ≤ 3 mm), so there's no sideways bias.
    But ring and middle tips are only 19–20 mm apart in the reconstruction, against 26–37 mm for other neighbours.
    Either the pianists rarely use ring alone, or the MANO fit merges ring with middle. Only PIG (ground truth) can
    tell.
- 2026-12-15: **Plan once PIG arrives** (decided with the user):
  1. **Compare.** Use PIG's own pieces and its 1–6 human fingerings each. Metric: PIG's match rate (share of notes
     matching an annotator; "general" = any annotator, "highest" = the best one).
     - Score our Viterbi annotator on PIG.
     - Score the FürElise-trained annotator below on PIG; this tests the FürElise labels indirectly.
     - Ceilings and baselines: PIG's inter-annotator agreement, and Nakamura's HMM (code public).
     - Check FürElise/PIG piece overlaps for direct label checks: both have Bach, Chopin and Mozart. Look especially
       at ring-finger use.
  2. **Train the fingering annotator (the next model):**
     - A small bidirectional transformer over a hand's note sequence. Per-note tokens: pitch, black/white, interval
       to the previous note, onset gap, duration, chord position. Output: finger 0–4.
     - Hand split: given in FürElise and PIG; predicted for MIDI without one.
     - Training: cross-entropy on FürElise confident labels, weighted by margin. Then fine-tune on PIG's training
       split, holding out PIG pieces for test.
     - Decoding: constrained (Viterbi over the model's per-note probabilities) with Wuji's span, at most 5 per hand,
       and fingers still holding notes unavailable.
     - Targets: beat Viterbi (51–58% agreement) and approach PIG's inter-annotator level.
  3. Then the annotator fingers the expert clips. The experts (PPO now looks cheapest for easy pieces) train on them.
     The student policy transformer, distilled by DAgger, is the model after that.
- 2026-12-15: **Full-tempo benchmark results** (RP1M's 20 songs, 27.5 s, recorded tempo; reports/piano/bench/*.json).

  | checkpoint | as written F1 (P / R) | Wuji-adapted F1 |
  |---|---|---|
  | p3-16h | 0.133 (0.32 / 0.09) | 0.172 |
  | p4-corpus | 0.169 (0.29 / 0.13) | 0.213 |
  | p5-music (registered) | **0.176** (0.32 / 0.13) | 0.206 |
  | p5 @22800 | 0.175 (0.34 / 0.12) | 0.200 |
  | p6 @9600 | 0.138 (0.42 / 0.09) | 0.173 |
  | p6 @13800 | 0.142 (0.44 / 0.09) | 0.180 |
  | p6 @15800 | 0.149 (0.48 / 0.09) | 0.192 |
  | p6 final (registered) | 0.151 (0.45 / 0.10) | 0.193 |

  - **p6 vs p5 is a tie at full tempo:** −0.025 ± 0.023 (SE) per song; p6 better on 7 of 20 songs. The slowed
    4-excerpt check (p6 0.31–0.36 vs p5 0.23–0.30) was misleading.
  - **p6 is tempo-limited:**
    - F1 against notes/s: corr −0.65 for p6, −0.08 for p5.
    - Slow half (< 8.5 notes/s): p6 0.196 vs p5 0.186.
    - Fast half: p6 0.106 vs p5 0.165.
    - p6 is precise (0.45) but misses notes (recall 0.10). It reached full tempo (level 4) only in its last hours.
  - **Against the literature:** all our pure-RL generalists (0.13–0.18) sit with RP1M's 12-song distilled policies
    (DP-T 0.19, DP-U 0.18, MLP 0.08), with no experts at all. They sit below RP1M at 150 songs (0.32) and OmniPianist
    (0.55, 100 different songs).
  - Best and worst songs for p6: Liszt Romance oubliée (1.7 notes/s) 0.53; Kock Melancholie 0.04.
  - **Choose checkpoints on this benchmark from now on**, not the 4 slowed excerpts. Next p6-style run: train at full
    tempo earlier (curriculum to level 4 sooner, or tempo randomisation).
- 2026-12-15: FürElise labels done → data/furelise_notes.json (74 MB).
  - Coverage: 153 pieces, **338,821 notes**, **82.9% confident** (280,890).
  - Geometry from the data: median 8.5 mm tip-to-key (other setups ≥31 mm). The thumb/pinky side check passes for both
    hands.
  - Agreement with our Viterbi annotator on confident labels: 51%. On RoboPianist's pieces it was 58%; Viterbi is
    span-limited for Wuji.
  - Wuji can't span 11.6% of the notes (chords too wide).
  - Plausibility:
    - Hand split: right-hand median pitch 71, left 55; 11% of right-hand notes are below middle C.
    - Finger order: within chords it follows pitch for 100% of 54k pairs. That's nearly guaranteed by nearest-tip
      labelling, so it's a weak check.
  - ⚠️ **Ring finger under-labelled:** R 7.1%, L 3.7% of notes, against roughly 15–17% expected for pianists. Its labels
    also have low margins (11–12 mm vs 21 mm for other fingers), so ring presses are probably going to the middle or
    little finger.
    - Fix to try: pick the fingertip moving down fastest at onset, not only the nearest (cheap, CPU).
    - Then validate against PIG; FürElise has no pieces that overlap RoboPianist's fingered ones.
- 2026-12-15: Step -1 benchmark built: src/piano_bench.py, data/piano_bench_rp1m20.json.
  - RP1M's 20 OOD songs (all found in GiantMIDI v1.2), first 27.5 s at the recorded tempo.
  - Median 8.5 notes/s; 99% of notes in Wuji reach.
  - Variants: "asis" (literature-comparable) and "wuji" (octave-fitted, unplayable notes dropped).
  - Eval queued (runs/piano_bench_run.sh) after the FürElise labels and p6: p3-16h, p4, p5, p5@22800, p6@9600 and p6 last.
  - Smoke test: p5 scores 0.24 on Lack's Menuet (wuji variant).
- 2026-12-15: FürElise download started (third_party_dl/for_elise, 47 GB). Label script src/furelise_labels.py written;
  runs/furelise_labels_run.sh runs it when the download finishes, writing data/furelise_notes.json. Licence tracking
  added: data/LICENSES.json (sources) + checkpoints/LICENSES.json (per model). p4/p5/p6 are NON-COMMERCIAL because
  music21's corpus includes the Essen folk songs (non-commercial permission, 56% of our corpus). Anything trained on
  FürElise labels will be NON-COMMERCIAL too: register with --data ...,furelise. A commercial-clean piano line would need
  the corpus rebuilt without Essen and the other restricted encodings.
- 2026-12-15: web search allowed. Added prior work (RP1M, PianoMime, OmniPianist) and checked PIG. H1 already tested
  in the literature; sharpened to H1′ (plan inputs → far fewer experts). Found that our held-out test is slow and short,
  so it isn't comparable; added Step −1 (benchmark).
- 2026-12-15: note started. FürElise facts from the HF card and the paper. p6 held-out best 0.29 (9600 after restart),
  dipped to 0.26 at 11700. Download not started: waiting for the user's go-ahead (47 GB, CC BY-NC).
