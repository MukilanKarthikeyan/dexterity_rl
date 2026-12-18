# Checkpoints

Tagged, read-only copies of trained policies, one folder per task in roadmap order: chopsticks → flicking → typing → pianist → scissors → nut-bolt → juggling.
Tags are never overwritten. Each `.pt` has a `.json` beside it with its source run, SHA-256, step count, inputs and evaluation.
Licence: the strictest licence among the model's training data (sources and their licences in `data/LICENSES.json`, per model in
`checkpoints/LICENSES.json`). Every model here may be used for research; NON-COMMERCIAL ones may not be used commercially.

| Task | Tag | Licence | Inputs | Steps | Params | Evaluation | Notes |
|---|---|---|---|---|---|---|---|
| chopsticks | `student-v4-cams` | commercial OK with attribution | 4 RGB cameras 96px + proprioception (84) | – | 1,032,538 | 9% success, 100 ep | deployable policy distilled from teacher-v4 by DAgger (60 rounds) |
| chopsticks | `student-v5-cams` | commercial OK with attribution | 4 RGB cameras 96px + proprioception (84) | – | 1,032,538 | 21% success, 100 ep | distilled from teacher-v5 (171 min) by DAgger |
| chopsticks | `teacher-v1-pinch-hack` | commercial OK with attribution | privileged state (142) | 2975232 | 475,317 | – | superseded: pinched sideways for reward, never lifted |
| chopsticks | `teacher-v2-flat-sticks` | commercial OK with attribution | privileged state (142) | 4852224 | 475,317 | – | superseded: laid both sticks flat on the table |
| chopsticks | `teacher-v3-lowlift` | commercial OK with attribution | privileged state (142) | 19743360 | 478,389 | 0% success, 40 ep | superseded: carried objects at ~2 cm, 0% at 6 cm; start point of v4 |
| chopsticks | `teacher-v4` | commercial OK with attribution | privileged state (142) | 47124480 | 478,389 | 18% success, 100 ep | superseded by teacher-v5: lift curriculum reached 5 cm; pills 52% at 6 cm |
| chopsticks | `teacher-v5-171min` | commercial OK with attribution | privileged state (142) | 14446848 | 478,389 | 35% success, 96 ep | mid-run snapshot of v5: 35% at 6 cm (v4 was 18%) |
| chopsticks | `teacher-v5-final` | commercial OK with attribution | privileged state (142) | 19648512 | 478,389 | 43% success, 100 ep | end of v5 (4 h): 43% at 6 cm, but objects dropped in 21% of episodes (cubes 44%) |
| chopsticks | `teacher-v5` | commercial OK with attribution | privileged state (142) | 14446848 | 478,389 | 36% success, 100 ep | v5 checkpoint with the best training success (171 min): 36% at 6 cm, 8% object drops; same file as teacher-v5-171min |
| chopsticks | `teacher-v6-best` | commercial OK with attribution | privileged state (142) | 863616 | 478,389 | 42% success, 100 ep | teacher-v5 (171 min) + object-drop penalty 60 and slip penalty 2/step, 4 h (best checkpoint) |
| chopsticks | `teacher-v6-last` | commercial OK with attribution | privileged state (142) | 18705024 | 478,389 | 90% success, 100 ep | teacher-v5 (171 min) + object-drop penalty 60 and slip penalty 2/step, 4 h (last checkpoint) |
| flicking | `flick-v0-4min` | commercial OK | privileged state + velocity command (109) | 497664 | 446,645 | – | first 4 min, before the precision curriculum; start point of flick-v1 |
| flicking | `flick-v1-47min` | commercial OK | privileged state + velocity command (109) | 5806080 | 446,645 | carrom 10%; football 0% | 47 min: carrom 1.0 deg median aim error, 10% pocketed; football elevation not yet controlled |
| flicking | `flick-v2-59min` | commercial OK | privileged state + velocity command (109) | 7673856 | 446,645 | carrom 24%; football 37% | 59 min of v2: carrom 24% pocketed, football 37% field goals |
| flicking | `flick-v2` | commercial OK | privileged state + velocity command (109) | 34870272 | 446,645 | carrom 26%; football 55% | flick-v1 continued with per-game precision curricula, 60% football, low-angle football planner; carrom pocketing + paper-football field goals |
| typing | `typing-t1-mash` | commercial OK | privileged state (286) | 2383872 | 629,225 | – | reward t1, 21 min: completes every prompt at ~105 wpm but drums on several keys at once; 47% press accuracy. Start point of t2. |
| typing | `typing-t2` | commercial OK | privileged state (286) | 3867648 | 629,225 | – | reward t2 (accuracy-weighted), continued from typing-t1-mash |
| typing | `typing-t3-corpus` | commercial OK | privileged state (286) | 40172544 | 629,225 | – | reward t2, trained on typing-test passages + random words/letters, prompts up to 40 words; continued from typing-t2 |
| typing | `typing-t4-touch` | commercial OK | privileged state (286) | 29537280 | 629,225 | – | reward t4 (touch-typing finger per key, posture, finger-joint speed), from scratch 4 h: 194 wpm, 99.2% on the 2052-char test, 98% of keys with the touch-typing finger |
| typing | `typing-t5-full` | commercial OK | – | 87920640 | 677,353 | – | full keyboard 49 keys, 360 min scratch; test A 98.56%/215wpm, test B 99.41%/216wpm |
| typing | `typing-t5-ss` | commercial OK | – | 14303232 | 677,353 | – | t5 + 60 min ss drill; test A 99.61%/230wpm, test B 99.41%/225wpm |
| pianist | `piano-p3-16h` | commercial OK | privileged state (1306) | 25474560 | 1,673,705 | – | reward p3, continued 8 h from piano-p3 |
| pianist | `piano-p3-twinkle` | commercial OK | privileged state (1306) | 16416768 | 1,673,705 | – | reward p3, Twinkle (right hand) only |
| pianist | `piano-p3` | commercial OK | privileged state (1306) | 30068736 | 1,673,705 | – | reward p3, random five-finger exercises |
| pianist | `piano-p4-corpus` | NON-COMMERCIAL (research only) | privileged state (1306) | 37699584 | 1,673,705 | – | reward p4, exercises + scales + real-music corpus (auto-fingered) |
| pianist | `piano-p5-music` | NON-COMMERCIAL (research only) | privileged state (1306) | 79985664 | 1,673,705 | – | reward p4, continued from piano-p4-corpus: 60% real-music excerpts, curriculum bar F1 0.4 |
| pianist | `piano-p6-events` | NON-COMMERCIAL (research only) | proprioception + wrist-frame keys + note list (1030) | 56125440 | 1,391,081 | – | reward p4, notes as a list in the wrist frame (2 s ahead), from scratch; 60% real music, curriculum bar 0.4; resumed once after a power loss at 165 min |
