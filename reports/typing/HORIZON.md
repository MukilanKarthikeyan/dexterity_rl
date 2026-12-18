# Can the typists type for an arbitrary number of words? (2026-12-17)

Test: `src/typing_horizon.py --zen` - each trial types fresh text until the hands stall (1.5 s without a correct character) or
5000 words; 12 sequences per typist (4 held-out prose, 4 random common words, 4 original stories `data/typing_stories.txt`),
20,000 words each. Stats: `src/typing_horizon_stats.py` (words as exposure, stalls as events; exact Poisson CI, cluster
bootstrap over sequences, Weibull shape for a horizon effect). The first staircase run (`runs/horizon_t4`) is kept for comparison.

| | t4 touch typing | t3 hunt-and-peck |
|---|---|---|
| words typed / stalls | 255,001 / 209 | 244,968 / 85 |
| stalls on the 2nd letter of a doubled letter | **204** (`nn`: chan-nels, un-named, run-ning, spin-ning; `pp`) | 54 (`rr`: hur-ried, wor-ry) |
| other stalls | 5 → **0.020 per 1000 words** (CI 0.006-0.046), ~51,000 words between | 31 → 0.127 per 1000 (CI 0.086-0.180) |
| doubled-letter probe (each letter in 5 contexts) | `nn` 0/5, `rr` 4/5, all else 5/5 | `ww` 0/5, all else 5/5 |

Findings
- **No horizon.** Apart from one missing micro-skill, the stall risk does not grow with length: t4's other stalls are ~1 per
  51,000 words, spread over positions. The pooled Weibull shape k < 1 (0.65) is an artefact of mixing a near-certain failure on
  a few words with a near-zero rate elsewhere (heterogeneity makes the pooled hazard look like it falls), and the dispersion of
  30 across sequences says the same: the stalls follow the text, not the length.
- **The failure is content-driven:** pressing the same key twice needs the finger to lift until the key re-arms; t4 never does
  this for `n` (right index, bottom row), t3 never for `w`. Text without those pairs (random words: 0.04 per 1000) almost never stalls.
- Lesson for any long-horizon test (video, robot motion): before fitting a horizon model, look at what precedes each failure.
  Failures that cluster on content are a skill gap; only failures that grow with position are a horizon.
- Fix: t5 training prompts now include doubled letters (`DOUBLE` in `src/typing_env.py`, ~16% of tokens); re-test t5 in zen mode.

## t5 (full keyboard, doubled-letter prompts), zen, 2026-12-17

Same settings as t4/t3 (`runs/zen_t5_after.sh`): 254,522 words, 50 stalls.
- 49/50 stalls are on the second `s` of a doubled `ss` (kindness 42×, guess 6×, miss 1×); the 42 repeats come from one story passage
  that every story trial reaches. Held-out prose: 80,000 words, 0 stalls.
- `nn`, `rr`, `ww` (the t4/t3 failures) no longer stall.
- Only 1 stall that is not a doubled letter in 254,522 words (rate about 0.004 per 1000 words, i.e. under 1 per 100,000 words with wide uncertainty).
- Conclusion: still no horizon; one doubled-letter gap remains (`ss`, left ring finger).
- Training end (iter 14,309, 6 h): 2036/2036 test chars, 216 wpm, accuracy 0.994; correct finger 0.95.
