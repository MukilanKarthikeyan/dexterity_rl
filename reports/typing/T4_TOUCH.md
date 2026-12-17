# Typing t4: touch typing (2026-12-17)

Reward t4 (`src/typing_env.py`): t2 + the standard QWERTY finger for every key (a correct key with another finger earns
×0.3; reach counts only the key's own finger) + posture (idle fingers pulled to the relaxed ready pose) + finger-joint speed
penalty. Two arms, 4 h each, 6 workers × 8 envs, same prompts as t3 (passages + words + letter strings, up to 40 words).

| | t3 (before) | t4 fine-tuned from t3 | **t4 from scratch** |
|---|---|---|---|
| 2052-char typing test | — | 254 wpm, 99.8% | **194 wpm, 99.2%** |
| keys typed with the touch-typing finger (training) | 0.31–0.53 | 0.50 (flat for 4 h) | **0.98** |
| posture: mean finger action² (0 relaxed, 1 at limits) | 0.44 | 0.43 | **0.30** |
| fingers seen on "fjdk" | — | L middle, R index only | L index, R index, L middle, R middle (textbook) |

- Fine-tuning t3 never unlearned hunt-and-peck: a re-weighted reward doesn't move an entrenched habit (same as the piano
  warm start). From scratch it learned touch typing from the start and kept it as prompts grew.
- Registered: `checkpoints/typing/typing-t4-touch.pt` (commercial OK: generated + own typing corpus).
- Video: `reports/typing/media/typing_t4_vs_t3_slow4.mp4` (top: fine-tuned t3, bottom: t4 from scratch, 1/4 speed).
- Next for typing v4: Shift + capitals, the digit row (new keys in `typing_scene.py`); continue t4 for speed.
