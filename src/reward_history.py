"""Every iteration of the reward design, per task, as data for the results report.

Writes data/reward_history.json:
  {"generated": ..., "tasks": {task: {"title", "units", "terms": {key: label}, "versions": [version, ...]}}}
  version = {"id", "run", "started", "init", "terms": {key: {"formula", "why"}}, "status": {key: "added"|"changed"|"removed"|"same"},
             "changes": [...], "training": [...], "outcome": {...}, "verdict", "source"}

Reward terms are transcribed from the code each run actually trained with:
  chopsticks v1, v2  -> the env.py versions recorded in the session transcript (no .bak was kept for them)
  chopsticks v3      -> runs/teacher_v3_lowlift/env_v3.py.bak
  chopsticks v4, v5  -> runs/teacher_v5/env.py.bak (v5 kept v4's reward and changed only the starting curriculum stage)
  chopsticks v6      -> src/env.py with --drop_pen 60 --slip_pen 2 (runs/chain_v6.sh)
  flick v0           -> first src/flick_env.py; v1, v2 -> current src/flick_env.py + src/flick_ppo.py
Steps, durations and evaluation results are read from the logs and eval files at build time, so the file stays current.
  typing t1         -> src/typing_env.py (REWARD_VERSIONS['t1']); results from the newest render summary in runs/typing_v1/renders/
"""
import os, csv, json, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)


def log_summary(run):
    p = R("runs", run, "train_log.csv")
    if not os.path.exists(p): return None
    rows = list(csv.DictReader(open(p)))
    if not rows: return None
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "", "nan") else None
    last = rows[-1]
    out = dict(iters=int(float(last["iter"])) + 1, steps=int(float(last["steps"])), minutes=round(float(last["time_min"]), 1))
    if "max_lift_cm" in last:
        tail = rows[-50:]; vals = [f(r, "max_lift_cm") for r in tail if f(r, "max_lift_cm") is not None]
        out["train_max_lift_cm_end"] = round(sum(vals) / len(vals), 2) if vals else None
    return out


def chop_eval(d):
    p = R("runs", d, "eval.json")
    if not os.path.exists(p): return None
    e = json.load(open(p))
    return dict(eval=d, episodes=e["episodes"], success=round(e["success"], 3), drop_object=round(e["drop_object"], 3),
                drop_chopstick=round(e["drop_chopstick"], 3), per_object={k: round(v["success"], 3) for k, v in e["per_object"].items()})


def flick_eval(d):
    p = R("runs", d, "games.json")
    if not os.path.exists(p): return None
    r = json.load(open(p))["results"]
    return dict(eval=d, **{k: dict(success=round(v["success"], 3), episodes=v["episodes"]) for k, v in r.items()})


# ------------------------------------------------------------------------------------------------ chopsticks
# h = object height above rest; d = tip-midpoint to object distance; F = tip normal force; a pinch needs both tips > 0.05 N.
C_TERMS = dict(reach="Reach", touch="Touch", normals="Opposing normals", pinch="Pinch", lift="Lift while pinched", airborne="Airborne carry",
               target="At target height", crush="Over-squeeze", hand="Hand touches object", tip_table="Tips on table", shaft_table="Shaft on table",
               pitch="Stick pitch", shove="Shoving the object", seated="Sticks seated in grip", prior="Human video prior", smooth="Smooth actions",
               drop_cs="Chopstick dropped", drop_obj="Object dropped", slip="Object slipping out", success="Success bonus")

V1 = dict(
    reach=("+1.0·(1 − tanh(15·d))", "get the tips to the object"),
    touch=("+0.5 per stick touching", "reward contact"),
    pinch=("+1.5 when both sticks touch (any direction)", "two-stick contact"),
    lift=("+6·clip(h, 0, 6 cm)/6 cm while pinched", "the only lift term; the table may still carry the weight"),
    crush=("−0.3·max(0, F − 4 N)", "don't crush"),
    hand=("−0.5 if the hand touches the object", "use the sticks, not the fingers"),
    tip_table=("−0.002·F(stick–table), any point on the stick", "don't stab the table"),
    seated=("−3·max(0, slip − 8 mm)", "keep the sticks seated in the grip"),
    prior=("−0.003·Mahalanobis²(finger pose, video prior)", "stay near human chopstick poses"),
    smooth=("−0.02·‖aₜ − aₜ₋₁‖²", "smooth actions"),
    drop_cs=("−20, episode ends (a stick slips > 3 cm)", ""),
    drop_obj=("−15, episode ends (object was lifted 2 cm, now unpinched below 1 cm)", ""),
    success=("+50 after 1 s pinched at ≥ 6 cm (table support allowed)", ""))
V2 = dict(V1,
    reach=("+0.5·(1 − tanh(15·d))", "halved: approaching was worth too much next to lifting"),
    touch=("+0.15 per stick touching", "cut from 0.5 so poking pays little"),
    normals=("+0.5·max(0, −cos θ) when both touch", "shape toward the two sticks pushing from opposite sides"),
    pinch=("+1.0, only if contact normals oppose (cos θ < −0.3)", "a sideways two-stick press no longer counts"),
    lift=("+2·clip(h, 0, 6 cm)/6 cm while pinched", "cut from 6: lifting with table help is worth little"),
    airborne=("+2 + 8·clip(h, 0, 6 cm)/6 cm when pinched, table force 0 and h > 3 mm", "the main term: object carried by the sticks alone"),
    tip_table=("−0.05·min(F(stick–table), 10 N)", "stronger, capped"),
    shove=("−0.5·min(|v_obj|, 1 m/s) when not pinched", "stop pushing and rolling the object around"),
    drop_obj=("−15, episode ends (object was airborne above 1 cm, now unpinched below 5 mm)", "drop now defined from a real carry"),
    success=("+50 after 1 s airborne at ≥ 6 cm", "table support no longer counts"))
V3 = dict(V2,
    tip_table=("−0.05·min(F(tip–table), 10 N), contacts within 3 cm of a tip", "tips may touch the table when picking things up"),
    shaft_table=("−0.5 if any shaft touches the table − 0.2·min(F, 10 N)", "the v2 loophole: laying both sticks flat to scoop"),
    pitch=("−2·Σ max(0, 25° − pitch) (rad), per stick", "keep sticks tipped down ≥ 25° like a human grip"))
V4 = dict(V3,
    airborne=("+2 + 8·clip(h, 0, 8 cm)/6 cm when airborne", "keeps paying up to 8 cm, so going past 6 cm is never worse"),
    target=("+3 per step airborne at ≥ the curriculum target (3 → 4 → 5 → 6 cm)", "a reachable intermediate goal"),
    success=("+50 + 16·(steps left in the episode) after 1 s at the target", "v3 loophole: carrying at 2 cm for 8 s earned more than finishing; now ending early pays out the forgone steps"))
V6 = dict(V4,
    drop_obj=("−60, episode ends (object was airborne above 1 cm, now unpinched below 5 mm)", "×4: the v5 final checkpoint dropped objects in 21% of episodes (cubes 44%)"),
    slip=("−2 per step the object was carried last step and is now loose in the air (h > 5 mm)", "penalise the slip itself, not only the landing"))


def pack(d):
    return {k: dict(formula=v[0], why=v[1]) for k, v in d.items()}


chop = [
    dict(id="v1", run="teacher_v1_pinch_hack", started="2026-12-08 11:43", init="random", terms=pack(V1),
         changes=["First reward: reach, touch, any two-stick pinch, lift while pinched, success at 6 cm held 1 s."],
         training=["PPO, 52 envs, all episodes start from the home grip."],
         verdict="Loophole: pinched the object sideways against the table and collected the pinch and lift terms without lifting it."),
    dict(id="v2", run="teacher_v2_flat_sticks", started="2026-12-08 12:57", init="v1 final", terms=pack(V2),
         changes=["A pinch must have opposing contact normals; new shaping term toward opposition.",
                  "New dominant 'airborne' term: pays only when the table no longer supports the object.",
                  "Touch, reach and table-supported lift cut; shoving penalty added; success must be airborne."],
         training=["Reverse curriculum: 35% of episodes start from a recorded pinch state (data/pinch_states.pkl).", "Wrist rotation limits ±0.8 → ±0.5 rad."],
         verdict="Loophole: rolled the wrist and laid both sticks flat on the table to scoop the object."),
    dict(id="v3", run="teacher_v3_lowlift", started="2026-12-08 13:42", init="random", terms=pack(V3),
         changes=["Stick–table contact split: tips allowed, shafts penalised.", "New stick-pitch penalty: both sticks ≥ 25° below horizontal."],
         training=["Pinch-start pool re-harvested with sticks pitched ≥ 15° (data/pinch_states_pitch15.pkl), 30% of episodes."],
         verdict="Pinched and carried objects at about 2 cm for the whole episode: holding low earned more than finishing at 6 cm. 0% success."),
    dict(id="v4", run="teacher_v4", started="2026-12-08 23:53", init="v3 final", terms=pack(V4),
         changes=["Success bonus pays for the steps it forgoes (+16 per remaining step), so finishing early beats loitering.",
                  "+3 per step at the current curriculum target; airborne term keeps paying up to 8 cm."],
         training=["Lift curriculum: success height 3 → 4 → 5 → 6 cm, advancing when training success > 40%.", "Pills sampled at 2× weight.",
                   "Episodes end when the object is launched (speed > 3 m/s, or > 0.4 m away)."],
         verdict="Climbed to the 5 cm stage; 18% success at 6 cm, pills 52%."),
    dict(id="v5", run="teacher_v5", started="2026-12-09 08:40", init="v4 final", terms=pack(V4),
         changes=["No reward change: continued v4 from its 5 cm stage."],
         training=["Lift curriculum starts at 5 cm; reached 6 cm, then widened the object spawn radius 2 → 6 cm."],
         verdict="36% at its best-training checkpoint (171 min), 43% at the end, but the final one dropped objects in 21% of episodes."),
    dict(id="v6", run="teacher_v6", started="2026-12-09 14:19", init="v5 at 171 min (fewer drops)", terms=pack(V6),
         changes=["Object-drop penalty 15 → 60.", "New per-step penalty while a carried object is slipping out."],
         training=["Starts at the 6 cm stage with a 6 cm spawn radius."],
         verdict=None),
]
C_EVAL = dict(v1=None, v2="render_v2", v3="render_v3_final", v4="eval_teacher_v4", v5=["eval_teacher_v5", "eval_teacher_v5_last"],
              v6=["eval_teacher_v6_best", "eval_teacher_v6_last"])

# ------------------------------------------------------------------------------------------------ flick
# One velocity-commanded index flick; the game planners choose v_cmd. Scored once, at clean separation (3 steps without contact).
F_TERMS = dict(find="Find the object", push="Push (carrom foul)", pound="Pounding the surface", smooth="Smooth actions", vel="Velocity match",
               aim="Aim match", dir="Direction", speed="Speed", double="Double hit", hop="Striker hops", timeout="No launch")
FV0 = dict(
    find=("+0.02·(1 − tanh(30·d)) until first touch", "small: just find the object"),
    push=("−0.3 per step in contact beyond 30 ms", "the speed must come from a flick, not a push"),
    pound=("−0.05·min(F(hand–surface), 10 N)", "don't pound the board"),
    smooth=("−0.002·‖aₜ − aₜ₋₁‖²", ""),
    vel=("+10·exp(−(‖v − v_cmd‖/σ)²), σ = 0.1 + 0.1·|v_cmd| m/s", "match the commanded launch velocity"),
    dir=("+2·max(0, cos(v, v_cmd))", "partial credit for direction"),
    speed=("+2·min(|v|/|v_cmd|, 1)", "partial credit for speed"),
    double=("−2 if the object was struck more than once", ""),
    hop=("−2·min(|v_z|, 1) (carrom only)", "the striker must slide, not hop off the board"),
    timeout=("−1 if nothing was launched in 0.6 s", ""))
FV1 = dict(FV0,
    vel=("+10·exp(−(‖v − v_cmd‖/(σ·p))²), p shrinks ×0.7 when hit rate > 50%", "pocketing needs about 1° of aim; σ allowed about 10°"),
    aim=("+4·exp(−(angle error/(8°·p))²)", "a direct aim term"))
FV2 = dict(FV1,
    vel=("+10·exp(−(‖v − v_cmd‖/(σ·p_game))²), separate p per game, down to 0.15", "v1's shared p never tightened: football's hit rate stayed below 50%"),
    aim=("+4·exp(−(angle error/(8°·p_game))²)", "tightens per game too"))
flick = [
    dict(id="v0", run="flick_v0_noprec", started="2026-12-09 09:38", init="random", terms=pack(FV0),
         changes=["First reward: velocity tracking at clean separation, with flick-not-push rules."],
         training=["PPO, 48 envs, carrom and football 50/50, 100 Hz control, wrist limited to slow aiming moves."],
         verdict="Launched about 99% of the time, but with a tolerance of about 10° the aim stayed at about 8° and nothing was pocketed. Stopped after 4 min."),
    dict(id="v1", run="flick_v1", started="2026-12-09 09:44", init="v0", terms=pack(FV1),
         changes=["Precision curriculum: σ scaled by p, ×0.7 each time the hit rate passes 50%.", "New aim term with its own tolerance."],
         training=["One p shared by both games."],
         verdict="Carrom aim reached about 2°, but p never tightened because football stayed below a 50% hit rate."),
    dict(id="v2", run="flick_v2", started="2026-12-09 10:33", init="v1 final", terms=pack(FV2),
         changes=["Separate precision curriculum per game."],
         training=["60% football episodes.", "Football planner switched to the lowest launch angle that clears the bar (25–30° at 3.25–3.5 m/s)."],
         verdict="Carrom tolerance tightened to ×0.15 and median aim to 0.4°; football tolerance ×0.49."),
]
F_EVAL = dict(v0="hist/f_v0_last", v1="hist/f_v1_47min", v2="flick_v2_games")


T_TERMS = dict(reach="Reach the target key", correct="Correct key press", wrong="Wrong key press", held="Holding a wrong key",
               time="Time", finish="Prompt finished", stall="Stalled", smooth="Smooth actions")
TV1 = dict(
    reach=("+0.3·(1 − tanh(d / 2 cm))", "d: nearest fingertip of the hand touch-typing assigns the key (thumbs for space) to the key top"),
    correct=("+5 + 3·max(0, 1 − t / 1 s)", "t: time since the previous correct character, so quicker presses pay more"),
    wrong=("−2 per press of any other key", "extra keystrokes cost, as in a typing test's accuracy"),
    held=("−0.05 per wrong key held down, per step", "fingers resting on keys hard enough to press them"),
    time=("−0.02 per step", "typing speed"),
    finish=("+10, ends the episode", "the whole prompt typed"),
    stall=("ends the episode after 1.5 s without a correct character", "keeps episodes short while the policy is still random"),
    smooth=("−0.01·‖Δa‖²", ""))
typing = [
    dict(id="t1", run="typing_v1", started="2026-12-09 15:56", init="random", terms=pack(TV1),
         changes=["First typing reward: reach shaping per hand, a payment per correct key that grows with speed, wrong-key and held-key penalties."],
         training=["PPO on simulator state, 48 envs, 50 Hz control, two hands on 6-DoF wrists, 52 actions.",
                   "Prompts: random common words and random 2–5 letter strings (30%) separated by spaces; prompt length 1 → 6 tokens, "
                   "advancing when 60% of prompts are completed."], stopped="after 21 min",
         verdict=None),
]
TV2 = dict(TV1,
    correct=("+5 if clean, +2 after a wrong press; + 2·max(0, 1 − t / 0.8 s)", "clean: no wrong key since the previous correct one"),
    wrong=("−6 per press of any other key", "t1's −2 made drumming on several keys profitable"),
    held=("−0.1 per wrong key held down, per step", "doubled"))
typing.append(dict(id="t2", run="typing_v2", started="2026-12-09 16:17", init="t1 at 21 min", terms=pack(TV2),
    changes=["A wrong key now costs more than a correct one earns; the full payment needs a clean character.", "Held-key penalty doubled."],
    training=["Prompts restart at 2 tokens and lengthen only when over 60% are completed and accuracy is above 90%."],
    verdict=None))
typing[0]["verdict"] = ("Loophole: within 20 minutes it completed every 6-token prompt at about 105 words per minute by drumming on "
                        "several keys at once; only 47% of its presses were the right key (\"the\" came out as \"rthew\").")
typing[1]["verdict"] = ("Worked: from the first render on it typed the test prompts with no wrong keys, and on the held-out 2000-character "
                        "typing test it reached about 110 wpm at 99% accuracy although it trained only on two-token prompts. It types with "
                        "two fingers (left middle, right index); some passages stall partway.")
typing[1]["stopped"] = "after about 36 min, for t3"
typing.append(dict(id="t3", run="typing_v3", started="2026-12-09 16:55", init="t2 at 36 min", terms=pack(TV2),
    changes=["Reward unchanged from t2."],
    training=["Prompts: half are runs of 4–40 consecutive words from 25 typing-test passages (about 4,400 characters); the rest random "
              "common words and random 2–5 letter strings (20%).",
              "Prompt length advances above 60% completion and 85% accuracy (was 90%).",
              "Every render also takes the held-out 2000-character typing test (12 passages not used in training)."],
    verdict=None))
T_EVAL = dict(t1="typing_v1", t2="typing_v2", t3="typing_v3")


def typing_eval(run):
    import glob
    S = sorted(glob.glob(R("runs", run, "renders", "it*", "summary.json")))
    fin = R("runs", run, "renders", "final", "summary.json")
    p = fin if os.path.exists(fin) else (S[-1] if S else None)
    if not p: return None
    e = json.load(open(p))
    return dict(eval=os.path.relpath(os.path.dirname(p), R("runs")), iter=e.get("iter"), tokens=e.get("tokens"), complete=e["complete"],
                accuracy=e["accuracy"], correct_chars=e["correct_chars"], total_chars=e["total_chars"], test2000=(
                    {k: e["test2000"][k] for k in ("chars", "correct", "wpm", "accuracy", "passages_completed", "passages")} if e.get("test2000") else None))


P_TERMS = dict(keypress="Key press", fingering="Fingering", energy="Energy")
PV1 = dict(
    keypress=("0.5·mean over goal keys of tol(1 − depression; 0.05, margin 0.5) + 0.5·[no non-goal key down]",
              "RoboPianist's: reward the keys that should sound, and all-or-nothing for silence elsewhere"),
    fingering=("mean over fingers with a note now of tol(fingertip-to-key distance; 1 cm, margin 10 cm)",
               "RoboPianist's: the annotated finger, not just any finger, should be on the key"),
    energy=("−0.005·Σ |actuator force × joint speed|", "RoboPianist's"))
piano = [dict(id="p1", run="piano_v1", started="2026-12-09 21:20", init="random", terms=pack(PV1),
              changes=["First reward: RoboPianist's own (key press + fingering + energy), unchanged."],
              training=["One policy for all music: random two-hand five-finger exercises with fingering, 8 s each; level 0 → 4 adds "
                        "tempo, black keys, chords and position shifts (advance at F1 > 0.7).",
                        "Observation: the next 0.4 s of the piano roll (10 steps × 88 keys) and each finger's next key, as in RoboPianist.",
                        "Scored every 30 min on RoboPianist's 8 pieces (scales, Twinkle, chord progression, Rousseau Twinkle and Nocturne)."],
              verdict="Stopped after about 45 minutes (F1 0.02, still early) to move to the weighted piano: the user wants loudness "
                      "to come from the force the hands put into the keys, learned implicitly.")]
PV2 = dict(PV1, strike=("+1 for each goal note whose hammer hits its string (once per note, up to one step early), "
                        "−0.5 for each strike on a key that should be silent",
                        "On the weighted piano a key pressed too slowly goes down without a sound; this rewards notes that actually sound."))
P_TERMS["strike"] = "Strike"
piano.append(dict(id="p2", run="piano_v2", started="2026-12-09 22:05", init="random", terms=pack(PV2),
                  changes=["Weighted piano: a hidden key tail behind each pivot lifts a 30-40 g hammer (about 45 g of down-weight at "
                           "the finger, close to a real piano). The key bottoms out 2 mm short of the string and the hammer flies the "
                           "rest on its own momentum: a gentle press is silent, a fast one is loud (hammer speed = loudness).",
                           "New strike term (above); the curriculum now advances on sounded-note F1.",
                           "A key counts as down at or past its bottom (RoboPianist's ±0.5° rule read hard presses that overshoot the "
                           "soft stop as up); firmer key stop."],
                  training=["As p1: random two-hand five-finger exercises, levels 0-4, scored on RoboPianist's 8 pieces every 30 min, "
                            "now with sound."],
                  verdict="Stopped at 4.5 h: sounded F1 plateaued at 0.15 on level-0 exercises, 0 notes sounded on the real pieces. "
                          "Doing nothing already earned 235 per piece under RoboPianist's reward (0.5 per step for 'no wrong key'), and "
                          "training returns were 232: the policy had learned to hover. Dynamics are postponed until notes are reliable."))
PV3 = dict(keypress=("mean over goal keys of tol(1 − depression; 0.05, 0.5) − 0.5·[any non-goal key down]",
                     "RoboPianist's without the free 0.5 for silence, which made hovering pay"),
           note=("+2 per goal note whose key reaches the bottom (once per note, one step early allowed), −1 per non-goal key going down",
                 "the discrete per-press bonus that made typing work"),
           fingering=("mean over fingers with a note now or within 0.2 s of tol(fingertip-to-key distance; 1 cm, 10 cm)",
                      "RoboPianist's, plus lookahead so fingers get to the key before it is due"),
           energy=PV1["energy"])
P_TERMS["note"] = "Note"
for nm, run, tr in (("p3", "piano_v3", "Random two-hand five-finger exercises, levels 0-4, as p1."),
                    ("p3-twinkle", "piano_v3_twinkle", "Twinkle (right hand) only, RoboPianist-style: a check that the hands can play a piece at all.")):
    piano.append(dict(id=nm, run=run, started="2026-12-10 02:20", init="random", terms=pack(PV3),
                      changes=["Unweighted keys again: right keys at the right time first; weighted keys and dynamics come after.",
                               "No reward for doing nothing; +2 per note down on time, −1 per wrong key (as typing).",
                               "Fingering looks 0.2 s ahead; ready pose 12 mm lower so a finger bend alone bottoms a key."],
                      training=[tr], verdict=None))
PV4 = dict(keypress=("mean over goal keys of tol(1 − depression; 0.05, 0.5) − 0.2 per non-goal key held down", "typing's per-key held penalty"),
           note=("per goal note down: +3 if clean (no wrong key since the last good note) else +2, +1·max(0, 1 − |lateness|/0.1 s); ×0.4 if "
                 "not pressed by the score's finger; −1 per wrong key going down; keys re-arm above half travel",
                 "typing t2's clean and speed bonuses; the finger condition makes it play with all ten fingers (typing pecked with two)"),
           fingering=("fingers due within 0.2 s: tol(tip-to-key; 1 cm, 10 cm) + 0.3·(1 − tanh(d / 2 cm))", "RoboPianist's + typing's sharper proximity"),
           hover=("idle fingers: 0.1·(1 − tanh(max(0, height above key tops − 1 cm) / 2 cm))", "a pianist's resting hand; keeps fingers ready"),
           smooth=("−0.01·Σ(a − a_prev)²", "typing's; it looked fluid, the piano did not"),
           energy=PV1["energy"])
P_TERMS.update(hover="Hover", smooth="Smoothness")
piano[-2]["verdict"] = ("Learned to play from random exercises alone: mean F1 0.33 on RoboPianist's 8 pieces after 8 h (C major right hand "
                        "0.59), still improving; continued for 8 h more as piano_v3_cont. Jerky motion compared with typing.")
piano[-1]["verdict"] = "Twinkle (right hand) F1 0.77 after 6 h, flat from about 2.5 h: the hands can play a piece."
piano.append(dict(id="p4", run="piano_v4c", started="2026-12-10 12:25 (corpus from 13:20)", init="random", terms=pack(PV4),
                  changes=["Ported from typing: 50 Hz control (was 25), fingers ±1 rad about the ready pose instead of the whole joint range, "
                           "smoothness penalty, sharp proximity reward, clean and on-time note bonuses, per-key held penalty, press "
                           "hysteresis, start-position noise.",
                           "New: idle fingers hover just above the keys; full note bonus only with the score's finger.",
                           "Practice also includes G, A and E major scales with standard fingering (C and D major stay held out for scoring)."],
                  training=["First 22 min: random five-finger exercises (70%) and scales (30%).",
                            "Then continued with real music: 30% excerpts from 2,079 auto-fingered pieces (music21 corpus: Bach chorales, "
                            "piano pieces, quartet reductions, folk tunes; tempo halved at level 0), 20% scales, 50% exercises. Scored "
                            "every 30 min on RoboPianist's 8 pieces and on 4 held-out corpus excerpts."],
                  verdict=None))
P_EVAL = dict(p1="piano_v1", p2="piano_v2", p3="piano_v3", p4="piano_v4c", **{"p3-twinkle": "piano_v3_twinkle"})


def piano_eval(run):
    import glob
    S = sorted(glob.glob(R("runs", run, "renders", "it*", "summary.json")))
    fin = R("runs", run, "renders", "final", "summary.json")
    p = fin if os.path.exists(fin) else (S[-1] if S else None)
    if not p: return None
    e = json.load(open(p))
    return dict(eval=os.path.relpath(os.path.dirname(p), R("runs")), iter=e.get("iter"), level=e.get("level"), mean_f1=e["mean_f1"],
                pieces={k: round(v["f1"], 3) for k, v in e["pieces"].items()})


def status(prev, cur):
    out = {}
    for k in set(prev or {}) | set(cur):
        if k not in cur: out[k] = "removed"
        elif not prev or k not in prev: out[k] = "added" if prev else "same"
        else: out[k] = "same" if prev[k]["formula"] == cur[k]["formula"] else "changed"
    return out


def finish(versions, ev, kind):
    prev = None
    for v in versions:
        v["status"] = status(prev, v["terms"]); prev = v["terms"]
        v["log"] = log_summary(v["run"])
        e = ev.get(v["id"]); es = e if isinstance(e, list) else [e]
        fn = dict(chop=chop_eval, flick=flick_eval, typing=typing_eval, piano=piano_eval)[kind]
        v["outcome"] = [x for x in (fn(d) for d in es if d) if x]
        if v["verdict"] is None and kind == "typing":
            o = v["outcome"]
            v["verdict"] = "Running." if not o else (f"Running; at iteration {o[-1]['iter']} it types {o[-1]['correct_chars']} of the "
                                                    f"{o[-1]['total_chars']} test-prompt characters, accuracy {o[-1]['accuracy']:.0%}.")
        if v["verdict"] is None and kind == "piano":
            o = v["outcome"]
            v["verdict"] = "Running." if not o else f"Running; at iteration {o[-1]['iter']} mean F1 {o[-1]['mean_f1']:.2f} on RoboPianist's pieces."
        if v["verdict"] is None:
            o = v["outcome"]
            v["verdict"] = ("Running." if not o else "; ".join(f"{x['eval'].split('_')[-1]}: {x['success']:.0%} success, {x['drop_object']:.0%} drops" for x in o))
    return versions


def build():
    out = dict(generated=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), tasks=dict(
        chopsticks=dict(title="Chopstick teacher (PPO on simulator state)", per="per control step (25 Hz) unless it ends the episode",
                        terms=C_TERMS, versions=finish(chop, C_EVAL, "chop")),
        flicking=dict(title="Flick skill (carrom and paper football)", per="per control step (100 Hz); the launch is scored once, at separation",
                      terms=F_TERMS, versions=finish(flick, F_EVAL, "flick")),
        typing=dict(title="Two-hand typing (PPO on simulator state)", per="per control step (50 Hz) unless it ends the episode",
                    terms=T_TERMS, versions=finish(typing, T_EVAL, "typing")),
        pianist=dict(title="Robot pianist (PPO on simulator state, RoboPianist's piano)", per="per control step (25 Hz)",
                     terms=P_TERMS, versions=finish(piano, P_EVAL, "piano"))))
    p = R("data/reward_history.json"); json.dump(out, open(p, "w"), indent=1, ensure_ascii=False)
    return p, out


if __name__ == "__main__":
    p, out = build()
    for t, T in out["tasks"].items():
        for v in T["versions"]:
            ch = {k: s for k, s in v["status"].items() if s != "same"}
            print(f"{t:10s} {v['id']}  {len(v['terms'])} terms  changed: {ch}  log: {v['log'] and v['log']['minutes']} min  outcome: {[o.get('success', o) for o in v['outcome']]}")
    print("wrote", p)
