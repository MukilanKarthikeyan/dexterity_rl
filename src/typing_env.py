"""Two-hand typing on a standard keyboard, typing-test style.

Each episode the hands get a prompt of random common words and random letter strings separated by spaces (like a human typing
test) and must press the keys in order.  50 Hz control, 2 ms physics.  The teacher policy sees simulator state: joint angles,
fingertip positions, key depressions and the next three characters' key positions.

Reward versions are kept selectable (self.reward_v) so earlier versions can be re-run and compared; REWARD_VERSIONS documents them.
"""
import os, numpy as np, mujoco
import typing_scene as TS

DT_CTRL, N_SUB = 0.02, 10
CHAR_TIMEOUT = 1.5                 # s allowed per character before the episode ends
LOOKAHEAD = 3
# typing-test vocabulary: common English words of 2-7 letters
WORDS = """the be to of and a in that have it for not on with he as you do at this but his by from they we say her she or an will
my one all would there their what so up out if about who get which go me when make can like time no just him know take people into
year your good some could them see other than then now look only come its over think also back after use two how our work first well
way even new want because any these give day most us is was are been has had were said did made find long down side been call world
school still try last ask need too feel three state never become between high really something another family own leave put old while
mean keep student why let great same big group begin seem country help talk where turn problem every start hand might show part against
place such again few case week company system each right program hear question during play government run small number off always move
night live point believe hold today bring happen next without before large million must home under water room write mother area national
money story young fact month different lot study book eye job word business issue side kind four head far black long both little house
yes since provide service around friend important father sit away until power hour game often yet line political end among ever stand
bad lose however member pay law meet car city almost include continue set later community much name five once white least president learn
real change team minute best several idea kid body information nothing ago lead social understand whether watch together follow parent
stop face anything create public already speak others read level allow add office spend door health person art sure such war history
party within grow result open morning walk reason low win research girl guy early food before moment himself air teacher force offer
enough education across although remember foot second boy maybe toward able age policy everything love process music including consider
appear actually buy probably human wait serve market die send expect sense build stay fall oh nation plan cut college interest death
course someone experience behind reach local kill six remain effect yeah suggest class control raise care perhaps late hard field else
pass former sell major sometimes require along development themselves report role better economic effort decide rate strong possible
heart drug show leader light voice wife whole police mind finally pull return free military price less according decision explain son
hope develop view relationship carry town road drive arm true federal break difference thank receive value international building action
full model join season society tax director position player agree especially record pick wear paper special space ground form support
event official whose matter everyone center couple site project hit base activity star table need court produce eat american teach oil
half situation easy cost industry figure street image itself phone either data cover quite picture clear practice piece land recent
describe product doctor wall patient worker news test movie certain north personal simply third technology catch step baby computer type
attention draw film tree source red nearly organization choose cause hair look point century evidence window difficult listen soon culture
billion chance brother energy period summer realize hundred available plant likely opportunity term short letter condition choice place
single rule daughter administration south husband floor campaign material population well call economy medical hospital church close
thousand risk current fire future wrong involve defense anyone increase security bank myself certainly west sport board seek per subject
officer private rest behavior deal performance fight throw top quickly past goal second bed order author fill represent focus foreign drop
plan blood upon agency push nature color store reduce sound note fine before near movement page enter share than common poor other natural
race concern series significant similar hot language each usually response dead rise animal factor decade article shoot east save seven
artist away scene stock career despite central eight thus treatment beyond happy exactly protect approach lie size dog fund serious occur
media ready sign thought list individual simple quality pressure accept answer resource identify left meeting determine prepare disease
whatever success argue cup particularly amount ability staff recognize indicate character growth loss degree wonder attack herself region
television box training pretty trade deal election everybody physical lay general feeling standard bill message fail outside arrive analysis
benefit name sex forward lawyer present section environmental glass answer skill sister professor operation financial crime stage ok compare
authority miss design sort one act ten knowledge gun station blue state strategy little clearly discuss indeed force truth song example
democratic check environment leg dark public various rather laugh guess executive set study prove hang entire rock design enough forget
since claim note remove manager help close sound enjoy network legal religious cold form final main science green memory card above seat
cell establish nice trial expert that spring firm democrat radio visit management care avoid imagine tonight huge ball no close finish
yourself talk theory impact respond statement maintain charge popular traditional onto reveal direction weapon employee cultural contain
peace head control base pain apply play measure wide shake fly interview manage chair fish particular camera structure politics perform bit
weight suddenly discover candidate top production treat trip evening affect inside conference unit best style adult worry range mention
rather far deep front edge individual specific writer trouble necessary throughout challenge fear shoulder institution middle sea dream bar
beautiful property instead improve stuff""".split()
WORDS = sorted({w for w in WORDS if w.isalpha() and 2 <= len(w) <= 7})
# typing-test passages (lowercase letters and spaces only): train set for prompts, a separate held-out set for the 2000-character test
_D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
PASSAGES = [l.split() for l in open(os.path.join(_D, "typing_corpus_train.txt")).read().splitlines() if l.strip()]
TEST_TEXT = " ".join(open(os.path.join(_D, "typing_corpus_test.txt")).read().split())
LETTERS = "abcdefghijklmnopqrstuvwxyz"
# words with a doubled letter: the same key twice in a row needs the finger to lift until the key re-arms. The zen-mode test
# (src/typing_horizon.py) found t4 stalls on "nn" every time and t3 on "ww"; t5 prompts mix these in (and random doubled pairs)
DOUBLE = """running beginning planning dinner funny sunny tunnel channel unnamed spinning winner banner manner inner penny bunny
tennis annual connect cannot million summer happy apple letter coffee little better butter pass kiss cross address bottle middle
puzzle follow borrow worry hurry carry sorry cool book food door floor three green sheep egg add odd jazz buzz tomorrow
pepper copper shopping stopped dropped hopping glowworm powwow sweet llama dull shell grass mess fizz waffle offer suggest
""".split()
# focused drills for one doubled letter (--focus in typing_ppo.py): the t5 zen test still stalled on "ss" (kindness, guess)
FOCUS = {"s": """kindness guess miss class boss less glass pass lesson mission missing passage assist essay message possible session
dessert address process success discuss business happiness sadness goodness darkness illness fussy messy bossy grassy classic
passenger assume pressure dismiss mississippi assess possess blessing crossing kissing tossing lasso tassel vessel fossil""".split()}
# "repeat" drill (t5-rep): every repeated key and same-finger pair at once. The t5-ss zen test moved the stall from "ss"
# to "ee" and "jh". Doubled-letter words for every letter that has them (no word from a zen stall context: seemed, teenage)
DOUBLE_WORDS = """free tree agree three keep sleep feet green deep week need speed queen street wheel coffee career between degree
needle freedom bee see fee breeze cheese sheep steel sweet glee
book look good food room moon cool pool school soon door floor wood tool foot blood boot noon spoon goose
ball call fall hall tall well tell sell bell fill hill kill will still small allow follow yellow hello really dollar
little letter better matter butter bottle attack attend pretty settle cotton button kitten mitten
apple happy happen pepper paper supper copper upper hippo slipper zipper shopping stopped dropped
carry sorry worry hurry marry error mirror arrow borrow narrow terror errand
dinner winner manner banner tunnel funnel annual cannon tennis penny sunny funny bunny connect
summer hammer common comment commit immune swimming dimmer slimmer mummy
coffee office effort offer staff stuff cliff sniff traffic muffin giraffe
egg bigger digger jogger foggy soggy luggage nugget trigger
add odd address ladder middle riddle sudden paddle hidden puddle
accept accent access account occur success soccer raccoon tobacco
jazz pizza fizz buzz dizzy puzzle fuzzy drizzle sizzle
rabbit hobby bubble ribbon cabbage lobby robber
powwow glowworm bowwow awkward
vacuum muumuu skiing bookkeeper""".split()
SAME_FINGER = {}                        # (side, finger) -> keys that finger types (TOUCH_FULL below)
REPEAT_SYMBOL = list("`1234567890-=[];',./")
# standard QWERTY touch typing: the finger each key belongs to, (side, fingertip index in TS.FINGER_TIPS: 0 thumb .. 4 pinky)
TOUCH = {**{c: ("l", 4) for c in "qaz"}, **{c: ("l", 3) for c in "wsx"}, **{c: ("l", 2) for c in "edc"}, **{c: ("l", 1) for c in "rfvtgb"},
         **{c: ("r", 1) for c in "yhnujm"}, **{c: ("r", 2) for c in "ik"}, **{c: ("r", 3) for c in "ol"}, **{c: ("r", 4) for c in "p"}}
# t5, full keyboard: number row, punctuation and Shift (standard touch typing; Shift with the pinky of the hand NOT typing the key)
TOUCH_FULL = {**TOUCH, **{c: ("l", 4) for c in ["`", "1", "LS"]}, "2": ("l", 3), "3": ("l", 2), "4": ("l", 1), "5": ("l", 1),
              "6": ("r", 1), "7": ("r", 1), "8": ("r", 2), ",": ("r", 2), "9": ("r", 3), ".": ("r", 3),
              **{c: ("r", 4) for c in ["0", "-", "=", "[", "]", ";", "'", "/", "RS"]}}
for _k, _f in TOUCH_FULL.items():
    if len(_k) == 1: SAME_FINGER.setdefault(_f, []).append(_k)


def repeat_token(R):
    """One drill token for the "repeat" focus: a doubled-letter word, a random letter string with a doubled key, a
    same-finger pair (two keys under one finger, e.g. jh, ed, ki), or a doubled digit / a key and its own shifted symbol."""
    u = R.random(); L = list(LETTERS)
    if u < 0.40: return str(R.choice(DOUBLE_WORDS))
    if u < 0.60:
        c = R.choice(L); return f"{R.choice(L)}{c}{c}{R.choice(L)}"
    if u < 0.85:
        keys = [k for k in SAME_FINGER[list(SAME_FINGER)[R.integers(len(SAME_FINGER))]] if k.isalpha()] or ["j", "h"]
        if len(keys) < 2: keys = ["j", "h"]
        a, b = R.choice(keys, 2, replace=False)
        return [f"{a}{b}", f"{R.choice(L)}{a}{b}{R.choice(L)}", f"{a}{b}{a}", f"{a}{b}{b}{a}"][R.integers(4)]
    k = str(R.choice(REPEAT_SYMBOL)); up = {v: c for c, v in TS.SHIFT.items()}.get(k, k)
    d = str(R.integers(10))
    return [f"{d}{d}", f"{R.integers(1, 10)}{d}{d}-{R.integers(1000, 9999)}", f"{d}{d}%", f"{k}{up}", f"${d}{d}.{R.integers(10, 99)}"][R.integers(5)]

REWARD_VERSIONS = {
    "t1": dict(
        summary="Dense reach shaping toward the target key with the hand touch-typing assigns it, a payment per correct key press "
                "that grows when the press is quick, penalties for wrong presses and for holding down keys that are not the target.",
        terms=[("Reach", "+0.3·(1 − tanh(d / 2 cm)) per step", "d: nearest fingertip of the assigned hand (thumbs for space) to the target key top"),
               ("Correct press", "+5 + 3·max(0, 1 − t/1 s)", "t: time since the previous correct character; quicker presses pay more"),
               ("Wrong press", "−2 per press of any other key", "extra keystrokes cost, as in a typing test's accuracy"),
               ("Holding a wrong key", "−0.05 per key per step", "fingers resting on keys hard enough to press them"),
               ("Time", "−0.02 per step", "typing speed"),
               ("Prompt finished", "+10", "end of the prompt"),
               ("Stalled", "episode ends after 1.5 s without a correct character", ""),
               ("Smoothness", "−0.01·|Δa|²", "")]),
    "t2": dict(
        summary="t1 let the policy drum on several keys at once: 105 wpm but under half its presses right. t2 makes a wrong key cost "
                "more than a correct one earns and pays the full amount only for a clean character (no wrong key since the last correct one).",
        terms=[("Correct press", "+5 if clean, +2 after a wrong press; + 2·max(0, 1 − t/0.8 s)", "t: time since the previous correct character"),
               ("Wrong press", "−6 per press of any other key", "mashing (one wrong key per correct one) now loses reward"),
               ("Holding a wrong key", "−0.1 per key per step", "doubled")]),
    "t4": dict(
        summary="Touch typing. t1-t3 learned hunt-and-peck (a few fingers do everything, idle fingers at odd tendon angles). t4 is t2 "
                "plus the standard QWERTY finger for every key (home row ASDF / JKL), and a posture term that keeps idle fingers relaxed.",
        terms=[("Reach", "+0.3·(1 − tanh(d / 2 cm))", "d: the key's own finger (either thumb for space) to the target key top"),
               ("Correct press", "t2's bonus, ×0.3 if the key was pressed by a finger other than its touch-typing finger", "finger = tip nearest the key at the press"),
               ("Posture", "−0.3·mean(a²) over idle fingers − 0.05·mean(a²) over the key's finger", "a = finger action, 0 at the relaxed ready pose"),
               ("Joint speed", "−0.0005·mean(finger joint velocity²)", "smooth, tendon-friendly motion")]),
    "t5": dict(
        summary="t4 on a full keyboard: number row, punctuation and both Shift keys; capitals and shifted symbols are chords (the "
                "opposite hand's pinky holds Shift while the key's own finger presses). Prompts mix words, capitals, numbers, prices, "
                "times and punctuation.",
        terms=[("Reach", "t4's reach to the base key; for a shifted character half of it is the opposite pinky reaching Shift, "
                         "+0.05 per step while the right Shift is held", ""),
               ("Correct press", "t4's; the character counts only with Shift down if it needs Shift and up if not; ×0.3 unless "
                                 "both the key's finger and the opposite-hand Shift were used", "")]),
}


class TypingEnv:
    def __init__(self, seed=0, render=False, reward_v="t1"):
        self.rng = np.random.default_rng(seed); self.on_sub = None; self.on_press = None
        self.full = reward_v == "t5"                                   # full keyboard with Shift (typing_scene.KEY_ORDER_FULL)
        self.KO, self.KP = (TS.KEY_ORDER_FULL, TS.KEYS_FULL) if self.full else (TS.KEY_ORDER, TS.KEYS)
        self.touch = TOUCH_FULL if self.full else TOUCH
        self.m = TS.build(cams=render, full=self.full).compile(); self.d = mujoco.MjData(self.m); m = self.m
        self.reward_v = reward_v
        self.n_tokens = 1                      # curriculum: tokens per prompt, raised by the trainer
        self.p_letters = 0.3                   # share of tokens that are random letter strings instead of words
        self.p_passage = 0.0                   # share of prompts that are a run of words from a typing-test passage
        self.focus, self.p_focus = "", 0.0     # doubled-letter drill: share of tokens swapped for a FOCUS[focus] word or a random "xssx"
        self.sides = "lr"
        self.fing_a = {s: [m.actuator(f"{s}_{f}J{k}").id for f in ("TH", "FF", "MF", "RF", "LF") for k in range(4)] for s in "lr"}
        self.wrist_a = {s: [m.actuator(f"a_{s}_{j}").id for j in ("wx", "wy", "wz", "wr1", "wr2", "wr3")] for s in "lr"}
        self.act_ids = np.array(self.fing_a["l"] + self.wrist_a["l"] + self.fing_a["r"] + self.wrist_a["r"])
        self.act_dim = len(self.act_ids)
        c0 = np.zeros(m.nu)
        for s in "lr":
            for i, f in enumerate(("TH", "FF", "MF", "RF", "LF")):
                for k in range(4):
                    a = m.actuator(f"{s}_{f}J{k}").id
                    c0[a] = TS.READY_THUMB[s][k] if f == "TH" else TS.READY.get(f"J{k}", 0.0)
        self.c0 = c0; cr = m.actuator_ctrlrange
        # action scale: fingers ±0.7 rad about the ready pose; wrist slides ±their range, rotations ±0.35 rad
        sc = np.zeros(m.nu)
        for s in "lr":
            sc[self.fing_a[s]] = 0.7
            for j, a in zip(("wx", "wy", "wz", "wr1", "wr2", "wr3"), self.wrist_a[s]):
                sc[a] = m.jnt_range[m.joint(f"{s}_{j}").id][1] * (1.0 if j[1] in "xyz" else 0.7)
        self.sc = sc
        lim = m.actuator_ctrllimited.astype(bool)          # the wrist actuators have no ctrlrange: leave them unclipped
        self.lo, self.hi = np.where(lim, cr[:, 0], -np.inf), np.where(lim, cr[:, 1], np.inf)
        self.key_j = np.array([m.joint(f"kj_{TS.kname(c)}").qposadr[0] for c in self.KO])
        self.key_site = np.array([m.site(f"ks_{TS.kname(c)}").id for c in self.KO])
        self.tip = {s: np.array([m.site(f"{s}_{t}").id for t in TS.FINGER_TIPS]) for s in "lr"}
        self.hq = np.array([m.jnt_qposadr[j] for j in range(m.njnt) if m.joint(j).name.startswith(("l_", "r_"))])
        self.hv = np.array([m.jnt_dofadr[j] for j in range(m.njnt) if m.joint(j).name.startswith(("l_", "r_"))])
        self.kidx = {c: i for i, c in enumerate(self.KO)}
        self.shift_i = [self.kidx["LS"], self.kidx["RS"]] if self.full else []
        self.tips10 = np.concatenate([self.tip["l"], self.tip["r"]])           # 0-4 left thumb..pinky, 5-9 right
        self.fing_dof = np.array([m.jnt_dofadr[m.actuator_trnid[a_, 0]] for s_ in "lr" for a_ in self.fing_a[s_]])
        self.base_g = m.geom("kb_base").id
        self.hand_bodies = np.array([m.body(i).name.startswith(("l_", "r_")) for i in range(m.nbody)])
        self.reset(); self.obs_dim = len(self.obs())

    # ---------- prompts ----------
    def make_prompt(self):
        p = self._make_prompt()
        if not (self.focus and self.p_focus): return p
        R, c = self.rng, self.focus
        def drill(t):
            if R.random() >= self.p_focus: return t
            if not t: return t
            if c == "repeat":
                w = repeat_token(R)
                while not self.full and not w.isalpha(): w = repeat_token(R)
            else: w = str(R.choice(FOCUS[c])) if R.random() < 0.7 else f"{R.choice(list(LETTERS))}{c}{c}{R.choice(list(LETTERS))}"
            if not w[:1].isalpha(): return w + (t[-1] if t[-1] in ",.;:!?" else "")
            if t[:1].isupper(): w = w.capitalize()
            return w + (t[-1] if t[-1] in ",.;:!?" else "")
        return " ".join(drill(t) for t in p.split(" "))

    def _make_prompt(self):
        if self.full: return self.make_prompt_full()
        if self.p_passage and self.rng.random() < self.p_passage:       # consecutive words from a passage, wrapping into the next
            P = PASSAGES[self.rng.integers(len(PASSAGES))]; w = [x for q in PASSAGES for x in q]
            i = sum(len(q) for q in PASSAGES[:PASSAGES.index(P)]) + self.rng.integers(len(P))
            return " ".join((w * 2)[i:i + self.n_tokens])
        toks = []
        for _ in range(self.n_tokens):
            if self.rng.random() < self.p_letters: toks.append("".join(self.rng.choice(list(LETTERS), self.rng.integers(2, 6))))
            else: toks.append(str(self.rng.choice(WORDS)))
        return " ".join(toks)

    def make_prompt_full(self):
        """words, capitals, numbers, prices, times and punctuation (t5); passages get sentence case, commas and a full stop"""
        R = self.rng
        if self.p_passage and R.random() < self.p_passage:
            w = [x for q in PASSAGES for x in q]; i = int(R.integers(len(w))); toks = (w * 2)[i:i + self.n_tokens]
            toks = [t + "," if R.random() < 0.08 else t for t in toks]; toks[0] = toks[0].capitalize()
            for j in range(1, len(toks)):
                if toks[j - 1][-1] in ".!?": toks[j] = toks[j].capitalize()
                elif R.random() < 0.06: toks[j - 1] += str(R.choice(list(".;:!?")))
            if toks[-1][-1] not in ".!?,;:": toks[-1] += "."
            return " ".join(toks)
        out = []
        for _ in range(self.n_tokens):
            u = R.random(); w = str(R.choice(WORDS))
            if u < 0.40: t = w
            elif u < 0.55: t = w.capitalize()
            elif u < 0.58: t = w.upper()[:4]
            elif u < 0.62: t = "".join(R.choice(list(LETTERS), R.integers(2, 6)))
            elif u < 0.65:                                            # doubled letters (see DOUBLE): a word, or a random pair
                t = str(R.choice(DOUBLE)) if R.random() < 0.6 else (lambda c: f"{R.choice(list(LETTERS))}{c}{c}{R.choice(list(LETTERS))}")(R.choice(list(LETTERS)))
            elif u < 0.80:
                k = R.integers(8)
                t = [str(R.integers(0, 10000)), f"{R.integers(1900, 2100)}", f"{R.integers(1, 13)}:{R.integers(0, 60):02d}",
                     f"${R.integers(1, 1000)}.{R.integers(0, 100):02d}", f"{R.integers(1, 100)}%", f"{R.integers(200, 1000)}-{R.integers(0, 10000):04d}",
                     f"{R.integers(1, 10)}/{R.integers(2, 13)}", f"#{R.integers(1, 100)}"][k]
            elif u < 0.88:
                a_, b_ = [("(", ")"), ('"', '"'), ("'", "'"), ("[", "]"), ("{", "}"), ("<", ">")][R.integers(6)]; t = a_ + w + b_
            elif u < 0.93:
                t = [f"{w}@{R.choice(WORDS)}", f"{w}_{R.choice(WORDS)}", f"{w}-{R.choice(WORDS)}", f"x^{R.integers(2, 10)}",
                     f"a+b={R.integers(0, 100)}", f"{R.integers(2, 10)}*{R.integers(2, 10)}", f"~/{w}", f"`{w}`", f"{w}&{R.choice(WORDS)}"][R.integers(9)]
            else: t = str(R.choice(DOUBLE))
            if R.random() < 0.2 and t[-1].isalnum(): t += str(R.choice(list(",.;:!?")))
            out.append(t)
        return " ".join(out)

    def base(self, c):
        """character -> (key, needs Shift)"""
        if self.full and c in TS.SHIFT: return TS.SHIFT[c], True
        return c, False

    def reset(self, prompt=None):
        m, d = self.m, self.d; mujoco.mj_resetData(m, d)
        for s in "lr":
            for j in ("wx", "wy", "wz"): d.qpos[m.joint(f"{s}_{j}").qposadr[0]] = self.rng.normal(0, 0.004)
        d.ctrl[:] = self.c0
        for a in range(m.nu):   # start joints at their ready targets
            j = m.actuator_trnid[a, 0]; d.qpos[m.jnt_qposadr[j]] = np.clip(self.c0[a], *m.jnt_range[j]) if m.jnt_limited[j] else self.c0[a]
        for s in "lr":
            for j, a in zip(("wx", "wy", "wz", "wr1", "wr2", "wr3"), self.wrist_a[s]): d.ctrl[a] = d.qpos[m.joint(f"{s}_{j}").qposadr[0]]
        mujoco.mj_forward(m, d)
        self.prompt = prompt if prompt is not None else self.make_prompt()
        self.pos = 0; self.t = 0; self.t_last = 0; self.down = np.zeros(len(self.KO), bool)
        self.prev_a = np.zeros(self.act_dim); self.typed = []; self.n_press = 0; self.n_wrong = 0; self.clean = True
        self.ep = dict(ret=0.0, posture=0.0); self.done = False; self.n_finger_ok = 0
        return self.obs()

    # ---------- dynamics ----------
    def depress(self): return -self.d.qpos[self.key_j]

    def step(self, a):
        a = np.clip(a, -1, 1); d = self.d
        tgt = self.c0.copy(); tgt[self.act_ids] = self.c0[self.act_ids] + self.sc[self.act_ids] * a
        d.ctrl[:] = np.clip(tgt, self.lo, self.hi)
        presses = []; self.press_who = []; self.press_shift = []
        for k in range(N_SUB):
            mujoco.mj_step(self.m, d)
            if self.on_sub: self.on_sub(k)          # renderer hook (slow-motion video)
            q = self.depress()
            new = (~self.down) & (q > TS.PRESS_AT)
            held = self.down | new
            for i in np.flatnonzero(new):
                key = self.KO[i]
                if key in ("LS", "RS"): continue                     # a modifier types nothing by itself
                sh = [s_ for s_, j in zip(("LS", "RS"), self.shift_i) if held[j]]
                presses.append(TS.UNSHIFT.get(key, key) if sh else key); self.press_shift.append(sh)
                self.press_who.append(int(np.argmin(np.linalg.norm(self.d.site_xpos[self.tips10] - self.d.site_xpos[self.key_site[i]], axis=1))))
                if self.on_press: self.on_press(key)      # renderer hook: which finger is on the key right now
            self.down = (self.down | new) & ~(q < TS.RELEASE_AT)
        self.t += 1
        unstable = not np.isfinite(d.qpos).all()
        r, done = self.reward(a, presses)
        if unstable: r, done = -5.0, True
        self.prev_a = a; self.ep["ret"] += r
        info = None
        if done:
            T = self.t * DT_CTRL; n_ok = self.pos
            info = dict(ret=self.ep["ret"], complete=float(self.pos >= len(self.prompt)), chars=len(self.prompt), correct=n_ok,
                        frac=n_ok / len(self.prompt), presses=self.n_press, wrong=self.n_wrong,
                        accuracy=(n_ok / self.n_press) if self.n_press else 0.0, cpm=60 * n_ok / max(T, 1e-6), wpm=12 * n_ok / max(T, 1e-6),
                        tokens=self.n_tokens, unstable=float(unstable), typed="".join(self.typed),
                        finger_ok=self.n_finger_ok / max(n_ok, 1), posture=self.ep["posture"] / max(self.t, 1))
        return self.obs(safe=unstable), r, done, info

    def reward(self, a, presses):
        d = self.d; r = 0.0; done = False
        c = self.prompt[self.pos]
        t4 = self.reward_v in ("t4", "t5"); t2 = self.reward_v == "t2" or t4
        for k, who, sh in zip(presses, self.press_who, self.press_shift):
            self.n_press += 1; self.typed.append(k)
            if self.pos < len(self.prompt) and k == self.prompt[self.pos]:
                dt = (self.t - self.t_last) * DT_CTRL
                if t2: b = (5.0 if self.clean else 2.0) + 2.0 * max(0.0, 1.0 - dt / 0.8)
                if t2 and self.finger_ok(k, who, sh): self.n_finger_ok += 1
                elif t4: b *= 0.3                                     # right key, wrong finger
                if t2: r += b
                else: r += 5.0 + 3.0 * max(0.0, 1.0 - dt / 1.0)
                self.pos += 1; self.t_last = self.t; self.clean = True
            else:
                r -= 6.0 if t2 else 2.0; self.n_wrong += 1; self.clean = False
        if self.pos >= len(self.prompt): return r + 10.0, True
        c, need = self.base(self.prompt[self.pos]); kp = d.site_xpos[self.key_site[self.kidx[c]]]
        if c == " ": tips = d.site_xpos[self.tip["l"][:1].tolist() + self.tip["r"][:1].tolist()]
        elif t4: s_, f_ = self.touch[c]; tips = d.site_xpos[self.tip[s_][f_:f_ + 1]]        # only the key's own finger counts
        else: tips = d.site_xpos[self.tip["l" if c in TS.LEFT_KEYS else "r"]]
        dist = np.min(np.linalg.norm(tips - kp, axis=1))
        held = self.down.copy(); held[self.kidx[c]] = False
        if need:                                                        # chord: the other hand's pinky on Shift
            sk = "RS" if self.touch[c][0] == "l" else "LS"; ps = "r" if sk == "RS" else "l"
            ds = np.linalg.norm(d.site_xpos[self.tip[ps][4]] - d.site_xpos[self.key_site[self.kidx[sk]]])
            r += 0.15 * (1 - np.tanh(dist / 0.02)) + 0.15 * (1 - np.tanh(ds / 0.02)) + 0.05 * float(self.down[self.kidx[sk]])
            held[self.kidx[sk]] = False
        else: r += 0.3 * (1 - np.tanh(dist / 0.02))
        r -= (0.1 if t2 else 0.05) * held.sum()
        r -= 0.02
        r -= 0.01 * float(np.sum((a - self.prev_a) ** 2))
        if t4:                                                          # relaxed idle fingers, smooth finger joints
            fa = np.stack([a[4 * j:4 * j + 4] if j < 5 else a[26 + 4 * (j - 5):30 + 4 * (j - 5)] for j in range(10)])
            dev = np.mean(fa ** 2, axis=1); busy = np.zeros(10, bool)
            if c == " ": busy[[0, 5]] = True
            else: s_, f_ = self.touch[c]; busy[(0 if s_ == "l" else 5) + f_] = True
            if need: busy[9 if self.touch[c][0] == "l" else 4] = True          # the Shift pinky is working too
            r -= 0.3 * float(np.mean(dev[~busy])) + 0.05 * float(np.mean(dev[busy])) + 0.0005 * float(np.mean(d.qvel[self.fing_dof] ** 2))
            self.ep["posture"] += float(np.mean(dev))
        if (self.t - self.t_last) * DT_CTRL > CHAR_TIMEOUT: done = True
        return r, done

    def finger_ok(self, k, who, sh=()):
        """who: 0-4 left thumb..pinky, 5-9 right; space accepts either thumb. A shifted character also needs the Shift of the
        other hand (and only that one)"""
        k, need = self.base(k)
        if k == " ": return who in (0, 5)
        s_, f_ = self.touch[k]; ok = who == (0 if s_ == "l" else 5) + f_
        if need: ok = ok and list(sh) == ["RS" if s_ == "l" else "LS"]
        return ok

    # ---------- observations ----------
    def obs(self, safe=False):
        d = self.d
        if safe: return np.zeros(self.obs_dim if hasattr(self, "obs_dim") else 1)
        origin = np.array([TS.SPACE_X, 0.0, TS.KB_Z])
        tips = np.concatenate([d.site_xpos[self.tip[s]] for s in "lr"]) - origin          # 10 x 3
        nxt = []
        for k in range(LOOKAHEAD):
            i = self.pos + k
            if i < len(self.prompt):
                c, need = self.base(self.prompt[i]); x, y = self.KP[c]
                nxt += [x - origin[0], y, float(c == " "), float(self.touch.get(c, ("r", 0))[0] == "l") if self.full else float(c in TS.LEFT_KEYS), 1.0]
                if self.full: nxt.append(float(need))
            else: nxt += [0, 0, 0, 0, 0] + ([0] if self.full else [])
        c, _ = self.base(self.prompt[min(self.pos, len(self.prompt) - 1)]); kp = d.site_xpos[self.key_site[self.kidx[c]]]
        rel = (d.site_xpos[np.concatenate([self.tip["l"], self.tip["r"]])] - kp)                # fingertips -> target key
        return np.concatenate([d.qpos[self.hq], 0.1 * d.qvel[self.hv], tips.flatten() * 10, rel.flatten() * 10,
                               self.depress() / TS.TRAVEL, self.down.astype(float), np.array(nxt),
                               [min(2.0, (self.t - self.t_last) * DT_CTRL)], self.prev_a]).astype(np.float32)

    def render_frame(self, r, cams=("cam_top", "cam_front")):
        ims = []
        for cam in cams: r.update_scene(self.d, camera=cam); ims.append(r.render())
        return ims
