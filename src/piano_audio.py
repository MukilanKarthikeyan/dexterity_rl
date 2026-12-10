"""Sound of what the simulated hands actually play: note events taken from the keys at physics-step resolution, then a small
additive piano-like synthesizer (no sound fonts or external tools).

KeyLog records, every 2 ms physics substep, when each key reaches "on" (within 0.5 deg of the bottom, RoboPianist's rule) and
when it comes back up, plus the key's angular speed at the moment it went down, which sets the loudness (a faster strike is
louder, as on a real piano). synth() turns the events into a 44.1 kHz WAV.
"""
import os, wave, numpy as np
import piano_scene as PS

SR = 44100


class KeyLogKeys:
    """for the unweighted piano (no hammers): a note starts when a key reaches RoboPianist's bottom zone, ends once it rises
    above half travel; loudness from the key's fastest speed on the way down"""
    def __init__(self, env):
        self.env = env; self.on = np.zeros(PS.NUM_KEYS, bool); self.start = {}; self.events = []; self.peak = {}
        self.vq = np.array([env.m.joint(f"kj_{k}").dofadr[0] for k in range(PS.NUM_KEYS)])

    def __call__(self, *_):
        d = self.env.d; q = d.qpos[self.env.key_q]; t = d.time; km = self.env.key_max
        on = (q >= km - PS.ON_THRESHOLD) | (self.on & (q > 0.5 * km))
        for k in np.flatnonzero(on & ~self.on): self.start[k] = (t, self.peak.get(k, 0.0) / 4.0)    # ~4 rad/s = loudest
        for k in np.flatnonzero(~on & self.on):
            t0, v = self.start.pop(k); self.events.append((int(k), t0, t, v))
        self.on = on; v = np.abs(d.qvel[self.vq])
        for k in np.flatnonzero((q > 0.2 * km) & ~on): self.peak[k] = max(self.peak.get(k, 0.0), v[k])
        for k in np.flatnonzero(q < 0.1 * km): self.peak.pop(k, None)

    def finish(self):
        t = self.env.d.time
        for k, (t0, v) in list(self.start.items()): self.events.append((int(k), t0, t, v))
        self.start = {}
        return sorted(self.events, key=lambda e: e[1])


def make_log(env):
    return KeyLog(env) if getattr(env, "weighted", False) else KeyLogKeys(env)


class KeyLog:
    """note events from the hammer action: a note starts when a key's hammer hits its string (the top of its slide), as loud
    as the hammer was fast, and stops when the key comes back above half its travel (the damper). A key pressed too gently for
    its hammer to reach the string makes no sound, as on a real piano."""
    def __init__(self, env):
        m = env.m; self.env = env; self.events = []; self.sounding = {}                  # key -> (t_on, hammer speed)
        self.hq = np.array([m.joint(f"hj_{k}").qposadr[0] for k in range(PS.NUM_KEYS)])
        self.hv = np.array([m.joint(f"hj_{k}").dofadr[0] for k in range(PS.NUM_KEYS)])
        self.top = np.array([m.jnt_range[m.joint(f"hj_{k}").id][1] for k in range(PS.NUM_KEYS)])
        self.prev_v = np.zeros(PS.NUM_KEYS); self.armed = np.ones(PS.NUM_KEYS, bool)

    def __call__(self, *_):
        d = self.env.d; t = d.time; hq = d.qpos[self.hq]; hv = d.qvel[self.hv]; kq = d.qpos[self.env.key_q]
        hit = self.armed & (hq >= self.top - 0.0003) & (self.prev_v > 0)
        for k in np.flatnonzero(hit):
            if k in self.sounding: t0, v = self.sounding.pop(k); self.events.append((int(k), t0, t, v))      # re-strike
            self.sounding[k] = (t, float(self.prev_v[k])); self.armed[k] = False
        self.armed |= hq < self.top - 0.003                                             # hammer has fallen back: can strike again
        for k in [k for k in self.sounding if kq[k] < 0.5 * self.env.key_max[k]]:       # damper back on the string
            t0, v = self.sounding.pop(k); self.events.append((int(k), t0, t, v))
        self.prev_v = hv.copy()

    def finish(self):
        t = self.env.d.time
        for k, (t0, v) in list(self.sounding.items()): self.events.append((int(k), t0, t, v))
        self.sounding = {}
        return sorted(self.events, key=lambda e: e[1])


def note_wave(midi, dur, amp, sr=SR):
    """additive piano-ish tone: inharmonic partials with frequency-dependent decay, 3 ms attack, 90 ms damper release"""
    f0 = 440.0 * 2 ** ((midi - 69) / 12); rel = 0.09
    n = int((dur + rel) * sr); t = np.arange(n) / sr; y = np.zeros(n)
    B = 0.0004 * (f0 / 261.6) ** 0.5
    for h in range(1, 10):
        f = h * f0 * np.sqrt(1 + B * h * h)
        if f > sr / 2.2: break
        tau = 2.2 * (261.6 / f0) ** 0.55 / h ** 0.7                       # low notes ring longer, upper partials die first
        y += (1.0 / h ** 1.25) * np.exp(-t / tau) * np.sin(2 * np.pi * f * t + 0.3 * h)
    env = np.minimum(1.0, t / 0.003)
    off = t > dur; env[off] *= np.exp(-(t[off] - dur) / (rel / 4))         # damper
    return amp * y * env


def synth(events, seconds, path, slow=1.0, vmax=1.0):
    """events (key, t_on, t_off, hammer speed m/s; ~1 m/s = fortissimo here) -> WAV at `path`; slow > 1 stretches time (same pitch) for slow-motion clips"""
    n = int((seconds * slow + 0.5) * SR); out = np.zeros(n)
    for k, t0, t1, v in events:
        amp = 0.05 + 0.95 * min(1.0, v / vmax) ** 1.3                     # hammer speed -> loudness
        w = note_wave(PS.LOWEST_MIDI + k, max(0.03, (t1 - t0)) * slow, 0.25 * amp)
        i = int(t0 * slow * SR); j = min(n, i + len(w))
        if i < n: out[i:j] += w[:j - i]
    pk = np.max(np.abs(out)) if len(out) else 0
    if pk > 0.98: out *= 0.98 / pk
    with wave.open(path, "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(SR); f.writeframes((out * 32767).astype(np.int16).tobytes())
    return path


FFMPEG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party_dl", "ffmpeg", "ffmpeg")


def mux(video, wav, crf=34):
    """replace `video` with a VP9 + Opus WebM carrying the sound; keeps the silent original if ffmpeg is missing or fails"""
    import subprocess
    if not (os.path.exists(FFMPEG) and os.path.exists(video) and os.path.exists(wav)): return False
    tmp = video[:-5] + ".av.webm"
    r = subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", video, "-i", wav, "-map", "0:v", "-map", "1:a",
                        "-c:v", "libvpx-vp9", "-crf", str(crf), "-b:v", "0", "-row-mt", "1", "-deadline", "realtime", "-cpu-used", "8",
                        "-c:a", "libopus", "-b:a", "96k", "-shortest", tmp], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(tmp): print("mux failed:", r.stderr[-300:], flush=True); return False
    os.replace(tmp, video); return True
