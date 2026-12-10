"""Sound of what the simulated hands actually play: note events taken from the keys at physics-step resolution, then a small
additive piano-like synthesizer (no sound fonts or external tools).

KeyLog records, every 2 ms physics substep, when each key reaches "on" (within 0.5 deg of the bottom, RoboPianist's rule) and
when it comes back up, plus the key's angular speed at the moment it went down, which sets the loudness (a faster strike is
louder, as on a real piano). synth() turns the events into a 44.1 kHz WAV.
"""
import wave, numpy as np
import piano_scene as PS

SR = 44100


class KeyLog:
    def __init__(self, env):
        self.env = env; self.on = np.zeros(PS.NUM_KEYS, bool); self.start = {}; self.events = []     # (key, t_on, t_off, speed)
        self.vq = np.array([env.m.joint(f"kj_{k}").dofadr[0] for k in range(PS.NUM_KEYS)]); self.peak = {}

    def __call__(self, *_):
        d = self.env.d; q = d.qpos[self.env.key_q]; t = d.time
        # sounding: starts when a key reaches the bottom zone (RoboPianist's "on"), ends only once it rises back above half its
        # travel (a piano's damper/repetition point), so a key bouncing off its bottom stop is one note, not two
        on = (np.abs(q - self.env.key_max) <= PS.ON_THRESHOLD) | (self.on & (q > 0.5 * self.env.key_max))
        for k in np.flatnonzero(on & ~self.on): self.start[k] = (t, float(np.max([abs(d.qvel[self.vq[k]]), self.peak.get(k, 0.0)])))
        for k in np.flatnonzero(~on & self.on):
            t0, v = self.start.pop(k); self.events.append((int(k), t0, t, v))
        self.on = on
        # remember each key's fastest downward speed on its way down (the speed at the bottom is ~0: it hits the stop)
        v = d.qvel[self.vq]; down = (q > 0.2 * self.env.key_max) & ~on
        for k in np.flatnonzero(down): self.peak[k] = max(self.peak.get(k, 0.0), abs(v[k]))
        for k in np.flatnonzero(q < 0.1 * self.env.key_max): self.peak.pop(k, None)

    def finish(self):
        t = self.env.d.time
        for k, (t0, v) in list(self.start.items()): self.events.append((int(k), t0, t, v))
        self.start = {}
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


def synth(events, seconds, path, slow=1.0, vmax=4.0):
    """events (key, t_on, t_off, speed rad/s) -> WAV at `path`; slow > 1 stretches time (same pitch) for slow-motion clips"""
    n = int((seconds * slow + 0.5) * SR); out = np.zeros(n)
    for k, t0, t1, v in events:
        amp = 0.12 + 0.88 * min(1.0, v / vmax) ** 0.7                     # strike speed -> loudness
        w = note_wave(PS.LOWEST_MIDI + k, max(0.03, (t1 - t0)) * slow, 0.25 * amp)
        i = int(t0 * slow * SR); j = min(n, i + len(w))
        if i < n: out[i:j] += w[:j - i]
    pk = np.max(np.abs(out)) if len(out) else 0
    if pk > 0.98: out *= 0.98 / pk
    with wave.open(path, "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(SR); f.writeframes((out * 32767).astype(np.int16).tobytes())
    return path
