"""Live typing: you type on your keyboard, the simulated hands type the same text in real time.

  python src/live_typing.py                         # web page at http://127.0.0.1:8791  (type into the page)
  python src/live_typing.py --host 0.0.0.0          # reachable from other machines on the network
  python src/live_typing.py --window                # native window instead (needs a desktop session)
  ssh -L 8791:127.0.0.1:8791 <this machine>         # or: run here, open http://127.0.0.1:8791 on your own computer

Letters and space are typed (capitals become lowercase); Backspace removes a character the hands have not typed yet;
Esc resets the hands. The sim runs at 50 Hz real time (policy + physics ~4 ms, 2x2 render ~3 ms per 20 ms step).
"""
import os, sys, time, json, threading, argparse, numpy as np, cv2, torch, mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MUJOCO_GL", "egl")
import typing_env as TE, typing_render as TR
from flick_games import load_policy

STUCK_S = 3.0          # skip a character the hands cannot get in this long, so the stream never freezes
ALLOWED = set("abcdefghijklmnopqrstuvwxyz ")
LIFT = [22, 48]        # action indices of the left / right wrist height (z slide, +1 = +6 cm)


class LiveEnv(TE.TypingEnv):
    """TypingEnv whose prompt grows as the user types; it never ends, and waits at the ready pose when caught up"""
    def reward(self, a, presses):
        if self.pos >= len(self.prompt):                     # nothing to type: any press is a stray one
            for k in presses: self.n_press += 1; self.typed.append(k); self.n_wrong += 1
            return 0.0, False
        r, _ = super().reward(a, presses)
        return r, False

    def obs(self, safe=False):
        if not self.prompt: return getattr(self, "_last_obs", None)
        o = super().obs(safe); self._last_obs = o; return o


class Live:
    def __init__(self, ckpt, slow_frames=2):
        torch.set_num_threads(2)
        self.pol = load_policy(ckpt, torch.device("cpu")); ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.env = LiveEnv(seed=0, render=True, reward_v=ck.get("reward_v", "t2")); self.env.reset(prompt="")
        self.r = mujoco.Renderer(self.env.m, TR.H, TR.W)
        self.opt = mujoco.MjvOption(); self.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 1
        self.lock = threading.Lock(); self.jpg = None; self.frame = None; self.every = slow_frames
        self.stats = dict(step_ms=0.0, render_ms=0.0); self.skipped = 0; self.a = np.zeros(self.env.act_dim); self.quit = False
        self.ckpt = os.path.basename(ckpt)

    # ---- input ----
    def key(self, k):
        e = self.env
        with self.lock:
            if k == "Backspace":
                if len(e.prompt) > e.pos: e.prompt = e.prompt[:-1]
            elif k == "Escape":
                e.reset(prompt=""); self.a[:] = 0; self.skipped = 0
            else:
                c = k.lower() if len(k) == 1 else ""
                if c in ALLOWED and c:
                    if e.pos >= len(e.prompt): e.t_last = e.t       # caught up until now: restart the per-character clock
                    e.prompt += c

    # ---- sim ----
    def step(self):
        e = self.env; t0 = time.perf_counter()
        with self.lock:
            if e.pos < len(e.prompt):
                if (e.t - e.t_last) * TE.DT_CTRL > STUCK_S: e.pos += 1; e.t_last = e.t; self.skipped += 1
            if e.pos < len(e.prompt):
                with torch.no_grad():
                    self.a = self.pol.act_mean(torch.tensor(e.obs(), dtype=torch.float32)[None])[0].clamp(-1, 1).numpy()
            else:                                            # caught up: ease back to the ready pose, wrists lifted 3 cm off the keys
                self.a = 0.85 * self.a; self.a[LIFT] = 0.85 * self.a[LIFT] + 0.15 * 0.5
            e.on_sub = lambda k: (TR.track_touch(e), TR.glow(e, TR.contacts(e), 0.15))
            e.on_press = None; e.step(self.a); e.on_sub = None
        self.stats["step_ms"] = 0.9 * self.stats["step_ms"] + 0.1 * (time.perf_counter() - t0) * 1000

    def render(self):
        e = self.env; t0 = time.perf_counter()
        with self.lock:
            g = TR.frame(e, self.r, self.opt, "", TR.contacts(e), 1, hold=0.15)
            P, pos = e.prompt, e.pos
            typed = "".join(e.typed); wrong = e.n_wrong
        g = header(g, P, pos, typed, wrong, self.skipped, self.stats, self.ckpt)
        self.stats["render_ms"] = 0.9 * self.stats["render_ms"] + 0.1 * (time.perf_counter() - t0) * 1000
        return g

    def run(self, on_frame):
        """real-time loop: one control step every 20 ms; a frame every `every` steps"""
        n = 0; t_next = time.perf_counter()
        while not self.quit:
            self.step(); n += 1
            if n % self.every == 0: on_frame(self.render())
            t_next += TE.DT_CTRL; dt = t_next - time.perf_counter()
            if dt > 0: time.sleep(dt)
            elif dt < -0.2: t_next = time.perf_counter()          # fell behind (e.g. machine busy): don't try to catch up


def header(img, P, pos, typed, wrong, skipped, st, ck):
    """replace the 62 px title bar: your text (green = typed by the hands, blue = next, white = waiting), last 52 characters"""
    img = np.ascontiguousarray(img); w = img.shape[1]
    cv2.rectangle(img, (0, 0), (w, 62), (20, 18, 16), -1)
    s0 = max(0, len(P) - 52); x = 10
    if not P: cv2.putText(img, "start typing...", (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (150, 150, 150), 2, cv2.LINE_AA)
    for i in range(s0, len(P)):
        col = (110, 200, 110) if i < pos else ((60, 120, 255) if i == pos else (225, 225, 225))
        cv2.putText(img, "_" if P[i] == " " else P[i], (x, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA); x += 17
    behind = len(P) - pos
    info = (f"hands typed: {typed[-34:].replace(' ', '_')}   behind {behind}   wrong {wrong}   skipped {skipped}   "
            f"sim {st['step_ms']:.1f} ms + render {st['render_ms']:.1f} ms / 20 ms   {ck}")
    cv2.putText(img, info, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 190, 190), 1, cv2.LINE_AA)
    return img


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Live typing</title>
<style>body{margin:0;background:#141210;color:#ddd;font:15px system-ui,sans-serif;display:flex;flex-direction:column;align-items:center}
img{max-width:100vw;max-height:calc(100vh - 44px);outline:none}p{margin:10px}kbd{background:#333;border-radius:3px;padding:1px 5px}</style></head>
<body><p>Click here and type. Letters and space are typed; <kbd>Backspace</kbd> removes text the hands have not reached; <kbd>Esc</kbd> resets.</p>
<img id="v" src="/stream" tabindex="0"><script>
document.addEventListener("keydown", e => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key.length === 1 || e.key === "Backspace" || e.key === "Escape") {
    e.preventDefault(); fetch("/key", {method: "POST", body: e.key});
  }
});
</script></body></html>"""


def serve(live, host, port):
    from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
    cond = threading.Condition()

    def on_frame(img):
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        with cond: live.jpg = buf.tobytes(); cond.notify_all()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def do_GET(self):
            if self.path == "/":
                b = PAGE.encode(); self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            elif self.path == "/stream":
                self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.send_header("Cache-Control", "no-cache"); self.end_headers()
                try:
                    while True:
                        with cond: cond.wait(1.0); j = live.jpg
                        if j is None: continue
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
                except (BrokenPipeError, ConnectionResetError): pass
            elif self.path == "/state":
                e = live.env
                b = json.dumps(dict(prompt=e.prompt, pos=e.pos, typed="".join(e.typed), wrong=e.n_wrong, skipped=live.skipped, **live.stats)).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b)
            else: self.send_error(404)

        def do_POST(self):
            if self.path == "/key":
                k = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8", "ignore")
                live.key(k); self.send_response(204); self.end_headers()
            else: self.send_error(404)

    srv = ThreadingHTTPServer((host, port), H); srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"live typing at http://{host}:{port}  (policy {live.ckpt}); Ctrl-C to stop", flush=True)
    try: live.run(on_frame)
    except KeyboardInterrupt: pass
    srv.shutdown()


def window(live):
    """native OpenCV window: type into the window"""
    import queue
    q = queue.Queue(maxsize=2)

    def on_frame(img):
        if q.full(): q.get_nowait()
        q.put(img)
    th = threading.Thread(target=live.run, args=(on_frame,), daemon=True); th.start()
    cv2.namedWindow("live typing", cv2.WINDOW_NORMAL)
    while True:
        try: img = q.get(timeout=1.0); cv2.imshow("live typing", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        except Exception: pass
        k = cv2.waitKey(1)
        if k < 0: continue
        if k == 27: live.key("Escape")
        elif k in (8, 127): live.key("Backspace")
        elif k == 3 or cv2.getWindowProperty("live typing", cv2.WND_PROP_VISIBLE) < 1: break
        elif 32 <= (k & 0xFF) < 127: live.key(chr(k & 0xFF))
    live.quit = True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "checkpoints", "typing", "typing-t2.pt"))
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--window", action="store_true", help="native window instead of the web page (needs a desktop session)")
    ap.add_argument("--frame_every", type=int, default=2, help="render every N control steps (2 = 25 fps)")
    a = ap.parse_args()
    lv = Live(a.ckpt, a.frame_every)
    window(lv) if a.window else serve(lv, a.host, a.port)
