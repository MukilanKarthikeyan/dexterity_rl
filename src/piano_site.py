"""Piano section of the results page: web copies of the final renders (with sound), training curves as inline SVG, and a
per-piece table. Writes site/media/pn_*.webm|jpg and site/piano_section.html (inserted into site/index.html by --insert).

  python src/piano_site.py [--insert] [--skip_video]
"""
import os, sys, csv, json, html, argparse, subprocess, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FF = os.path.join(ROOT, "third_party_dl/ffmpeg/ffmpeg"); MEDIA = os.path.join(ROOT, "site/media")
FIN = {"p4": "runs/piano_v4c/renders/final", "p3": "runs/piano_v3_cont/renders/final"}
NAMES = {"c-major-scale-right": "C major scale, right hand", "d-major-scale-right": "D major scale, right hand", "twinkle-right": "Twinkle, right hand",
         "c-major-scale-both": "C major scale, both hands", "d-major-scale-both": "D major scale, both hands", "chord-progression": "Chord progression",
         "twinkle-rousseau": "Twinkle, both hands", "nocturne-rousseau": "Chopin Nocturne (excerpt)",
         "heldout-chorales": "Held-out Bach chorale", "heldout-piano": "Held-out piano piece", "heldout-folk": "Held-out folk tune",
         "heldout-quartets": "Held-out quartet reduction"}
VID_P4 = list(NAMES) + ["slow4_twinkle-right"]
VID_P3 = ["twinkle-right", "c-major-scale-both", "nocturne-rousseau", "heldout-chorales"]
e = html.escape


def encode(src, dst):
    if not os.path.exists(dst):
        subprocess.run([FF, "-loglevel", "error", "-y", "-i", src, "-vf", "scale=960:-2", "-c:v", "libvpx-vp9", "-b:v", "700k", "-deadline", "realtime",
                        "-cpu-used", "8", "-row-mt", "1", "-c:a", "libopus", "-b:a", "64k", dst], check=True)
    jpg = dst.replace(".webm", ".jpg")
    if not os.path.exists(jpg):
        subprocess.run([FF, "-loglevel", "error", "-y", "-ss", "3", "-i", dst, "-frames:v", "1", "-vf", "scale=480:-2", "-q:v", "4", jpg], check=True)


def series(run, col, win=150, off=0.0):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "runs", run, "train_log.csv"))))
    t = np.array([float(r["time_min"]) for r in rows]) / 60 + off; y = np.array([float(r[col] or 0) for r in rows])
    if len(y) > win: y = np.convolve(y, np.ones(win) / win, "valid"); t = t[win - 1:]
    k = max(1, len(t) // 300); return t[::k], y[::k]


def svg(lines, xmax, ymax=1.0, ylab="", ticks=(0, .25, .5, .75, 1)):
    W, H, L, B, T, R = 640, 250, 40, 28, 10, 10; X = lambda x: L + x / xmax * (W - L - R); Y = lambda y: H - B - y / ymax * (H - B - T)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{e(ylab)}" style="width:100%;height:auto;font-size:11px">']
    for v in ticks:
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--rule)" stroke-width="1"/><text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="var(--mute)">{v:g}</text>')
    for h in range(0, int(xmax) + 1, 2):
        out.append(f'<text x="{X(h):.1f}" y="{H - 8}" text-anchor="middle" fill="var(--mute)">{h} h</text>')
    for t, y, col, dash, w in lines:
        pts = " ".join(f"{X(a):.1f},{Y(min(b, ymax)):.1f}" for a, b in zip(t, y))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{w}" {"stroke-dasharray=" + chr(34) + dash + chr(34) if dash else ""}/>')
    return "".join(out) + "</svg>"


def build(skip_video=False):
    os.makedirs(MEDIA, exist_ok=True)
    S = {k: json.load(open(os.path.join(ROOT, d, "summary.json"))) for k, d in FIN.items()}
    if not skip_video:
        for k, names in (("p4", VID_P4), ("p3", VID_P3)):
            for n in names: encode(os.path.join(ROOT, FIN[k], n + ".webm"), os.path.join(MEDIA, f"pn_{k}_{n}.webm")); print("encoded", k, n, flush=True)
    # curves: F1 in training, hours from each run's own start; p3-continued placed after p3, p4c after its 22-min start (piano_v4)
    p4a = series("piano_v4", "f1", 30); p4b = series("piano_v4c", "f1", off=22 / 60)
    f1 = svg([(*series("piano_v2", "f1"), "var(--grey)", "", 1.5), (*series("piano_v3_twinkle", "f1"), "var(--bam)", "", 1.5),
              (*series("piano_v3", "f1"), "var(--ink)", "", 1.8), (*series("piano_v3_cont", "f1", off=8), "var(--ink)", "5 3", 1.8),
              (np.r_[p4a[0], p4b[0]], np.r_[p4a[1], p4b[1]], "var(--red)", "", 2.2)], 16, ylab="F1 in training")
    fg = svg([(*series("piano_v4c", "right_finger", off=22 / 60), "var(--red)", "", 2.2),
              (series("piano_v4c", "fingers_used", off=22 / 60)[0], series("piano_v4c", "fingers_used", off=22 / 60)[1] / 10, "var(--ink)", "", 1.8)], 8.5,
             ylab="p4 finger use")
    # per-piece table
    rows = []
    for n, lab in NAMES.items():
        a, b = S["p3"]["pieces"].get(n, {}), S["p4"]["pieces"].get(n, {})
        rows.append(f"<tr><td data-l='Piece'>{e(lab)}{' <span class=cap>(never trained on)</span>' if n.startswith('heldout') else ''}</td>"
                    f"<td class='n' data-l='p3 F1'>{a.get('f1', 0):.2f}</td><td class='n' data-l='p4 F1'><b>{b.get('f1', 0):.2f}</b></td>"
                    f"<td class='n' data-l='p4 precision'>{b.get('precision', 0):.2f}</td><td class='n' data-l='p4 recall'>{b.get('recall', 0):.2f}</td>"
                    f"<td class='n' data-l=\"p4 score's finger\">{b.get('right_finger', 0):.0%}</td><td class='n' data-l='p4 fingers used'>{b.get('fingers_used', 0):.0f}</td></tr>")
    p3m, p4m, p3h, p4h = S["p3"]["mean_f1"], S["p4"]["mean_f1"], S["p3"]["heldout_f1"], S["p4"]["heldout_f1"]
    rows.append(f"<tr class='tot'><td><b>Mean, RoboPianist's 8 pieces</b></td><td class='n'>{p3m:.2f}</td><td class='n'><b>{p4m:.2f}</b></td><td></td><td></td><td></td><td></td></tr>"
                f"<tr class='tot'><td><b>Mean, 4 held-out excerpts</b></td><td class='n'>{p3h:.2f}</td><td class='n'><b>{p4h:.2f}</b></td><td></td><td></td><td></td><td></td></tr>")
    fig = lambda k, n: (f'<figure style="flex:0 0 min(420px,86vw)"><video controls loop playsinline preload="none" poster="media/pn_{k}_{n}.jpg" src="media/pn_{k}_{n}.webm"></video>'
                        f'<figcaption>{e(NAMES.get(n, "Twinkle, right hand, quarter speed") )} · F1 {S[k]["pieces"].get(n.replace("slow4_", ""), {}).get("f1", 0):.2f}</figcaption></figure>')
    return f"""<section class="band" id="piano"><div class="wrap">
<h2>Piano: the p4 policy plays RoboPianist's pieces at F1 {p4m:.2f} and music it has never seen at {p4h:.2f}</h2>
<p>Two Wuji hands on 6-DoF wrists over RoboPianist's 88-key piano (hinged keys with springs; a key counts as down within 0.5° of the bottom). The policy is a PPO teacher on simulator state: joint angles, fingertip and key positions, which keys are down, and the next notes of the score with the finger the score assigns to each. Each test piece is scored by F1 over (key, time step) pairs: precision is the share of pressed keys that should be down, recall the share of notes actually held. Videos play with the sound of the keys the hands actually pressed. In each video the falling notes land on a flat keyboard: green = right note down, blue = should be down but is not, red = wrong key.</p>
<p><b>p3</b> trained on random five-finger exercises (16 h). <b>p4</b> adds ideas from typing (50 Hz control, a wider finger range, a smoothness penalty, a reward for the score's finger being near its key, idle fingers hovering) and practises on real music: 30% excerpts from 2,311 public-domain scores (Bach chorales, piano pieces, quartet reductions, folk tunes), automatically fingered, with 232 pieces held out; 20% scales; 50% exercises (8.4 h).</p>
<div class="grid2">
 <div class="box"><h3>F1 in training, by hours of training</h3><div class="key"><span style="color:var(--red)"><i></i>p4 (corpus)</span><span style="color:var(--ink)"><i></i>p3 exercises; dashed: continued 8 h</span><span style="color:var(--bam)"><i></i>p3 Twinkle only</span><span style="color:var(--grey)"><i></i>p2 weighted keys (stopped)</span></div>{f1}<p class="cap">Smoothed over 150 iterations. Training F1 is on the practice mix each run saw, so the runs are not directly comparable; the table below scores them on the same pieces.</p></div>
 <div class="box"><h3>p4: notes played with the score's finger, and fingers used</h3><div class="key"><span style="color:var(--red)"><i></i>share of correct notes pressed by the score's finger</span><span style="color:var(--ink)"><i></i>fingers used per episode ÷ 10</span></div>{fg}<p class="cap">The score's finger rose from 39% to about 60%; the policy uses about 4 of its 10 fingers per practice piece (9 on the Nocturne).</p></div>
</div>
<h3 style="margin-top:24px">Final checkpoints on the same pieces</h3>
<div class="scroll"><table class="stack"><thead><tr><th>Piece</th><th class="n">p3 (16 h) F1</th><th class="n">p4 F1</th><th class="n">p4 precision</th><th class="n">p4 recall</th><th class="n">p4 score's finger</th><th class="n">p4 fingers used</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<p class="cap">Checkpoints <code>piano-p3-16h</code> and <code>piano-p4-corpus</code>. p3-continued scored best on the test pieces around iteration 4,300 (0.385 / 0.30) and declined after; the table uses its last checkpoint.</p>
<h3 style="margin-top:24px">p4 final checkpoint, every test piece (with sound)</h3>
<div class="gal" tabindex="0" aria-label="Piano p4 videos">{"".join(fig("p4", n) for n in VID_P4)}</div>
<h3 style="margin-top:24px">p3 (16 h) for comparison</h3>
<div class="gal" tabindex="0" aria-label="Piano p3 videos">{"".join(fig("p3", n) for n in VID_P3)}</div>
</div></section>

"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--insert", action="store_true"); ap.add_argument("--skip_video", action="store_true"); a = ap.parse_args()
    sec = build(a.skip_video); open(os.path.join(ROOT, "site/piano_section.html"), "w").write(sec)
    if a.insert:
        p = os.path.join(ROOT, "site/index.html"); s = open(p).read()
        if 'id="piano"' in s: s = s[:s.index('<section class="band" id="piano">')] + s[s.index('</div></section>', s.index('id="piano"')) + len('</div></section>\n\n'):]
        anchor = '<section class="band alt" id="training">'; s = s.replace(anchor, sec + anchor, 1)
        if '#piano"' not in s: s = s.replace('<a href="#typing">Typing</a>', '<a href="#typing">Typing</a><a href="#piano">Piano</a>', 1)
        open(p, "w").write(s); print("inserted into", p)
