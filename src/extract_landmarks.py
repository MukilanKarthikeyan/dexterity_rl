"""Run MediaPipe HandLandmarker over chopstick videos -> per-frame 21x3 world landmarks."""
import sys, glob, os, numpy as np, cv2, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
VID = sys.argv[1]; OUT = sys.argv[2]; VIZ = sys.argv[3]; MODEL = sys.argv[4]
FPS_SAMPLE = 10
opts = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.4, min_tracking_confidence=0.4)
for path in sorted(glob.glob(os.path.join(VID, "*.webm"))):
    name = os.path.basename(path)[:-5]
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps / FPS_SAMPLE)); recs = []; i = 0; nviz = 0
    with vision.HandLandmarker.create_from_options(opts) as lm:
        while True:
            ok, fr = cap.read()
            if not ok: break
            if i % step == 0:
                small = cv2.resize(fr, (960, int(960 * fr.shape[0] / fr.shape[1])))
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                r = lm.detect_for_video(img, int(i / fps * 1000))
                for h, wl, il in zip(r.handedness, r.hand_world_landmarks, r.hand_landmarks):
                    recs.append(dict(frame=i, t=i / fps, hand=h[0].category_name, score=h[0].score,
                        world=np.array([[p.x, p.y, p.z] for p in wl]), img=np.array([[p.x, p.y] for p in il])))
                    if nviz < 4 and i % (step * 40) == 0:
                        for p in il: cv2.circle(small, (int(p.x * small.shape[1]), int(p.y * small.shape[0])), 3, (0, 255, 0), -1)
                if r.handedness and i % (step * 40) == 0 and nviz < 4:
                    cv2.imwrite(f"{VIZ}/{name}_{i}.jpg", small); nviz += 1
            i += 1
    np.save(f"{OUT}/{name}.npy", recs, allow_pickle=True)
    print(name, "frames", i, "fps", fps, "detections", len(recs), {k: sum(r['hand'] == k for r in recs) for k in ("Left", "Right")})
