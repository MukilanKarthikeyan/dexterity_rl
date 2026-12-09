import sys, numpy as np, mujoco, cv2
HAND, PRIOR, OUT = sys.argv[1:4]
xml = f"""<mujoco><compiler angle="radian"/><include file="{HAND}"/>
<visual><global offwidth="640" offheight="480"/></visual>
<worldbody><light pos="0.3 0.3 0.5" dir="-1 -1 -1" diffuse=".8 .8 .8"/><light pos="-0.3 -0.3 0.5" dir="1 1 -1" diffuse=".5 .5 .5"/></worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(xml.replace('<include file="%s"/>' % HAND, open(HAND).read().split("<mujoco", 1)[1].split(">", 1)[1].rsplit("</mujoco>", 1)[0]).replace('meshdir="../meshes/right/"', ''), ) if False else None
spec = mujoco.MjSpec.from_file(HAND)
spec.visual.global_.offwidth = 640; spec.visual.global_.offheight = 480
spec.worldbody.add_light(pos=[0.3, 0.3, 0.3], dir=[-1, -1, -1], diffuse=[.8, .8, .8])
spec.worldbody.add_light(pos=[-0.3, 0.2, -0.3], dir=[1, -1, 1], diffuse=[.5, .5, .5])
m = spec.compile(); d = mujoco.MjData(m); r = mujoco.Renderer(m, 480, 640)
P = np.load(PRIOR); mu, pcs, sd = P["mu"], P["pcs"], P["pc_std"]
poses = [("zero", np.zeros(m.nq)), ("prior mean", mu), ("PC1 -2sd", mu - 2 * sd[0] * pcs[0]), ("PC1 +2sd", mu + 2 * sd[0] * pcs[0])]
tiles = []
for name, q in poses:
    d.qpos[:] = np.clip(q, m.jnt_range[:, 0], m.jnt_range[:, 1]); mujoco.mj_forward(m, d)
    row = []
    for az, el in [(90, -10), (180, -20)]:
        cam = mujoco.MjvCamera(); cam.lookat[:] = [0.03, 0, -0.12]; cam.distance = 0.38; cam.azimuth = az; cam.elevation = el
        r.update_scene(d, cam); im = r.render()[:, :, ::-1].copy()
        cv2.putText(im, f"{name} az{az}", (10, 30), 0, 0.8, (255, 255, 255), 2); row.append(im)
    tiles.append(np.hstack(row))
cv2.imwrite(OUT, cv2.resize(np.vstack(tiles), (640, 960)))
print("PC1 loadings:", {P["names"][i]: round(float(pcs[0][i]), 2) for i in np.argsort(-abs(pcs[0]))[:6]})
