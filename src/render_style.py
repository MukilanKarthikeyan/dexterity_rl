"""Presentation rendering for MuJoCo demos (does not change physics or what the policies observe).

Fixes three artefacts of the default renders:
  purple tint + flicker   every Wuji link has a visual mesh (group 1) and a translucent lavender collision mesh (group 2) of
                          nearly the same shape; both were drawn, so they z-fought.  We hide group 2.
  black void             no sky or room: scene.build(pretty=True) adds a gradient sky, an office floor and a desk-coloured table.
  near clipping          znear was relative to the model extent; we set it to a few mm.
and gives the hand one uniform robot colour: anodised blue links, dark grey palm and mount.

usage:
    m = scene.build(pretty=True).compile()      # or ChopstickEnv(..., pretty=True)
    style_model(m)                              # colours, shadows, anti-aliasing, clipping
    opt = scene_option()                        # pass to Renderer.update_scene(d, cam, scene_option=opt)
"""
import numpy as np, mujoco

BLUE = (0.22, 0.42, 0.80, 1.0)       # anodised aluminium blue
DARK = (0.13, 0.14, 0.16, 1.0)       # palm / mount / wrist housing


def style_model(m, hand=BLUE, housing=DARK):
    m.vis.quality.offsamples = 8                 # MSAA
    m.vis.quality.shadowsize = 4096
    m.vis.map.znear = 0.002                      # fraction of extent: a few mm, no clipping on close-ups
    m.vis.map.zfar = 50
    m.vis.headlight.ambient[:] = 0.25; m.vis.headlight.diffuse[:] = 0.35; m.vis.headlight.specular[:] = 0.1
    m.vis.map.shadowclip = 0.5; m.vis.map.shadowscale = 0.5   # tighter shadow frustum: less striping (shadow acne) on the fingers
    m.light_castshadow[:] = 0
    for i in range(m.nlight):                    # one shadow-casting key light; others fill
        if m.light(i).name == "key": m.light_castshadow[i] = 1
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
    if tb >= 0: m.geom_rgba[tb] = (0.52, 0.38, 0.26, 1)       # walnut desk instead of orange
    for g in range(m.ngeom):
        body = m.body(m.geom_bodyid[g]).name
        if body.startswith("r_") and m.geom_group[g] == 1:          # Wuji visual meshes
            m.geom_matid[g] = -1
            dark = any(k in body for k in ("mount", "wrist", "palm"))
            m.geom_rgba[g] = housing if dark else hand
    return m


def scene_option():
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 1
    opt.geomgroup[2] = 0                         # collision meshes: hidden (they caused the purple and the flicker)
    opt.sitegroup[:] = 0                         # tip sites etc.
    return opt




def style_hands(m, prefixes=("l_", "r_"), hand=BLUE, housing=DARK):
    """Piano / typing renders (two hands): hide the hand collision meshes (group 2) by zero alpha, so every camera and the
    contact panel draw one hand instead of two z-fighting copies, and give the visual meshes the anodised-blue colour.
    Changes rendering only: collision geoms keep their contype/conaffinity, physics is untouched."""
    for g in range(m.ngeom):
        body = m.body(m.geom_bodyid[g]).name
        if not body.startswith(prefixes): continue
        if m.geom_group[g] == 2: m.geom_rgba[g, 3] = 0.0
        elif m.geom_group[g] == 1:
            m.geom_matid[g] = -1
            m.geom_rgba[g] = housing if any(k in body for k in ("mount", "wrist", "palm", "base")) else hand
    return m
