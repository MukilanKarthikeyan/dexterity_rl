# Grip ablation motions (chopsticks), for Blender

Open robot_dex_2piano_chop_keyboard.blend (your scene: camera and lights kept), then in the Dexterity add-on panel
import any abl_<arm>_<object>.motion.json. Imports only keyframe the hand, chopsticks and object that are already in the
scene; lights, cameras and materials you changed are not touched. Untick "Switch to the task's camera" in the import options if you
want to keep your own active camera instead of dex_cam_chopsticks.

Arms: A = palm-crossing grip, free fingers; B = textbook grip, free fingers; C = textbook grip, fixed fingers;
D = palm-crossing grip, fixed fingers. All from each arm's final checkpoint (10M steps), same start pose (seed 7).

| file | object | lifted to target | max lift (cm) |
|---|---|---|---|
| abl_A_cube.motion.json | cube | yes | 27.5 |
| abl_A_cylinder.motion.json | cylinder | yes | 27.6 |
| abl_A_pill.motion.json | pill | no | 23.5 |
| abl_A_sphere.motion.json | sphere | yes | 27.5 |
| abl_B_cube.motion.json | cube | no | 0.0 |
| abl_B_cylinder.motion.json | cylinder | no | 0.0 |
| abl_B_pill.motion.json | pill | no | 0.0 |
| abl_B_sphere.motion.json | sphere | no | 0.0 |
| abl_C_cube.motion.json | cube | yes | 23.1 |
| abl_C_cylinder.motion.json | cylinder | yes | 25.3 |
| abl_C_pill.motion.json | pill | yes | 26.8 |
| abl_C_sphere.motion.json | sphere | yes | 23.6 |
| abl_D_cube.motion.json | cube | yes | 24.2 |
| abl_D_cylinder.motion.json | cylinder | yes | 22.8 |
| abl_D_pill.motion.json | pill | no | 0.0 |
| abl_D_sphere.motion.json | sphere | yes | 24.3 |
