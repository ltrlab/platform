"""How the operator's gripper comes at the plush in the real red-bird recordings, as a function of where it lies.

From 41 episodes of 2026-12-20..22 (the gripper's pose by the model's FK of the recorded joints where it closes; the
calibration notes' first/realgrasp.json). Near the robot the fingers come from the side, steeply: for the left arm 188
to 220 degrees of azimuth (270 is straight ahead, 180 toward the robot's right) and 31 to 46 degrees down at y -0.44
to -0.56; for the right 317 to 350 and 38 to 58 down. Far out they point more nearly ahead and flatter: left 231 to
254 and 16 to 29 down at y -0.72 to -0.76, right 314 to 317 and 28 to 30 down at y -0.75 to -0.80. Between, linear in
y. The plan's operator grasp (evaluation.place_demonstrator) and the stand-in block's turn (evaluation.grid) use it.
"""

NEAR_Y, FAR_Y = -0.50, -0.78
AZIMUTH = {'left': (205.0, 242.0), 'right': (335.0, 315.0)}  # At NEAR_Y, at FAR_Y (degrees).
TILT = (-46.0, -28.0)  # At NEAR_Y, at FAR_Y (degrees; negative points down).


def operator_fingers(side, y):
    """(azimuth, tilt) in degrees of the operator's fingers taking something at base-frame y with `side`'s arm."""
    t = min(1.0, max(0.0, (NEAR_Y - y) / (NEAR_Y - FAR_Y)))
    near, far = AZIMUTH[side]
    return near + (far - near) * t, TILT[0] + (TILT[1] - TILT[0]) * t
