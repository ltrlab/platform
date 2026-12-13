"""Return to reference: bring one arm from where it rests back to its reference pose, slowly, then disable it.

A feature of its own: it began inside the servo sweep's workspace (helm.tune), but it is what an arm left off its
reference needs before any session (a live start refuses an arm more than 0.1 rad from it). Teleop offers it beside
Start session, and the agent may ask for it (helm.agent's return_arm, with the operator's grant). The motion still runs
on the sweep's loop in its 'return' mode (TuneSession.start_return): the live receiver for that arm alone, the guarded
profile's collision checks, the whole arm along one line with the joint farthest out at its characterize speed, then
disabled where it hangs.

Two steps, as before it moved here: the offer (ArmReturn.show), from the stopped reader's fresh readings, which the
operator compares with the real arm (the 3D view draws them); then the confirm (ArmReturn.confirm), which reads the arm
again and refuses if it moved since it was shown.
"""

from copy import deepcopy

ARMS = ('left', 'right')
RETURN_MOVED_RAD = 0.02  # A confirmed return starts only if no joint moved more than this since it was shown.
READING_AGE_S = 2.0


def return_offer(helm, profile, arm):
    """What a return of `arm` to its reference would do, from the stopped link's live readings: each motor's reading,
    its offset from the reference and whether it moves. Refused unless every reading is fresh and inside its swept
    range. `profile`: the sweep's (helm.tune.tune_profile), for each joint's speed."""
    from robot_platform.control.servo_sweep import RETURNED_RAD, sweep_settings

    if arm not in ARMS:
        raise ValueError('Return the left or right arm')
    # A resting arm's reading up to 2 s old: the stopped reader's 0.3 s scans plus their round trip sometimes pass the
    # 0.75 s live-edit limit, which refused a return between two fresh frames (2026-09-30). The confirm, the live
    # start's stopped scan and the receiver's start gate each check the pose again.
    if not helm.fresh(limit=READING_AGE_S):
        raise ValueError(
            'Connect to the motors first (Connect, top right): the 3D view then shows the arm '
            'as its drives read it, to compare with the real arm'
        )
    limits = (helm.saved_limits or {}).get('joints') or {}
    motors = [motor for motor in helm.reference['motors'] if motor['name'].startswith(f'{arm}_')]
    if any(motor['name'] not in limits for motor in motors):
        raise ValueError('Save joint limits for every motor in the Limits workspace first')
    raw = dict(helm.raw or {})
    joints, outside = [], []
    for motor in motors:
        name = motor['name']
        q, home = raw.get(name), motor['raw_reference_rad']
        if q is None:
            raise ValueError(f'No live reading for {helm.labels.get(name, name)}')
        low, high = limits[name]['min_rad'], limits[name]['max_rad']
        if not low - 0.05 <= q <= high + 0.05:
            outside.append(
                f'{helm.labels.get(name, name)} reads {q:+.2f} rad, outside its swept {low:+.2f} to {high:+.2f}'
            )
        settings = sweep_settings(profile, name)
        joints.append(
            {
                'motor': name,
                'label': helm.labels.get(name, name),
                'position': q,
                'offset': q - home,
                'moves': abs(q - home) > RETURNED_RAD,
                'speed': settings['characterize_speed'],
                'rest_s': settings['rest_s'],
            }
        )
    if outside:
        raise ValueError(
            'A reading outside its swept range cannot be trusted to move from: '
            + '; '.join(outside)
            + '. Turn that joint back by hand.'
        )
    moving = [j for j in joints if j['moves']]
    # The joints move together along one line: the slowest to arrive at its own speed sets the time.
    return {
        'arm': arm,
        'joints': joints,
        'speed': max(j['speed'] for j in joints),
        'seconds': round(max((abs(j['offset']) / j['speed'] + j['rest_s'] for j in moving), default=0.0), 1),
    }


class ArmReturn:
    """The offer shown, its confirm and the start (on `tune`'s loop: helm.tune.TuneSession)."""

    def __init__(self, helm, tune):
        self.helm, self.tune = helm, tune
        self.offer = None  # The return last shown, until confirmed or replaced.

    def show(self, arm):
        self.offer = return_offer(self.helm, self.tune.profile, arm)
        return self.offer

    def confirm(self, arm):
        """The return shown for `arm`, read again: refused if none was shown or the arm moved since."""
        offer = return_offer(self.helm, self.tune.profile, arm)
        shown, self.offer = self.offer, None
        if (
            not shown
            or shown['arm'] != offer['arm']
            or any(
                abs(a['position'] - b['position']) > RETURN_MOVED_RAD for a, b in zip(shown['joints'], offer['joints'])
            )
        ):
            raise ValueError('The arm moved since its pose was shown: look at it again, then confirm')
        return offer

    def start(self, offer):
        """Return the arm from the confirmed pose, then disable it."""
        self.tune.start_return(offer['arm'], {row['motor']: row['position'] for row in offer['joints']})

    def snapshot(self):
        return {'offer': deepcopy(self.offer)}
