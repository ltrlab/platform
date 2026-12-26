"""Teleop profile validation, control-law helpers, route persistence, and advisory compiler."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

from robot_platform.control.guarded_config import CONTROL_LAW, to_cad
from robot_platform.control.joint_calibration import save_json


def load_profile(path):
    return validate_profile(json.loads(Path(path).read_text(encoding='utf-8')))


def validate_profile(profile):
    """The checks every teleop profile passes, also applied to one resolved with operator settings."""
    if (
        profile.get('kind') != 'guarded_teleop_profile'
        or profile.get('backend') != 'virtual'
        or profile.get('runtime_approved') is not False
    ):
        raise ValueError('Helm teleop needs a virtual, unapproved guarded teleop profile')
    mode = profile['receiver'].get('collision_mode', 'enforced')
    if mode not in ('enforced', 'advisory', 'disabled'):
        raise ValueError('collision_mode must be enforced, advisory or disabled')
    if mode == 'advisory' and profile['backend'] != 'virtual':
        raise ValueError('Advisory collision checks are only allowed with the virtual receiver')
    receiver = profile['receiver']
    interpolation = receiver.get('interpolation_ms', 40)
    if mode == 'disabled':
        hz, direct = receiver.get('loop_hz'), receiver.get('direct') or {}
        if (
            type(hz) is not int
            or not 50 <= hz <= 200
            or 1000 % hz
            or type(interpolation) is not int
            or not 0 <= interpolation <= 1000 / hz
            or receiver.get('collision') is not None
            or set(direct) - {'command_ms', 'velocity_timeout_ms', 'limit_reaction_ms', 'position_only'}
            or any(type(direct.get(k)) is not int for k in ('command_ms', 'velocity_timeout_ms', 'limit_reaction_ms'))
            or type(direct.get('position_only', False)) is not bool
            or not 2 * 1000 / hz < direct.get('command_ms', 0) <= receiver['lease_ms']
            or not interpolation <= direct.get('velocity_timeout_ms', 0) <= 2 * 1000 / hz
            or direct.get('velocity_timeout_ms', 0) <= 0
            or not 0 <= direct.get('limit_reaction_ms', -1) <= 1000
        ):
            raise ValueError('Direct teleop needs explicit timing, limit reaction and no collision policy')
    elif receiver.get('direct') is not None or receiver.get('loop_hz') is not None:
        raise ValueError('Independent loop rate and direct policy require disabled collision mode')
    elif (
        type(interpolation) is not int
        or not 10 <= interpolation <= 40
        or not 0 < receiver.get('compute_budget_s', 0) <= 0.6 * interpolation / 1000
    ):
        raise ValueError('The receiver interpolates over 10-40 ms (the loop period), with compute under 60% of it')
    from robot_platform.teleop.lifecycle import validate_trial

    trial = validate_trial(profile.get('trial'))
    if trial and (mode != 'disabled' or receiver['direct'].get('position_only') is not True):
        raise ValueError('A bounded trial requires explicit direct position-only mode')
    # Manual tuning runs a direct law: position-only, or (unramped) with velocity fed forward (guarded_config).
    if 'manual_tuning' in profile and (
        profile['manual_tuning'] is not True
        or trial
        or mode != 'disabled'
        or not (receiver['direct'].get('position_only') is True or interpolation == 0)
    ):
        raise ValueError(
            'Manual tuning requires direct position-only or unramped velocity feed-forward control '
            'without a fixed trial'
        )
    live = profile.get('live')
    if live is not None and (
        set(live) - {'reference_tolerance_rad', 'period_us', 'maximum_lateness_us', 'note'}
        or not 0 < live.get('reference_tolerance_rad', 0) <= 0.1
        or not 1000 <= live.get('period_us', 0) <= 10000
        or not live['period_us'] <= live.get('maximum_lateness_us', 0) <= 20000
    ):
        raise ValueError('The live block needs a reference tolerance of at most 0.1 rad and receiver timing')
    return profile


def loop_period_s(profile):
    """Direct mode has an independent update rate; legacy modes use their ramp period."""
    receiver = profile['receiver']
    return (
        1 / receiver['loop_hz']
        if receiver.get('collision_mode') == 'disabled'
        else receiver.get('interpolation_ms', 40) / 1000
    )


def velocity_feedforward(profile):
    """Direct, unramped and not position-only: arm joints get a smoothed velocity fed forward (guarded_config)."""
    receiver = profile['receiver']
    return (
        receiver.get('collision_mode') == 'disabled'
        and receiver.get('interpolation_ms', 40) == 0
        and not (receiver.get('direct') or {}).get('position_only', False)
    )


def control_law(direct, position_only, feedforward):
    """The receiver's control law, as guarded_config names it in each joint's report."""
    if not direct:
        return CONTROL_LAW
    return (
        'direct-position-only'
        if position_only
        else 'direct-velocity-feedforward'
        if feedforward
        else 'direct-feedforward'
    )


def profile_law(profile):
    receiver = profile['receiver']
    return control_law(
        receiver.get('collision_mode') == 'disabled',
        (receiver.get('direct') or {}).get('position_only', False),
        velocity_feedforward(profile),
    )


def switched_profile(profile, manual):
    """The profile a session runs. Motor tuning's velocity feed-forward switch (helm.manual_tuning), on, takes a
    manual-tuning profile out of position-only: the receiver then accepts the smoothed velocity the lifecycle
    feeds forward (guarded_config). A session takes it at start."""
    if profile.get('manual_tuning') is True and isinstance(manual, dict) and manual.get('velocity_feedforward') is True:
        profile = deepcopy(profile)
        profile['receiver']['direct']['position_only'] = False
        validate_profile(profile)
    return profile


def source_misses(period_s):
    """At most 80 ms or ten missed samples before engaged following requires Engage again."""
    return min(10, max(1, round(0.08 / period_s)))


def routes_path(runs, asset_id):
    return Path(runs).resolve() / (asset_id + '-teleop') / 'routes.json'


def calibration_reference(helm):
    """For a session's bundle: the arms' reference Helm keeps in its operator files, which the loop loads in place of
    the plan's (helm.joint_zero revises it there); nothing while Helm uses the plan's own."""
    path = getattr(helm, 'reference_path', None)
    return {'calibration_reference': str(path)} if path is not None else {}


def edge_reference(path, helm):
    """The arms' reference as the loop on Minerva names it: release-relative, or Helm's operator copy, which is on
    Minerva when Helm runs there."""
    from robot_platform.ops.release import ROOT

    path = Path(path).resolve()
    if path.is_relative_to(ROOT):
        return path.relative_to(ROOT).as_posix()
    if not getattr(helm, 'on_robot', False):
        raise ValueError(f"{path.name} is in this PC's operator files, which the loop on Minerva cannot read")
    return str(path)


def routes_sha256(profile):
    """The digest of a profile's route definitions."""
    return hashlib.sha256(
        json.dumps(profile.get('routes') or {}, sort_keys=True, separators=(',', ':')).encode()
    ).hexdigest()


def load_route_edits(path, profile, asset_id):
    """Operator route edits ({motor: {sign, verified, history}}) saved by Helm for this robot and these route
    definitions. Profiles with the same routes share them (the position-only and velocity feed-forward tuning
    profiles run from one folder), so a sign verified in one Helm holds in the other. A file saved without the
    routes' digest is taken only by the profile that saved it."""
    path = Path(path)
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding='utf-8'))
    shared = data.get('routes_sha256') == routes_sha256(profile)
    if data.get('asset_id') != asset_id or not (shared or data.get('profile') == profile['id']):
        raise ValueError(f'{path} belongs to another teleop profile')
    # Trigger edits from the old released-opens mapping ('squeeze_sign') meant
    # something else; those grippers need verifying again.
    return {motor: edit for motor, edit in data.get('routes', {}).items() if 'squeeze_sign' not in edit}


def save_route_edits(path, profile, asset_id, edits):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json(
        path,
        {
            'schema': 1,
            'profile': profile['id'],
            'routes_sha256': routes_sha256(profile),
            'asset_id': asset_id,
            'runtime_approved': False,
            'routes': edits,
        },
    )


def merge_routes(routes, edits):
    """The profile's routes with the operator's sign and verification edits applied."""
    merged = deepcopy(routes)
    for motor, edit in edits.items():
        if motor in merged:
            merged[motor].update({k: v for k, v in edit.items() if k in ('sign', 'verified')})
    return merged


class AdvisoryCompiler:
    """Report clearance at the commanded pose; never block.

    The conservative swept-box check cannot certify teleop speeds (and is slow
    when it fails), so this checks the target pose itself against the same
    keep-out geometry and scope. The receiver gets its whole operational interval
    and still enforces it, the stopping reserve inside it and the single-use
    offer. Used with the virtual receiver, and with one live arm until a two-arm
    bound exists: model joints outside this receiver (the other, disabled arm)
    are taken at `fixed`, their parked reference pose.
    """

    def __init__(
        self,
        backend,
        config,
        joint_map,
        *,
        fixed=None,
        cad_limits=None,
        clearance_m=0.005,
        warn_m=0.05,
        compute_budget_s=0.025,
    ):
        self.backend, self.config = backend, config
        self.names = tuple(joint['name'] for joint in config['joints'])
        self.joint_map, self.fixed, self.cad_limits = dict(joint_map), dict(fixed or {}), dict(cad_limits or {})
        self.clearance_m, self.warn_m, self.compute_budget_s = clearance_m, warn_m, compute_budget_s
        scene = getattr(getattr(backend, 'runtime_model', None), 'scene', None)
        if scene is not None and set(self.joint_map) | set(self.fixed) != set(scene.independent_joints):
            raise ValueError('Every model joint must follow this receiver or have a fixed pose')
        self.last_verdict = None
        self.blocked = 0

    def compile(self, offered, feedback, joints=None, *, started_at=None, hold=False):
        target = [row['position'] for row in (joints if joints is not None else feedback)]
        cad = dict(self.fixed)
        cad.update(to_cad(self.joint_map, dict(zip(self.names, target)), self.cad_limits))
        policy = self.config['collision']
        result = self.backend.proximity(cad, threshold=self.warn_m, scope=policy['scope'])
        pairs = sorted(result['near_pairs'], key=lambda pair: pair['distance_m'])
        clear = not pairs or pairs[0]['distance_m'] > self.clearance_m
        if not clear:
            self.blocked += 1
        self.last_verdict = {
            'advisory': True,
            'clear': clear,
            'reason': 'target_clear' if not pairs else 'target_near' if clear else 'target_contact',
            'distance_m': pairs[0]['distance_m'] if pairs else None,
            'shapes': pairs[0]['shapes'] if pairs else None,
        }
        return {
            'offer': offered['offer']['id'],
            'world_revision': policy['world_revision'],
            'scope': policy['scope'],
            'lower': [joint['lower'] for joint in self.config['joints']],
            'upper': [joint['upper'] for joint in self.config['joints']],
        }
