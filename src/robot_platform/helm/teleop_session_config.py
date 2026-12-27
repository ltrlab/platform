"""Bundle assembly, persisted settings, and mode configuration mixin for TeleopSession."""

"""Web-side teleop session supervisor: manages local or Jetson loop process, relays keys, caches views."""

from copy import deepcopy
import itertools
import json
import math
import multiprocessing
from pathlib import Path
import sys
import threading
import time

from robot_platform.data.task_text import clean as clean_task, remember as remember_task
from robot_platform.ops.ssh import TETHER
from .session import WIRED
from .teleop_profiles import (
    calibration_reference,
    control_law,
    edge_reference,
    load_profile,
    load_route_edits,
    profile_law,
    routes_path,
    save_route_edits,
    switched_profile,
)

KEYS = frozenset('IETHXO')
STILL_PENDING = 'Taking a still: resume once it is saved'
OPENING = {
    'episode': 'reading the episode',
    'policy': 'loading the policy',
    'headset': "starting the headset's grab and drag",
    'agent': "opening the agent's input",
}
HEAD_POSE_ANSWER_S = 0.75


def _teleop_mod():
    return sys.modules['robot_platform.helm.teleop']


def policy_context(derived, period_s, *, task=None):
    """What a policy's reset(context) learns of the receiver (evaluation.runner's TrialContext, minus the scene):
    its motor-to-model map, and each joint's usable range and reference pose, in its joint order."""
    report = {row['motor']: row for row in derived['report']}
    names = [joint['name'] for joint in derived['config']['joints']]
    return {
        'joint_map': deepcopy(derived['joint_map']),
        'period_s': period_s,
        'lower': [report[n]['usable'][0] for n in names],
        'upper': [report[n]['usable'][1] for n in names],
        'home': [report[n]['home'] for n in names],
        **({'task': task} if task else {}),
    }


class _TeleopSessionConfigMixin:
    def reload_tuning(self):
        """Derive the manual tuning and the operator settings from the saved limits: at start, and after a limits save
        those not derived yet (once derived they stay, with any edits not yet saved, as before). Helm still starts
        when they cannot be derived (no saved limits yet, or a joint zeroed again until it is re-swept:
        helm.joint_zero); a session waits for the manual tuning, and Settings says why."""
        if self.active:
            return
        # Manual tuning (helm.manual_tuning), with the profile that asks for it.
        if self.profile.get('manual_tuning') is True and self.manual is None:
            try:
                from .manual_tuning import ManualTuning

                self.manual, self.manual_error = ManualTuning(self.helm, self.profile, self._runs, self._servo()), None
            except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
                self.manual, self.manual_error = None, f'Manual tuning is unavailable: {exc}'
        # Operator session settings (helm.settings): editable with the direct profile, a read-only catalog otherwise.
        if self.settings is not None:
            return
        try:
            from .settings import OperatorSettings

            self.settings = OperatorSettings(self.helm, self.profile, self._runs, self._servo(), self.manual)
            self.settings_error = None
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
            self.settings, self.settings_error = None, f'Settings are unavailable: {exc}'

    @property
    def active(self):
        worker = self._worker
        return worker is not None and worker.is_alive()

    def recording_unavailable(self):
        """Why a session started now would record nothing, or None; the capture profile itself is read and checked
        when the session starts (_session_capture)."""
        if self.simulation is not None:
            if self.simulation.get('task_scene'):
                return None
            return 'Recording in the simulator needs its task scene: Set up task before the session'
        if self.receiver != {'mode': 'live', 'arm': 'both'}:
            return 'Recording needs both arms live: choose Live and Both, then start a session'
        if self.capture_profile is None:
            return 'Helm was started without a capture profile (--capture-profile), so it cannot record'
        return None

    def _session_capture(self):
        """The capture a session records with ({'task_capture': config}), else why it has none
        ({'task_capture_unavailable': reason}). Every session on Live both arms prepares it from the capture profile
        Helm started with, so Record works in any of them: there is no setup step before the session (2026-11-08: a
        session started without it could never record). The simulator's capture comes with its task scene, chosen
        before the session (Set up task)."""
        reason = self.recording_unavailable()
        if reason is not None:
            return {'task_capture_unavailable': reason}
        if self.simulation is not None:
            return {}  # The simulated scene's own capture (the harness's task view).
        from .task_capture import validate_config

        try:
            return {'task_capture': validate_config(json.loads(self.capture_profile.read_text(encoding='utf-8')))}
        except (OSError, ValueError) as exc:
            return {'task_capture_unavailable': f'The capture profile cannot be used: {exc}'}

    def _bundle(self):
        helm = self.helm
        return {
            'calibration_profile': str(helm.profile_path),
            'bindings': deepcopy(helm.bindings),
            **calibration_reference(helm),
            'directions': deepcopy(helm.mapping),
            'limits': deepcopy(helm.saved_limits),
            'teleop_profile': str(self.profile_path),
            'routes_path': str(self.routes_path),
            'asset_id': helm.asset_id,
            'leader_factory': self.leader_factory,
            'receiver': dict(self.receiver),
            'leader_ranges': deepcopy(self.leaders.saved) if self.leaders is not None else None,
            'servo': self._servo(),
            **self._session_capture(),
            **(
                {
                    'simulation': dict(
                        self.simulation, directory=str(self.sim_directory), capture=self._simulated_capture()
                    )
                }
                if self.simulation is not None and self.receiver['mode'] == 'virtual'
                else {}
            ),
            **({'manual_tuning': self.manual.bundle()} if self.manual else {}),
            **({'operator_settings': self.settings.bundle()} if self.settings and self.settings.enabled else {}),
            'grip_feedback': dict(self.grip_settings),
            'steady': self.steady_level,
            'recording_task': self.recording_task,
            'head': self._head_bundle(),
        }

    def _simulated_capture(self):
        """What the simulation records: the capture profile's camera roles and rate (--capture-profile, else the
        robot's own: three cameras at 15 Hz), as the robot's capture and the generator record."""
        from robot_platform.ops.release import ROOT
        from .task_capture import validate_config

        profile = Path(self.capture_profile or ROOT / 'config/devices/minerva-task-capture.json')
        config = validate_config(json.loads(profile.read_text(encoding='utf-8')))
        return {'camera_roles': list(config['camera_roles']), 'hz': config['hz']}

    def _policy_cameras(self, local):
        """The cameras a policy session reads (teleop.policy_worker.CaptureCameras), or None: on the robot the camera
        nodes of the capture profile (--capture-profile); in simulation the simulated cameras, read the robot's way: the
        capture profile's rate, bounds, roles and size (the robot's own profile without --capture-profile) on the
        simulation's endpoints. They draw once the task is set up, which opens the scene."""
        from .task_capture import validate_config

        if not local and self.capture_profile is not None:
            return validate_config(json.loads(self.capture_profile.read_text(encoding='utf-8')))
        live = (self.simulation or {}).get('live')
        if not live:
            return None
        from robot_platform.ops.release import ROOT
        from robot_platform.simulation.live_cameras import capture_profile

        profile = Path(self.capture_profile or ROOT / 'config/devices/minerva-task-capture.json')
        return validate_config(capture_profile(json.loads(profile.read_text(encoding='utf-8')), live))

    def _head_bundle(self):
        """The head's files for this session (helm.head_teleop), or None: a virtual session always has a head (its
        nominal reference and limits until it is set up); a live one only once it is set up, its shoulder clearance
        saved (neck.clearance: turned and tilted down, the head reaches its shoulder) and its bus pinned."""
        from robot_platform.control.servo_calibration import load_servo, servo_path
        from robot_platform.neck import clearance, head
        from robot_platform.ops.release import ROOT
        from robot_platform.vision.twin import path as twin_path

        try:
            profile = head.load_profile(ROOT / head.PROFILE)
            directory = servo_path(
                self.helm.profile_path, self.helm.asset_id, getattr(self.helm, 'operator_files', None)
            ).parent
            paths = head.files(directory, self.helm.asset_id)
            reference, limits = head.load_document(paths['reference']), head.load_document(paths['limits'])
            if self.receiver['mode'] == 'live' and (
                reference is None
                or limits is None
                or not profile['bus'].get('usb_serial')
                or clearance.from_limits(limits, reference) is None
            ):
                return None
            reference = reference or head.virtual_reference(profile)
            try:  # The digital twin's correction (helm.twin): its head part turns the camera's poses by the pan zero.
                twin = head.load_document(twin_path(directory, self.helm.asset_id))
            except (OSError, ValueError):
                twin = None  # Unreadable, it is left out: the head runs as before, and Helm's twin card says why.
            return {
                'teleop_profile': str(ROOT / head.PROFILE),
                'head_reference': reference,
                'limits': limits or head.virtual_limits(reference),
                'servo': load_servo(paths['servo']),
                'camera': head.load_document(paths['camera']),
                'twin': twin,
                'aim': self._load_head_aim(),
            }
        except (OSError, ValueError, KeyError):
            return None

    def head_reference(self):
        """The head's saved reference (Limits → Head), or in simulation its nominal one; None where there is neither.
        Replay poses the 3D model's neck from a recording's raw head readings with it (helm.server model_mapping),
        whichever receiver is chosen."""
        from robot_platform.control.servo_calibration import servo_path
        from robot_platform.neck import head
        from robot_platform.ops.release import ROOT

        try:
            directory = servo_path(
                self.helm.profile_path, self.helm.asset_id, getattr(self.helm, 'operator_files', None)
            ).parent
            reference = head.load_document(head.files(directory, self.helm.asset_id)['reference'])
            if reference is None and self.simulation is not None:
                reference = head.virtual_reference(head.load_profile(ROOT / head.PROFILE))
            return reference
        except (OSError, ValueError, KeyError):
            return None

    def _load_steady(self):
        from robot_platform.teleop.steady import level

        try:
            return level(json.loads(self.steady_path.read_text(encoding='utf-8'))['level'])
        except (OSError, ValueError, TypeError, KeyError):
            return 'off'  # Never set, or unreadable: the next change rewrites it.

    def steady(self, payload):
        """Steady arms ({'level'}: teleop.steady.LEVELS): saved for every later session, and taken by the running one
        once its arms follow nothing."""
        from robot_platform.teleop.steady import level

        if not isinstance(payload, dict) or set(payload) != {'level'}:
            raise ValueError('Steady arms takes a level')
        wanted = level(payload['level'])
        if self._view.get('phase') == 'running' and self._view.get('steady') is not None:
            self._request('steady', wanted)
        self.steady_level = wanted
        self.steady_path.parent.mkdir(parents=True, exist_ok=True)
        self.steady_path.write_text(json.dumps({'level': wanted}) + '\n', encoding='utf-8')
        return wanted

    def _load_recording_task(self):
        """(task, the operator's earlier tasks, newest first) as saved; ('', []) when never named or unreadable: the
        next change rewrites it."""
        try:
            saved = json.loads(self.recording_task_path.read_text(encoding='utf-8'))
            task = clean_task(saved['task'])
            earlier = [clean_task(old) for old in saved.get('recent', [])]
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return '', []
        return task, remember_task(earlier, task)

    def recording_task_change(self, payload):
        """The task each episode records ({'task'}: the operator's words, data.task_text; '' for none): saved for
        every later session, and taken by the running one from its next episode. An episode recording now keeps the
        task it started with."""
        if not isinstance(payload, dict) or set(payload) != {'task'}:
            raise ValueError('The recording task takes a task')
        task = clean_task(payload['task'])
        if self.active:
            if self._view.get('phase') != 'running':
                raise ValueError('The session is starting or ending: change the task once it runs or has ended')
            if 'recording_task' in self._view:  # A session that records takes it now; a head-only one never records.
                self._request('recording_task', task)
        self.recording_task, self.recording_tasks = task, remember_task(self.recording_tasks, task)
        self.recording_task_path.parent.mkdir(parents=True, exist_ok=True)
        self.recording_task_path.write_text(
            json.dumps({'task': task, 'recent': self.recording_tasks}, indent=1) + '\n', encoding='utf-8'
        )
        return task

    def _load_head_aim(self):
        """The operator's last aim of the head ({neck joint: CAD rad}), or None: its zero. An unreadable file is None
        too; the next aim rewrites it."""
        from robot_platform.neck import clearance

        if self.simulation is not None:
            return None
        try:
            saved = json.loads(self.head_aim_path.read_text(encoding='utf-8'))
            aim = {joint: float(saved[axis]) for axis, joint in (('pan', clearance.PAN), ('tilt', clearance.TILT))}
            return aim if all(math.isfinite(value) for value in aim.values()) else None
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def _load_grip_settings(self):
        from robot_platform.teleop.grip_feedback import SETTINGS, validate_settings

        try:
            saved = json.loads(self.grip_settings_path.read_text(encoding='utf-8'))
            # An earlier law's settings (contact push, full force, smoothing) no longer apply: dropped, not fatal.
            return validate_settings({key: value for key, value in saved.items() if key in SETTINGS})
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, TypeError, AttributeError):
            return {}  # An unreadable file keeps the defaults; the next change rewrites it.

    def grip_feedback(self, payload):
        """Gripper force feedback: switch it on or off in the running session, and set its strength and feel
        (teleop.grip_feedback.SETTINGS), which apply live and are saved for every later session. `reset` puts
        the defaults back."""
        from robot_platform.teleop.grip_feedback import SETTINGS, validate_settings

        if not isinstance(payload, dict) or not payload or set(payload) - {'enabled', 'reset', *SETTINGS}:
            raise ValueError('Force feedback takes enabled, reset and ' + ', '.join(SETTINGS))
        if 'reset' in payload and payload['reset'] is not True:
            raise ValueError('Force feedback reset is true')
        settings = validate_settings({key: value for key, value in payload.items() if key in SETTINGS})
        running = self._view.get('phase') == 'running'
        if 'enabled' in payload and not running:
            raise ValueError('Start a teleop session first')
        changed = bool(settings) or 'reset' in payload
        saved = dict({} if 'reset' in payload else self.grip_saved, **settings)
        effective = dict(self.grip_defaults, **saved)
        live = dict({key: payload[key] for key in ('enabled',) if key in payload}, **(effective if changed else {}))
        result = self._request('grip_feedback', live) if running else None
        if changed:
            self.grip_saved, self.grip_settings = saved, effective
            self.grip_settings_path.parent.mkdir(parents=True, exist_ok=True)
            self.grip_settings_path.write_text(json.dumps(saved, indent=1) + '\n', encoding='utf-8')
        return result if result is not None else dict(self.grip_settings)

    def _servo(self):
        """The saved servo calibration (Helm's Tune tab), if any: the receiver takes its settings from it."""
        from robot_platform.control.servo_calibration import load_servo, servo_path

        if not hasattr(self.helm, 'profile_path') or not hasattr(self.helm, 'asset_id'):
            return None
        return load_servo(
            servo_path(self.helm.profile_path, self.helm.asset_id, getattr(self.helm, 'operator_files', None))
        )

    def task_action(self, action):
        if action == 'setup':
            # The simulator's task scene (cube, table, bucket), chosen before its session. On the robot every Live both
            # arms session records (_session_capture): there is nothing to set up.
            with self._lock:
                if self.simulation is None:
                    raise ValueError(
                        'Nothing to set up on the robot: every session on Live both arms can record. Start one and '
                        'press Record while the arms hold or follow'
                    )
                if self.active:
                    raise ValueError('Stop the session before choosing the task scene')
                self.simulation['task_scene'] = True
                self.task_configured = True
            return
        if action not in ('reset', 'start_record', 'stop_record'):
            raise ValueError('Unknown task action')
        return self._request('task', action)

    def set_policy_task(self, task):
        from robot_platform.teleop.policy_source import normalize_task

        cleaned = normalize_task(task)
        if not cleaned:
            raise ValueError('Enter a non-empty policy task instruction')
        if self._view.get('phase') != 'running':
            raise ValueError('Start a policy session first')
        return self._request('policy_task', cleaned)

    def set_target(self, target):
        if target not in self.TARGETS:
            raise ValueError(f'The loop runs on one of {", ".join(self.TARGETS)}')
        with self._lock:
            if self.active:
                raise ValueError('Stop the session before choosing where the loop runs')
            if target != 'jetson' and self.receiver['mode'] == 'live':
                raise ValueError("The live receiver runs on Minerva's Jetson; choose the virtual receiver first")
            if target != 'pc' and self.simulation is not None:
                raise ValueError('The simulated Minerva runs on this PC (Helm was started with --sim)')
            if target == 'pc' and getattr(self.helm, 'on_robot', False):
                raise ValueError(
                    "Helm runs on Minerva: the loop runs in its own process on the control CPUs, as on Minerva's Jetson, never inside Helm"
                )
            self.target = target

    def set_receiver(self, mode, arm=None, collision=None):
        """The virtual receiver (`collision` 'motion': enforcing the two-arm bound), or the live one driving one arm's
        motors or both arms', or the head's alone (helm.head_only; all on Minerva's Jetson only)."""
        if (
            mode not in ('virtual', 'live')
            or (mode == 'live') != (arm in ('left', 'right', 'both', 'head'))
            or collision not in (None, 'motion')
            or (collision and mode != 'virtual')
        ):
            raise ValueError(
                'Choose the virtual receiver (the two-arm bound enforced or not), or live on the left, '
                'right or both arms, or the head alone'
            )
        if self.simulation is not None and mode != 'virtual':
            raise ValueError('Simulation mode cannot select a physical receiver')
        with self._lock:
            if self.active:
                raise ValueError('Stop the session before choosing the receiver')
            trial = self.profile.get('trial')
            if mode == 'live' and trial and arm != trial['motor'].split('_')[0]:
                raise ValueError('Choose the arm selected by this trial profile')
            if collision and self.profile['receiver'].get('collision_mode') == 'disabled':
                raise ValueError('This direct profile has collision detection disabled')
            if mode == 'live' and ('live' not in self.profile or self.target != 'jetson'):
                raise ValueError("Live teleop needs the profile's live block and the loop on Minerva's Jetson")
            if mode == 'live' and getattr(self.helm, 'connection', 'tether') not in WIRED:
                raise ValueError('Live teleop runs over the wired tether: choose Tether at the top first')
            self.receiver = (
                {'mode': 'live', 'arm': arm}
                if mode == 'live'
                else dict({'mode': 'virtual'}, **({'collision': collision} if collision else {}))
            )

    def _edge_bundle(self):
        """The bundle for the robot: release-relative profiles, and route edits Helm keeps on this PC."""
        from robot_platform.ops.release import ROOT

        bundle = self._bundle()
        for key in ('calibration_profile', 'teleop_profile'):
            path = Path(bundle[key]).resolve()
            if not path.is_relative_to(ROOT):
                raise ValueError(f'{path.name} is not part of the robot release')
            bundle[key] = path.relative_to(ROOT).as_posix()
        if 'calibration_reference' in bundle:
            bundle['calibration_reference'] = edge_reference(bundle['calibration_reference'], self.helm)
        bundle.update(
            routes_path=None,
            leader_factory=None,
            route_edits=load_route_edits(self.routes_path, self.profile, self.helm.asset_id),
        )
        if bundle.get('head') is not None:
            bundle['head'] = dict(
                bundle['head'],
                teleop_profile=Path(bundle['head']['teleop_profile']).resolve().relative_to(ROOT).as_posix(),
            )
        if self.receiver['mode'] == 'live' or self.manual:
            # Motor models live in the hardware profiles, which stay on this PC.
            from robot_platform.control.commissioning import motor_models

            bundle['receiver'] = dict(self.receiver, motor_models=motor_models(self.helm.device, ROOT))
        return bundle
