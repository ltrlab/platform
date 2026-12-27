"""Web-side servo-sweep / tune session supervisor (extracted from helm.tune)."""

import sys

"""Helm's servo sweep: the attended live sweep that steps each joint's settings and measures them.

TuneCore is the loop body. It runs on Minerva's Jetson through helm.edge (or in a
local process on the virtual receiver, for previews and tests), like
TeleopCore. It starts the live receiver for one arm with the same gates as live
teleop, with its stiffness, damping and speed ceilings raised to what the sweep
may try (control.servo_sweep.sweep_profile). Then it hands every cycle to the
sweep engine: the receiver's rows since the last cycle in, the next command out.
Keys: X finishes (the joint under test returns to the reference, then the arm
is disabled); H disables at once.

TuneSession is Helm's handle: it starts and stops the loop, caches its views and
results, and saves the joints the operator confirms as the servo calibration,
from which the receiver then takes its gains, speeds and tracking bounds.
"""

from copy import deepcopy
import gc
import json
import multiprocessing
from pathlib import Path
import threading
import time

from robot_platform.control.guarded_config import arm_subset, derive_receiver, fit_motor_ranges, motion_settings
from robot_platform.control.servo_calibration import load_servo, save_servo, servo_path  # noqa: F401 (re-exported)
from robot_platform.control.scheduling import RECEIVER_PRIORITY, prefer_realtime, prefer_responsive
from .limits import utc_now
from robot_platform.control.guarded import GuardRejected
from robot_platform.control.live_receiver import trip_text
from .teleop import (
    HELD,
    LOWERING_ATTEMPTS,
    WAIT_TO_REARM,
    AdvisoryCompiler,
    calibration_reference,
    edge_reference,
    load_profile,
    loop_period_s,
)
from .session import WIRED

PERIOD_S = 0.04
RESULTS_EVERY_S = 1.0
# A cycle this late or this long is logged with where its time went: the receiver brakes the arm when no fresh
# command reaches it within its 80 ms verdict (left J3 at 1.2 rad/s, 2026-10-09, with nothing else to show why).
SLOW_CYCLE_S = 0.04


def tune_profile(teleop):
    """The profile servo sweeps, Minerva Check's live sweep and Return to reference run on. They need the receiver's
    collision checks, so with a direct (collision-disabled) teleop profile they run on the guarded one Minerva Check
    defaults to. Helm on the direct tuning profile refused them all (2026-10-17)."""
    from robot_platform.ops.check import DEFAULT_TELEOP

    teleop = Path(teleop)
    return DEFAULT_TELEOP if load_profile(teleop)['receiver'].get('collision_mode') == 'disabled' else teleop


def _tune_mod():
    return sys.modules['robot_platform.helm.tune']


class TuneSession:
    """Helm's handle on a sweep: start, keys, stop, views, results and saving."""

    TARGETS = ('jetson', 'pc')

    def __init__(self, helm, profile_path, *, target='jetson', core_factory=None, edge_factory=None, on_finished=None):
        self.helm = helm
        self.on_finished = on_finished  # (mode, arm, results, fault) once a sweep's loop ends.
        self.mode = 'tune'
        self.profile_path = Path(profile_path).resolve()
        self.profile = load_profile(self.profile_path)
        self.target, self.core_factory, self.edge_factory = target, core_factory, edge_factory
        self.receiver = {'mode': 'live', 'arm': 'right'}
        self.joints = None
        self.absent = None  # Drives unplugged for a wiring check, which the next tuning sweep leaves out.
        self._swept_without = None  # Those the last sweep left out: its results are not saved.
        self.path = servo_path(helm.profile_path, helm.asset_id, getattr(helm, 'operator_files', None))
        # The head's files sit beside the arms' servo calibration, in the arms' formats (neck.head).
        from robot_platform.neck.head import PROFILE, files
        from robot_platform.ops.release import ROOT

        self.head_profile_path = ROOT / PROFILE
        self.head_paths = files(self.path.parent, helm.asset_id)
        self.head_saved, self.head_saved_error = None, None
        self._lock = threading.Lock()
        self._conn = self._views = self._worker = self._reader = None
        self._view = {
            'phase': 'stopped',
            'stage': None,
            'message': 'The servo sweep is not running.',
            'fault': None,
            'progress': None,
            'results': None,
        }
        self.results = None
        self.saved = self._load()
        self.saved_error = None
        self._load_head()
        self._guides = 0  # Views that carried the arm's pose: the 3D view's sequence.
        self._start_pose = None  # A return's confirmed pose, while it starts.

    def _load(self):
        try:
            return load_servo(self.path)
        except (OSError, ValueError) as exc:
            self.saved_error = str(exc)
            return None

    def _load_head(self):
        try:
            self.head_saved, self.head_saved_error = load_servo(self.head_paths['servo']), None
        except (OSError, ValueError) as exc:
            self.head_saved, self.head_saved_error = None, str(exc)

    @property
    def active(self):
        worker = self._worker
        return worker is not None and worker.is_alive()

    def configure(self, *, arm, joints=None, mode='live', target=None, verify=False, absent=None):
        if arm not in ('left', 'right', 'head') or mode not in ('live', 'virtual'):
            raise ValueError('Sweep the left or right arm, or the head, live or on the virtual receiver')
        # Only the gripper, the end of the chain, can be unplugged and left out: a wiring check of the rest.
        if absent and (verify or arm == 'head' or not set(absent) <= {f'{arm}_gripper'}):
            raise ValueError(f'Only a tuning sweep leaves a drive out, and only the {arm} gripper')
        with self._lock:
            if self.active:
                raise ValueError('Stop the sweep before changing it')
            if target is not None:
                if target not in self.TARGETS:
                    raise ValueError('The loop runs on jetson or pc')
                if target == 'pc' and getattr(self.helm, 'on_robot', False):
                    raise ValueError(
                        "Helm runs on Minerva: the loop runs in its own process on the control CPUs, as on Minerva's Jetson, never inside Helm"
                    )
                self.target = target
            if mode == 'live' and self.target != 'jetson':
                raise ValueError("A live sweep runs its loop on Minerva's Jetson")
            self.receiver = {'mode': mode, 'arm': arm}
            self.joints = list(joints) if joints else None
            self.absent = sorted(set(absent)) if absent else None
            # The head is only jogged (the user, 2026-10-29): turned and tilted down, it reaches its shoulder.
            self.mode = 'jog' if arm == 'head' else 'verify' if verify else 'tune'

    def start_return(self, arm, pose):
        """Return `arm` from `pose` ({motor: raw rad}, confirmed: helm.arm_return) to its reference, then disable."""
        with self._lock:
            if self.active:
                raise ValueError('The sweep is already running')
            previous = self.receiver, self.joints, self.mode, self.absent
            self.receiver, self.joints, self.mode, self.absent = {'mode': 'live', 'arm': arm}, None, 'return', None
            self._start_pose = dict(pose)
        try:
            self.start(confirm=True)
        finally:
            with self._lock:  # A later start sweeps again, as configured before.
                self.receiver, self.joints, self.mode, self.absent = previous
                self._start_pose = None

    def _head_bundle(self):
        """The head's sweep: its profile, saved reference, limits and servo calibration; the virtual receiver
        falls back to a nominal reference and provisional limits until the head is set up."""
        from robot_platform.neck import head

        reference, limits = (
            head.load_document(self.head_paths['reference']),
            head.load_document(self.head_paths['limits']),
        )
        if self.receiver['mode'] == 'live' and (reference is None or limits is None):
            raise ValueError(
                "Set up the head first: centre each servo at the head's reference pose and save its "
                'reference, then sweep its limits (docs/robots/minerva/NECK_FEETECH.md)'
            )
        profile = head.load_profile(self.head_profile_path)
        reference = reference or head.virtual_reference(profile)
        return {
            'kind': 'tune',
            'mode': self.mode,
            'teleop_profile': str(self.head_profile_path),
            'asset_id': self.helm.asset_id,
            'receiver': dict(self.receiver),
            'arm': 'head',
            'joints': self.joints,
            'servo': deepcopy(self.head_saved),
            'head_reference': reference,
            'limits': limits or head.virtual_limits(reference),
        }

    def _bundle(self):
        helm = self.helm
        if self.receiver['arm'] == 'head':
            return self._head_bundle()
        return {
            'kind': 'tune',
            'mode': self.mode,
            'calibration_profile': str(helm.profile_path),
            'bindings': deepcopy(helm.bindings),
            **calibration_reference(helm),
            'directions': deepcopy(helm.mapping),
            'limits': deepcopy(helm.saved_limits),
            'teleop_profile': str(self.profile_path),
            'asset_id': helm.asset_id,
            'receiver': dict(self.receiver),
            'arm': self.receiver['arm'],
            'joints': self.joints,
            'servo': deepcopy(self.saved),
            **({'absent': list(self.absent)} if self.absent and self.mode == 'tune' else {}),
            **({'start_pose': dict(self._start_pose)} if self.mode == 'return' else {}),
        }

    def start(self, *, confirm=False):
        with self._lock:
            if self.active:
                raise ValueError('The sweep is already running')
            live = self.receiver['mode'] == 'live'
            head = self.receiver['arm'] == 'head'
            if live and confirm is not True:
                raise ValueError(
                    "Confirm the jog: the head's servos move on their own, one joint at a time, from "
                    "where it rests and back there, and nothing is in the head's way"
                    if head
                    else f"Confirm the sweep: the {self.receiver['arm']} arm's motors move on their own, "
                    'the foot switch is in reach and the arm hangs in its reference pose'
                )
            if live and getattr(self.helm, 'connection', 'tether') not in WIRED:
                raise ValueError('A live sweep runs over the wired tether: choose Tether at the top first')
            if not head and self.helm.saved_limits is None:
                raise ValueError('Save joint limits for every motor in the Limits workspace first')
            bundle = self._bundle()
            self._swept_without = bundle.get('absent')
            local = self.target == 'pc' or self.core_factory is not None
            if local:
                context = multiprocessing.get_context('spawn')
                command_reader, command_writer = context.Pipe(duplex=False)
                view_reader, view_writer = context.Pipe(duplex=False)
                if self.core_factory is None:
                    worker = context.Process(
                        target=_tune_mod()._process_main,
                        args=(command_reader, view_writer, bundle),
                        daemon=True,
                        name='helm-tune',
                    )
                else:
                    worker = threading.Thread(
                        target=_tune_mod().run_tune_loop,
                        daemon=True,
                        name='helm-tune',
                        args=(command_reader, view_writer, self.core_factory(bundle)),
                    )
            else:
                from robot_platform.control.commissioning import motor_models
                from robot_platform.ops.release import ROOT
                from .edge import EdgeWorker

                for key in [key for key in ('calibration_profile', 'teleop_profile') if key in bundle]:
                    path = Path(bundle[key]).resolve()
                    if not path.is_relative_to(ROOT):
                        raise ValueError(f'{path.name} is not part of the robot release')
                    bundle[key] = path.relative_to(ROOT).as_posix()
                if 'calibration_reference' in bundle:
                    bundle['calibration_reference'] = edge_reference(bundle['calibration_reference'], self.helm)
                if live and not head:
                    bundle['receiver'] = dict(bundle['receiver'], motor_models=motor_models(self.helm.device, ROOT))
                worker = (self.edge_factory or EdgeWorker)(
                    bundle,
                    None,
                    base_view=dict(self._view),
                    real_leaders=False,
                    name='The servo sweep',
                    address=getattr(self.helm, 'address', None),
                )
                command_writer, view_reader = worker.commands, worker.views
            self._view = dict(
                self._view,
                phase='starting',
                fault=None,
                results=None,
                mode=self.mode,
                message=(
                    "Starting the head's jog: its receiver checks each servo and that the head is still where it rests…"
                    if head
                    else f'Returning the {self.receiver["arm"]} arm: checking it is still where you '
                    'confirmed it, then starting the receiver…'
                    if self.mode == 'return'
                    else f'Starting the sweep on the {self.receiver["arm"]} arm: checking it is still and '
                    'in its reference pose, then starting the receiver…'
                ),
            )
            self._conn, self._views, self._worker = command_writer, view_reader, worker
            worker.start()
            if local and self.core_factory is None:
                command_reader.close()
                view_writer.close()
            self._reader = threading.Thread(
                target=self._read, args=(view_reader,), daemon=True, name='helm-tune-reader'
            )
            self._reader.start()

    def _read(self, conn):
        try:
            while True:
                message = conn.recv()
                if message[0] != 'view':
                    continue
                with self._lock:
                    view = message[1]
                    self._view_received_at = time.perf_counter()
                    if view.get('results') is not None:
                        self.results = view['results']
                    if view.get('guide'):
                        self._guides += 1
                    self._view = view
        except (EOFError, OSError):
            with self._lock:
                if self._view.get('phase') in ('starting', 'running'):
                    self._view = dict(
                        self._view,
                        phase='fault',
                        fault='The sweep loop ended unexpectedly',
                        message='Sweep stopped: the loop process ended unexpectedly.',
                    )
                finished = (self.mode, self.receiver['arm'], deepcopy(self.results), self._view.get('fault'))
            if self.on_finished is not None:
                try:
                    self.on_finished(*finished)
                except Exception:  # Recording is best effort; the sweep itself has ended safely.
                    pass

    def key(self, key):
        if key not in ('X', 'H'):
            raise ValueError('Use X to finish or H to disable now')
        with self._lock:
            conn = self._conn
        if conn is None or not self.active:
            raise ValueError('Start the sweep first')
        try:
            conn.send(('key', key))
        except (OSError, ValueError) as exc:
            raise ValueError(f'The sweep is not reachable: {exc}') from exc

    def stop(self, timeout=45.0):
        # The loop lowers a raised arm before it closes the receiver: about 11 s for J2 from horizontal.
        with self._lock:
            conn, views, worker, reader = self._conn, self._views, self._worker, self._reader
        if worker is None:
            return
        try:
            conn.send(('stop',))
        except (OSError, ValueError):
            pass
        worker.join(timeout)
        if worker.is_alive() and hasattr(worker, 'terminate'):
            worker.terminate()
            worker.join(5)
        if reader is not None:
            reader.join(5)
        with self._lock:
            for end in (conn, views):
                if end is not None:
                    try:
                        end.close()
                    except OSError:
                        pass
            self._conn = self._views = self._worker = self._reader = None
            if self._view.get('phase') in ('starting', 'running'):
                self._view = dict(self._view, phase='stopped', message='Sweep stopped.')

    def save(self, motors):
        """Save the confirmed joints' recommended settings as the servo calibration."""
        with self._lock:
            if self.active:
                raise ValueError('Stop the sweep before saving')
            results = deepcopy(self.results)
        if not results:
            raise ValueError('No sweep results to save')
        if self._swept_without:
            # The arm runs with every drive: a wrist swept without its gripper's load is not what teleop drives.
            raise ValueError(
                'This sweep left out ' + ', '.join(self._swept_without) + ' to check the wiring; '
                'sweep again with every drive plugged in to save settings'
            )
        if not motors:
            raise ValueError('Choose the joints to save')
        if any(motor.startswith('head_') for motor in motors):
            # The head is only jogged (the user, 2026-10-29), and a jog measures no settings to save: the head
            # keeps its profile's.
            raise ValueError("The head's jog saves nothing: it checks each joint reaches its ends slowly")
        document = save_servo(
            self.path,
            asset_id=self.helm.asset_id,
            reference=self.helm.reference,
            results=results,
            motors=motors,
            session=self._view.get('evidence') or utc_now(),
            existing=self.saved,
        )
        with self._lock:
            self.saved, self.saved_error = document, None
        return document

    def guide(self):
        """Helm's 3D view while a sweep, return or Check sweep runs: its arm as its receiver reads it; the other
        arm (not in that receiver) as the reader last read it."""
        with self._lock:
            view = self._view
            sequence = self._guides
        live = view.get('guide') if view.get('phase') in ('starting', 'running') else None
        if not live:
            return None
        base = self.helm.guide()
        positions = dict(base.get('positions') or {})
        positions.update(live['positions'])
        what = {'verify': 'LIVE JOINT SWEEP', 'return': 'RETURN TO REFERENCE'}.get(view.get('mode'), 'SERVO SWEEP')
        arm = view.get('arm') or ''
        other = 'right' if arm == 'left' else 'left'
        held = 'ENABLED' if live.get('enabled') else 'DISABLED'
        return {
            **base,
            'positions': positions,
            'live': True,
            'rows': [],
            'stream_id': 'helm-tune',
            'sequence': sequence,
            'updated_at': time.time(),
            'source_age_seconds': 0.0,
            'feed_state': 'reading',
            'reconnections': 0,
            'view': 'fit',
            'message': view.get('message'),
            'badge': f'{what} · {arm.upper()} ARM {held} ({live.get("receiver")}) · {other} arm as last read',
        }

    def snapshot(self):
        with self._lock:
            view = deepcopy(self._view)
            view.pop('results', None)
            view.pop('guide', None)
            if view.get('telemetry') is not None:
                # Aged since it arrived; a cached packet never looks fresher than its source.
                from .telemetry import age_packet

                received = getattr(self, '_view_received_at', None)
                view['telemetry'] = age_packet(
                    view['telemetry'], time.perf_counter() - received if received is not None else None
                )
            running = view.get('phase') in ('starting', 'running')
            return dict(
                view,
                receiver_choice=dict(self.receiver),
                joints_choice=self.joints,
                target=self.target,
                absent_choice=self.absent,
                mode=view.get('mode', self.mode) if running else self.mode,
                results=deepcopy(self.results),
                saved=deepcopy(self.saved),
                saved_error=self.saved_error,
                path=str(self.path),
                head=self._head_state(),
            )

    def _head_state(self):
        """The head's servos for the Tune tab, its saved calibration and which of its files exist."""
        from robot_platform.neck.head import load_profile

        try:
            motors = [{'name': m['name'], 'label': m['label']} for m in load_profile(self.head_profile_path)['motors']]
        except (OSError, ValueError, KeyError):
            motors = []
        return {
            'motors': motors,
            'saved': deepcopy(self.head_saved),
            'saved_error': self.head_saved_error,
            'files': {kind: path.is_file() for kind, path in self.head_paths.items()},
        }
