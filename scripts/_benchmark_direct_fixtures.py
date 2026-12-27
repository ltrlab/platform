"""Scripted leaders, virtual receiver, and motor fixtures for benchmark_direct_loop.py."""

"""Bounded full TeleopCore/run_loop benchmark with synthetic input and no physical CAN.

Uses saved Minerva calibration, limits, servo settings and leader references.
The leader waveform and ideal virtual motors are synthetic. Full-loop timing
includes recorder work and UI construction, not physical leader/motor latency.
"""

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from multiprocessing import Pipe, get_context
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import threading
import time
import traceback
from types import SimpleNamespace

from benchmark_direct_teleop import verified_source, verify_runtime_imports
from guarded_vcan_bench import Motors
from robot_platform.control.commissioning import motor_models, wire_ranges
from robot_platform.control.guarded import GuardedControllerClient
from robot_platform.control.guarded_transport import GuardedZmqTransport
from robot_platform.helm.session import HelmSession
from robot_platform.helm.teleop import TeleopCore, TeleopSession, run_loop
from robot_platform.simulation.control_harness import NativeControlHarness, default_binary
from robot_platform.teleop.latency import distribution, summarize
from robot_platform.teleop.openrb import LeaderSample


_OWNER_NS = None


def bind_owner(ns):
    global _OWNER_NS
    _OWNER_NS = ns


def _sym(name):
    if _OWNER_NS is not None and name in _OWNER_NS:
        return _OWNER_NS[name]
    return globals()[name]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_candidate(root, manifest=None):
    identity = verified_source(manifest, root=root)
    if manifest is not None:
        verify_runtime_imports(root)
    release = None
    if (root / 'release.json').is_file():
        from robot_platform.ops.release import activate

        release = activate(root)
    return identity, release


def require_virtual_mode(result):
    if result.get('mode') != 'virtual_can':
        raise ValueError('Benchmark endpoint did not identify itself as virtual_can; refusing authority')


class ScriptedLeaders:
    inputs = SimpleNamespace(max_age_s=0.05, max_skew_s=0.02)

    def __init__(self, ranges, *, clock=time.perf_counter):
        self.reference = ranges['reference']['leaders']
        self.clock, self.sequence, self.follow_started = clock, 0, None

    def start_following(self, now):
        self.follow_started = now

    def poll(self):
        self.sequence += 1
        now = self.clock()
        delta = 0.0 if self.follow_started is None else 0.01 * math.sin(math.pi * (now - self.follow_started))
        # Small motion on the first six channels; the saved trigger reference
        # remains fixed, so the benchmark does not invent a gripper zero.
        return {
            name: LeaderSample(
                tuple((rows[f'channel_{i}'] + (delta if i < 7 else 0.0)) % (2 * math.pi) for i in range(1, 8)),
                (0,) * 7,
                self.sequence,
                now,
                now,
                (0, 0, 1, 1),
                self.sequence,
                self.sequence,
            )
            for name, rows in self.reference.items()
        }

    def close(self):
        pass


class QuantizedLeaders(ScriptedLeaders):
    """Independent 90 Hz sample grid, including immutable repeats at a 100 Hz consumer.

    This is a synthetic source, not a timing model of USB. Positions use the
    XL330's 4096-count encoder grid. Motion starts only after actual TELEOP.
    Fresh samples can retain an unchanged quantized position, independently of
    repeated source sequence numbers. Neither case receives a fabricated stamp.
    """

    source_hz, quantum_rad, pattern_s = 90.0, 2 * math.pi / 4096, 5.0
    stages = (
        'held_start',
        'positive_ramp',
        'held_positive',
        'negative_ramp',
        'held_negative',
        'return_ramp',
        'held_return',
    )

    def __init__(self, ranges, *, clock=time.perf_counter, source_delay_s=0.015):
        super().__init__(ranges, clock=clock)
        if not math.isfinite(source_delay_s) or not 0 <= source_delay_s < self.inputs.max_age_s - 1 / self.source_hz:
            raise ValueError('Synthetic source delay must leave room for one complete sample period')
        self.source_delay_s = source_delay_s
        self.delivery_epoch = clock()
        self.epoch, self.slot, self.cached = self.delivery_epoch - source_delay_s, None, None
        self.stage, self.source_elapsed_s = 'alignment', None

    def waveform(self, elapsed):
        at, amplitude = elapsed % self.pattern_s, 6 * self.quantum_rad
        if at < 0.3:
            return 'held_start', 0.0
        if at < 1.1:
            return 'positive_ramp', amplitude * (at - 0.3) / 0.8
        if at < 1.6:
            return 'held_positive', amplitude
        if at < 3.2:
            return 'negative_ramp', amplitude * (1.0 - 2.0 * (at - 1.6) / 1.6)
        if at < 3.7:
            return 'held_negative', -amplitude
        if at < 4.5:
            return 'return_ramp', -amplitude * (1.0 - (at - 3.7) / 0.8)
        return 'held_return', 0.0

    def poll(self):
        now = self.clock()
        # Equivalent to now-epoch-delay, without cancellation which can make
        # the first slot -1 at large monotonic timestamps.
        slot = math.floor((now - self.delivery_epoch) * self.source_hz)
        if slot < 0 or self.slot is not None and slot < self.slot:
            raise ValueError('Synthetic leader clock moved backwards')
        if slot == self.slot:
            return self.cached
        sampled_at = self.epoch + slot / self.source_hz
        elapsed = None if self.follow_started is None else max(0.0, sampled_at - self.follow_started)
        self.stage, delta = ('alignment', 0.0) if elapsed is None else self.waveform(elapsed)
        self.source_elapsed_s = elapsed
        self.sequence, self.slot = slot + 1, slot
        samples = {}
        for name, rows in self.reference.items():
            raw = tuple(
                round((rows[f'channel_{i}'] + (delta if i < 7 else 0.0)) / self.quantum_rad) for i in range(1, 8)
            )
            # Keep the trigger at its saved reference, as in the default source.
            positions = tuple(
                (q * self.quantum_rad if i < 6 else rows['channel_7']) % (2 * math.pi) for i, q in enumerate(raw)
            )
            board_ms = round(slot / self.source_hz * 1000)
            samples[name] = LeaderSample(
                positions, raw, self.sequence, sampled_at, now, (0, 0, 1, 1), board_ms, board_ms
            )
        self.cached = samples
        return samples


def initial_positions(config, reference):
    refs = {m['name']: m['raw_reference_rad'] for m in reference['motors']}
    return [min(j['upper'], max(j['lower'], refs[j['name']])) for j in config['joints']]


class HarnessReceiver:
    """Native harness with the same recorder callback surface as the live transport."""

    def __init__(self, config, reference, binary, directory):
        self.directory, self.transport = directory, SimpleNamespace(on_result=None)
        self.harness = NativeControlHarness(config, initial_positions(config, reference), binary=binary)
        self.harness.step(0)
        self.epoch = time.perf_counter()

    @property
    def last(self):
        return self.harness.last

    def exchange(self, request):
        now = max(self.harness.now_ms, int((time.perf_counter() - self.epoch) * 1000))
        if now > self.harness.now_ms:
            self.harness.step(now)
        result = self.harness.step(now, request)
        if self.transport.on_result:
            self.transport.on_result(result)
        return result['reply']

    def close(self):
        self.harness.close()


def virtual_service(config, reference, models):
    """Actual limits/control config, synthetic transport only; no physical pins or enable flags."""
    refs = {m['name']: m for m in reference['motors']}
    used = sorted({m['bus'] for m in refs.values()})
    names = {'canL': 'vcanDirectL', 'canR': 'vcanDirectR'}
    if any(bus not in names for bus in used):
        raise ValueError('Benchmark requires the known Minerva left/right virtual bus mapping')
    return dict(
        mode='virtual_can',
        endpoint='tcp://127.0.0.1:5593',
        period_us=2500,
        maximum_lateness_us=10000,
        host_id=170,
        conflicting_services=[],
        buses=[dict(interface=names[bus], usb_serial=None) for bus in used],
        motors=[
            dict(
                name=j['name'],
                bus=used.index(refs[j['name']]['bus']),
                id=refs[j['name']]['id'],
                scale=1.0,
                zero=0.0,
                ranges=wire_ranges(models[j['name']]),
            )
            for j in config['joints']
        ],
        controller=copy.deepcopy(config),
    )


def encode_signed(value, span):
    return round(max(0.0, min(1.0, (value + span) / (2 * span))) * 65535)


def decode_signed(value, span):
    return value / 65535 * (2 * span) - span


class ConfiguredMotors(Motors):
    """Ideal virtual positions with each saved model's wire encoding, no invented physics."""

    def run(self):
        try:
            ranges = {(m['bus'], m['id']): m['ranges'] for m in self.cfg['motors']}
            while not self.done:
                for bus, sock in enumerate(self.sockets):
                    for _ in range(512):
                        try:
                            raw = sock.recv(16)
                        except BlockingIOError:
                            break
                        arb, _, data = struct.unpack('=IB3x8s', raw)
                        arb &= 0x1FFFFFFF
                        kind, motor_id = arb >> 24, arb & 255
                        key = (bus, motor_id)
                        state = self.state.get(key)
                        if state is None:
                            continue
                        if kind == 3:
                            state['enabled'] = True
                        elif kind == 4:
                            state.update(enabled=False, velocity=0.0, effort=0.0)
                            self.last_disable = time.monotonic()
                        elif kind == 1 and state['enabled']:
                            q, v, _, _ = struct.unpack('>4H', data)
                            r = ranges[key]
                            state.update(
                                position=decode_signed(q, r['position']),
                                velocity=decode_signed(v, r['velocity']),
                                effort=decode_signed((arb >> 8) & 65535, r['effort']),
                            )
                    else:
                        raise RuntimeError('Emulator receive budget exhausted')
                if not self.freeze:
                    for key, state in self.state.items():
                        bus, motor_id = key
                        r = ranges[key]
                        data = struct.pack(
                            '>4H', *(encode_signed(state[k], r[k]) for k in ('position', 'velocity', 'effort')), 300
                        )
                        arb = (2 << 24) | (int(state['enabled']) * 2 << 22) | (motor_id << 8) | 170
                        self.sockets[bus].send(struct.pack('=IB3x8s', arb | 0x80000000, 8, data))
                time.sleep(0.005)
        except BaseException as exc:
            self.error = repr(exc)


def motor_process_main(config, positions, reports, stop):
    """Independent feedback producer: parent GC/UI work must not pause virtual CAN."""
    emulator = None
    try:
        emulator = ConfiguredMotors(config)
        for motor, position in zip(config['motors'], positions):
            emulator.state[(motor['bus'], motor['id'])]['position'] = position
        reports.send(dict(kind='ready'))
        while not stop.wait(0.01):
            if emulator.error:
                raise RuntimeError(emulator.error)
    except BaseException as exc:
        reports.send(dict(kind='error', message=str(exc), traceback=traceback.format_exc()))
    finally:
        if emulator:
            try:
                emulator.close()
            except Exception as exc:
                reports.send(dict(kind='error', message=str(exc)))
        reports.close()


class MotorProcess:
    """Bounded lifetime and error reporting for synthetic feedback on verified vcan."""

    def __init__(self, config, positions, *, context=None):
        ctx = context or _sym('get_context')('spawn')
        self.reports, sender = ctx.Pipe(duplex=False)
        self.stop = ctx.Event()
        self.process = ctx.Process(
            target=_sym('motor_process_main'),
            args=(config, positions, sender, self.stop),
            daemon=True,
            name='direct-virtual-motors',
        )
        self.error, self.ready, self.closed, self.eof = None, False, False, False
        try:
            self.process.start()
            sender.close()
            if not self.reports.poll(10):
                raise TimeoutError('Virtual motor process did not become ready in 10 seconds')
            self.check()
            if not self.ready:
                raise RuntimeError('Virtual motor process exited before ready')
        except BaseException:
            sender.close()
            self.close()
            raise

    def _read_reports(self):
        while not self.eof and self.reports.poll():
            try:
                message = self.reports.recv()
            except EOFError:
                self.eof = True
                break
            if message['kind'] == 'ready':
                self.ready = True
            elif message['kind'] == 'error':
                self.error = self.error or message

    def check(self):
        self._read_reports()
        if self.error:
            raise RuntimeError('Virtual motor process: ' + self.error['message'])
        if self.process.exitcode is not None:
            raise RuntimeError(f'Virtual motor process exited unexpectedly ({self.process.exitcode})')

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.stop.set()
        if self.process.pid is not None:
            self.process.join(3)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(3)
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join(3)
                self.error = self.error or dict(kind='error', message='Virtual motor process required termination')
            self._read_reports()
        self.reports.close()
        if self.error:
            raise RuntimeError('Virtual motor process: ' + self.error['message'])


class VirtualReceiver:
    def __init__(self, config, reference, models, binary, directory, seconds):
        self.directory, self.process, self.transport, self.emulator, self.log = directory, None, None, None, None
        self.startup_fault = self.close_error = self.first_fault = None
        self._initializing = True
        cfg = virtual_service(config, reference, models)
        path = directory / 'virtual-service.json'
        path.write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8')
        subprocess_mod = _sym('subprocess')
        subprocess_mod.run([str(binary), str(path), '--validate'], check=True, timeout=10)
        try:
            # The child verifies kernel kind=vcan before opening sockets. It is
            # independent of TeleopCore's GC, recorder and view construction.
            self.emulator = _sym('MotorProcess')(cfg, initial_positions(config, reference))
            self.log = (directory / 'service.log').open('w', encoding='utf-8')
            self.process = subprocess_mod.Popen(
                [str(binary), str(path), '--seconds', str(seconds)], stdout=self.log, stderr=self.log
            )
            self.transport = _sym('GuardedZmqTransport')(cfg['endpoint'], timeout_ms=100)
            controller = _sym('GuardedControllerClient')(
                self.exchange,
                group=config['group'],
                identity=config['identity'],
                joint_names=tuple(j['name'] for j in config['joints']),
            )
            deadline = time.perf_counter() + 5
            while time.perf_counter() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError('Virtual receiver exited; inspect service.log')
                try:
                    controller.poll()
                    require_virtual_mode(self.last)
                    if len(self.last['feedback']) == len(config['joints']) and all(
                        row['sequence'] > 0 for row in self.last['feedback']
                    ):
                        break
                except TimeoutError:
                    pass
                time.sleep(0.02)
            else:
                raise TimeoutError('No complete virtual feedback')
            require_virtual_mode(self.last)
            if controller.status['state'] == 'faulted' and controller.status['reason'] == 'feedback_invalid':
                self.startup_fault = copy.deepcopy(controller.status)
                controller.acquire()
                controller.reset()
                controller.release()
            if controller.status['state'] != 'disarmed':
                raise RuntimeError(f'Virtual receiver is not disarmed: {controller.status}')
            self._initializing = False
        except BaseException:
            self.close()
            raise

    @property
    def last(self):
        return self.transport.last

    def exchange(self, request):
        self.emulator.check()
        try:
            return self.transport.exchange(request)
        finally:
            # Keep the first acquire/arm/update failure before lifecycle cleanup
            # deliberately changes the receiver reason to requested_stop.
            result = self.transport.last or {}
            reply, status = result.get('reply') or {}, result.get('status') or {}
            unexpected = reply.get('accepted') is False or (
                request.get('type') not in ('status', 'emergency_stop', 'disable', 'release')
                and (
                    status.get('state') == 'faulted'
                    or (request.get('type') == 'acquire' and status.get('state') != 'disarmed')
                )
            )
            if unexpected and not self._initializing and self.first_fault is None:
                self.first_fault = copy.deepcopy(dict(request=request, result=result))

    def close(self):
        if self.transport:
            self.transport.close()
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)
        if self.emulator:
            try:
                self.emulator.close()
            except Exception as exc:
                self.close_error = str(exc)
        if self.log:
            self.log.close()


class ScriptedCommands:
    """One lifecycle key per measured cycle, with a wall-time bound and fail-closed cleanup."""

    def __init__(self, core, leaders, cycles, stop, maximum_seconds, *, on_follow_ready=None):
        self.core, self.leaders, self.cycles, self.stop_key = core, leaders, cycles, stop
        self.on_follow_ready = on_follow_ready
        self.deadline = core.clock() + maximum_seconds
        self.phase, self.followed, self.pending, self.sent_at = 'idle', 0, None, None
        self.failure, self.failure_snapshot, self.transitions = None, None, []
        self.last_following_target = None
        self.drain_cycles, self.drain_observed, self.drain_deadline = 0, False, None
        self.drain_max_seconds, self.drain_max_cycles = 0.05, 5

    def observe_cycle(self, entry):
        if self.phase == 'follow' and entry.get('accepted') and entry.get('request_sequence') is not None:
            self.last_following_target = dict(
                epoch=entry.get('receiver_epoch'),
                sequence=entry['request_sequence'],
                accepted_at_ms=entry.get('receiver_accepted_ms'),
            )
        if self.phase == 'drain':
            self.drain_cycles += 1
            applied = entry.get('receiver_applied') or {}
            expected = self.last_following_target or {}
            self.drain_observed = self.drain_observed or bool(
                expected
                and entry.get('receiver_epoch') == expected['epoch']
                and applied.get('sequence') == expected['sequence']
                and applied.get('accepted_at_ms') == expected['accepted_at_ms']
                and applied.get('applied_at_ms', -1) >= expected['accepted_at_ms']
            )

    def poll(self):
        core = self.core
        if self.pending:
            return True
        if self.sent_at == core.driver_cycle:
            return False
        state = core.session.lifecycle.state
        if not self.failure and (core.fault or core.clock() > self.deadline):
            self.failure = core.fault or 'Full-loop benchmark exceeded its bounded duration'
            self.failure_snapshot = copy.deepcopy(core.harness.last)
            self.phase = 'abort'
        message = None
        if self.phase == 'abort':
            message, self.phase = ('key', 'H'), 'exit'
        elif self.phase == 'idle':
            message, self.phase = ('key', 'I'), 'enable'
        elif self.phase == 'enable' and state == 'IDLE':
            message, self.phase = ('key', 'E'), 'engage'
        elif self.phase == 'engage' and state == 'HOLD':
            message, self.phase = ('key', 'T'), 'align'
        elif self.phase == 'align' and state == 'TELEOP':
            self.phase = 'follow'
            # Drive the source actually opened by TeleopCore, including injected
            # scripted sources. The previous unused default instance hid motion.
            start = getattr(self.leaders, 'start_following', None)
            if start is not None:
                start(core.clock())
            elif hasattr(self.leaders, 'follow_started'):
                self.leaders.follow_started = core.clock()
            if self.on_follow_ready is not None:
                self.on_follow_ready()
        elif self.phase == 'follow' and self.followed >= self.cycles:
            # Observe the last measured target on a later receiver tick before
            # H can deliberately cancel it. Drain updates are clearly labelled
            # and excluded from the requested following measurements.
            self.phase, self.drain_deadline = 'drain', core.clock() + self.drain_max_seconds
        elif self.phase == 'drain':
            if self.drain_observed:
                message, self.phase = ('key', self.stop_key), 'stopping'
            elif core.clock() >= self.drain_deadline or self.drain_cycles >= self.drain_max_cycles:
                self.failure = 'Final measured target application was not observed during the bounded drain'
                self.failure_snapshot = copy.deepcopy(core.harness.last)
                message, self.phase = ('key', 'H'), 'exit'
        elif self.phase == 'stopping' and state == 'DISABLED':
            message, self.phase = ('stop',), 'done'
        elif self.phase == 'exit':
            message, self.phase = ('stop',), 'done'
        if message:
            self.transitions.append(dict(at=core.clock(), state=state, message=list(message)))
            self.pending, self.sent_at = message, core.driver_cycle
        return self.pending is not None

    def recv(self):
        message, self.pending = self.pending, None
        return message

    def close(self):
        pass
