"""Authenticated UDP leader link over loopback: freshness, skips, faults and keys."""

import socket
import time

import pytest

from robot_platform.teleop.leader_link import LeaderLinkInput, LeaderLinkProcess, LeaderLinkServer, seal, unseal
from robot_platform.teleop.openrb import LeaderSample, LeaderSampleSkipped
from robot_platform.transport.wire import pack_msg

PROFILE = {
    'leaders': {'left': {'usb_serial': 'A1'}, 'right': {'usb_serial': 'B2'}},
    'max_age_s': 0.05,
    'max_skew_s': 0.02,
}
KEY = b'k' * 32


class Inputs:
    pins = {'left': 'A1', 'right': 'B2'}

    def __init__(self):
        self.sequence, self.failure = 0, None

    def poll(self):
        if self.failure:
            raise self.failure
        self.sequence += 1
        now = time.perf_counter()
        return {
            name: LeaderSample(
                tuple(0.1 * i for i in range(7)),
                tuple(range(7)),
                self.sequence,
                now - 0.002,
                now - 0.001,
                (0, 0, 1, 1),
                10 * self.sequence,
                10 * self.sequence + 1,
            )
            for name in self.pins
        }


@pytest.fixture
def link():
    robot = LeaderLinkInput(KEY, PROFILE, bind=('127.0.0.1', 0), timeout_s=0.2)
    inputs = Inputs()
    server = LeaderLinkServer(inputs, KEY, robot.address, local=('127.0.0.1', 0)).start()
    robot.wait_for_pc(5.0)
    yield robot, server, inputs
    server.close()
    robot.close()


@pytest.mark.serial  # A 50 ms round trip on this computer's clock, as tight as the budgets that failed beside workers.
def test_the_robot_gets_fresh_authenticated_pairs(link):
    robot, server, _inputs = link
    first, second = robot.poll(), robot.poll()
    assert set(first) == {'left', 'right'} and second['left'].sequence > first['left'].sequence
    assert first['left'].raw_positions == tuple(range(7))
    assert 0 <= time.perf_counter() - second['left'].sampled_at < 0.05  # Source age plus the round trip.
    assert server.served == 2 and server.rejected == 0


def test_a_skip_on_the_pc_is_a_skipped_sample_not_a_fault(link):
    robot, _server, inputs = link
    inputs.failure = LeaderSampleSkipped('Leader pair age or skew exceeded the input profile')
    with pytest.raises(LeaderSampleSkipped, match='Leader PC: Leader pair age'):
        robot.poll()
    inputs.failure = None
    assert robot.poll()['left'].sequence > 0 and robot.fault is None


def test_a_failed_pc_input_faults_the_robot_side(link):
    robot, server, inputs = link
    inputs.failure = RuntimeError('Leader left is missing or ambiguous')
    with pytest.raises(RuntimeError, match='Leader PC: Leader left is missing'):
        robot.poll()
    assert robot.fault and server.failure
    with pytest.raises(RuntimeError, match='faulted'):
        robot.poll()


def test_another_key_is_ignored_and_the_robot_times_out(link):
    robot, server, _inputs = link
    robot.key = b'x' * 32
    with pytest.raises(LeaderSampleSkipped, match='No leader reply within'):
        robot.poll()
    assert server.rejected == 1 and robot.late == 1 and robot.fault is None


class SlowNetwork:
    """The robot's socket on a virtual clock: the test says when each reply lands and what the PC put in it."""

    def __init__(self):
        self.now, self.nonces, self.replies, self.timeout = 0.0, [], [], 0.0

    def settimeout(self, seconds):
        self.timeout = seconds

    def send(self, packet):
        self.nonces.append(unseal(KEY, packet)['nonce'])

    def recv(self, _size):
        self.replies.sort(key=lambda reply: reply[0])
        if self.replies and self.replies[0][0] <= self.now + self.timeout:
            at, message = self.replies.pop(0)
            self.now = max(self.now, at)
            return seal(KEY, pack_msg(message))
        self.now += self.timeout + 1e-9
        raise socket.timeout

    def close(self):
        pass

    def answer(self, request, lands_at, **fields):
        """The PC's reply to the robot's `request`-th poll, landing at `lands_at`."""
        self.replies.append((lands_at, dict(protocol_version=1, epoch='e', nonce=self.nonces[request], **fields)))

    def sample(self, request, lands_at, *, sequence, age_s=0.005):
        leaders = {
            name: dict(
                usb_serial=item['usb_serial'],
                raw_positions=[0] * 7,
                sequence=sequence,
                age_s=age_s,
                joystick=[0] * 4,
                board_sample_ms=6 * sequence,
                board_reply_ms=6 * sequence + 1,
            )
            for name, item in PROFILE['leaders'].items()
        }
        self.answer(request, lands_at, leaders=leaders)


@pytest.fixture
def slow():
    """A robot that waits 4 ms a poll, as at 100 Hz, and its network."""
    network = SlowNetwork()
    robot = LeaderLinkInput(KEY, PROFILE, bind=('127.0.0.1', 0), timeout_s=0.004, clock=lambda: network.now)
    robot.socket.close()
    robot.socket, robot.peer, robot.allow_repeated = network, ('pc', 1), True

    def miss(at):
        network.now = at
        with pytest.raises(LeaderSampleSkipped, match='No leader reply within 4 ms'):
            robot.poll()

    return robot, network, miss


def test_a_reply_too_late_for_its_own_poll_serves_the_next(slow):
    robot, network, miss = slow
    miss(0.0)
    network.sample(0, 0.006, sequence=10)
    network.now = 0.010
    sample = robot.poll()['left']
    assert sample.sequence == 10 and (robot.late, robot.used_late) == (1, 1)
    # Its age runs from the request it answers, sent at 0: never from the poll that happened to read it.
    assert sample.sampled_at == pytest.approx(-0.005) and sample.received_at == pytest.approx(0.014)


def test_a_poll_prefers_its_own_reply_to_a_late_one(slow):
    robot, network, miss = slow
    miss(0.0)
    network.now = 0.010
    network.sample(0, 0.006, sequence=10)
    network.nonces.append(None)  # The next poll's own nonce is known only once it is sent.
    send = network.send

    def answer_at_once(packet):
        network.nonces.pop()
        send(packet)
        network.sample(1, 0.0105, sequence=12)

    network.send = answer_at_once
    assert robot.poll()['left'].sequence == 12 and robot.used_late == 0


def test_a_late_reply_whose_sample_is_nearly_stale_is_not_used(slow):
    robot, network, miss = slow
    miss(0.0)
    network.sample(0, 0.032, sequence=10)  # Read at 32 ms, 37 ms old: 15 ms of its 50 must be left.
    miss(0.030)
    assert robot.used_late == 0 and robot.fault is None


def test_a_late_reply_is_used_once_and_silence_is_still_silence(slow):
    robot, network, miss = slow
    miss(0.0)
    network.sample(0, 0.006, sequence=10)
    network.sample(0, 0.007, sequence=10)  # The network delivered it twice.
    network.now = 0.010
    robot.poll()
    for cycle in range(2, 12):
        miss(cycle / 100)
    assert robot.used_late == 1 and robot.fault is None


def test_replies_that_overtook_each_other_neither_go_back_nor_fault(slow):
    robot, network, miss = slow
    miss(0.0)
    miss(0.010)
    network.sample(0, 0.018, sequence=13)  # The first request reached the PC after the second.
    network.now = 0.020
    assert robot.poll()['left'].sequence == 13
    network.sample(1, 0.025, sequence=12)
    miss(0.030)
    assert robot.fault is None
    network.sample(3, 0.035, sequence=16)
    network.now = 0.040
    assert robot.poll()['left'].sequence == 16


def test_a_late_error_from_the_pc_still_faults(slow):
    robot, network, miss = slow
    miss(0.0)
    network.answer(0, 0.006, error='Leader left is missing or ambiguous')
    network.now = 0.010
    with pytest.raises(RuntimeError, match='Leader PC: Leader left is missing'):
        robot.poll()
    assert robot.fault


def test_nothing_is_requested_before_the_pc_says_hello():
    robot = LeaderLinkInput(KEY, PROFILE, bind=('127.0.0.1', 0))
    try:
        with pytest.raises(LeaderSampleSkipped, match='Waiting for the leader PC'):
            robot.poll()
        with pytest.raises(TimeoutError):
            robot.wait_for_pc(0.05)
    finally:
        robot.close()


def test_seal_rejects_tampering():
    packet = seal(KEY, b'\x81\xa4type\xa5hello')
    assert unseal(KEY, packet) == {'type': 'hello'}
    assert unseal(KEY, packet[:-1] + b'x') is None and unseal(b'y' * 32, packet) is None
    with pytest.raises(ValueError, match='session key'):
        LeaderLinkInput(b'short', PROFILE)


def test_the_pc_end_runs_in_its_own_responsive_process():
    robot = LeaderLinkInput(KEY, PROFILE, bind=('127.0.0.1', 0), timeout_s=0.5)
    pc = LeaderLinkProcess(PROFILE, KEY, robot.address, local=('127.0.0.1', 0), real=False)
    try:
        pc.start()
        robot.wait_for_pc(10.0)
        first, second = robot.poll(), robot.poll()
        assert second['left'].sequence > first['left'].sequence and robot.fault is None
    finally:
        counts = pc.close()
        robot.close()
    assert counts['served'] == 2 and counts['failure'] is None and counts['rejected'] == 0
    assert pc.close() is counts  # Closing twice is harmless.


def test_link_timing_tells_a_queued_burst_from_lost_requests_and_a_slow_reply():
    from robot_platform.teleop.leader_link import LinkTiming

    clock = [0.0]
    timing = LinkTiming(clock=lambda: clock[0], wall=lambda: 1e9)

    def arrive(at, turnaround=0.0002):
        clock[0] = at
        arrived = timing.arrived()
        clock[0] = at + turnaround
        timing.replied(arrived)

    for at in (0.0, 0.01, 0.02):
        arrive(at)
    for at in (0.13, 0.1305, 0.131, 0.1315):  # 110 ms quiet, then the held requests at once: queued on the way in.
        arrive(at)
    arrive(0.1415)
    arrive(0.30)  # 158.5 ms quiet and no burst: lost.
    arrive(0.31, turnaround=0.003)  # The PC took 3 ms to answer.
    summary = timing.summary()
    assert summary['requests'] == 10 and summary['span_s'] == 0.31
    assert summary['gaps_over_ms'] == {'20': 2, '50': 2, '100': 2}
    assert [(g['gap_ms'], g['burst'], g['elapsed_s']) for g in summary['largest_gaps']] == [
        (158.5, 0, 0.3),
        (110.0, 3, 0.13),
    ]
    assert summary['turnarounds_over_2ms'] == 1 and summary['slowest_turnarounds'][0]['turnaround_ms'] == 3.0
    assert summary['largest_gaps'][0]['utc'].startswith('2001-09-09T01:46:40')


def test_the_server_times_each_request(link):
    robot, server, _inputs = link
    robot.poll(), robot.poll()
    summary = server.timing.summary()
    assert summary['requests'] == 2 and 0 <= summary['turnaround_max_ms'] < 100
