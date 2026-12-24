"""An episode's recorded commands as the loop's target: the playback clock, interpolation, the end and rewinding."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from robot_platform.data.task_capture import TaskEpisodeWriter
from robot_platform.teleop.episode_source import SPEEDS, EpisodeSource, validate_control, validate_request

NAMES = tuple(f'{side}_arm_j{k}' for side in ('left', 'right') for k in range(1, 7)) + ('left_gripper', 'right_gripper')
ROSTER = NAMES + ('head_pan', 'head_tilt')  # An episode records the whole robot.


def source(speed=1.0):
    # Two joints moving 0 -> 1 rad over 2 s, recorded at 0.5 s.
    times = [10.0, 10.5, 11.0, 11.5, 12.0]
    return EpisodeSource(('a', 'b'), times, [[t - 10, -(t - 10)] for t in times], speed=speed, episode='s/e')


def positions(rows):
    return [round(row['position'], 6) for row in rows]


def test_the_clock_runs_only_while_following_and_engage_aligns_to_the_current_frame():
    episode = source()
    assert positions(episode.target('HOLD', 100.0)) == [0.0, 0.0]  # Enabled: the first frame, to align to.
    assert positions(episode.target('ENGAGING', 100.4)) == [0.0, 0.0]  # Aligning: the clock waits.
    assert positions(episode.target('TELEOP', 101.0)) == [0.0, 0.0]  # First following cycle: no jump.
    assert positions(episode.target('TELEOP', 101.25)) == [0.25, -0.25]  # Interpolated between recorded frames.
    assert positions(episode.target('HOLD', 102.0)) == [0.25, -0.25]  # Paused: the clock stops.
    assert positions(episode.target('ENGAGING', 103.0)) == [0.25, -0.25]  # Engage aligns to where it stopped.
    episode.target('TELEOP', 104.0)
    rows = episode.target('TELEOP', 104.5)
    assert positions(rows) == [0.75, -0.75] and {row['name'] for row in rows} == {'a', 'b'}
    assert all(row['sampled_at'] == 104.5 for row in rows)


def test_every_target_is_a_new_sample_and_the_end_holds_the_last_frame():
    episode = source(speed=0.5)
    sequences = []
    for i in range(30):
        rows = episode.target('TELEOP', 200.0 + i * 0.25)
        sequences.append(rows[0]['sequence'])
    assert sequences == sorted(set(sequences))  # Never a repeated sample: the lifecycle counts those as misses.
    assert episode.finished and episode.finished_at == pytest.approx(204.0)  # 2 s of episode at 0.5x from 200 s.
    assert positions(episode.target('TELEOP', 300.0)) == [2.0, -2.0]  # Held, never extrapolated.
    snap = episode.snapshot()
    assert (snap['time_s'], snap['duration_s'], snap['frame'], snap['frames'], snap['finished']) == (
        2.0,
        2.0,
        4,
        5,
        True,
    )
    episode.rewind()
    assert not episode.finished and positions(episode.target('HOLD', 301.0)) == [0.0, 0.0]


def test_speeds_and_episodes_are_checked():
    for speed in (0, 0.05, 1.01, 2.0, float('nan'), '1'):
        with pytest.raises(ValueError, match='Replay runs at'):
            EpisodeSource(('a',), [0.0, 1.0], [[0.0], [1.0]], speed=speed)
    with pytest.raises(ValueError, match='at least two frames'):
        EpisodeSource(('a', 'b'), [0.0, 1.0], [[0.0], [1.0]])
    with pytest.raises(ValueError, match='must increase'):
        EpisodeSource(('a',), [0.0, 1.0, 1.0], [[0.0], [1.0], [2.0]])
    with pytest.raises(ValueError, match='finite'):
        EpisodeSource(('a',), [0.0, 1.0], [[0.0], [float('inf')]])
    assert validate_request({'episode': 'live-20261022T100000Z/task_episode_' + 'a' * 32}) == {
        'kind': 'episode',
        'episode': 'live-20261022T100000Z/task_episode_' + 'a' * 32,
        'speed': 1.0,
        'play': False,
        'loop': 'off',
        'playlist': [],
    }
    assert validate_request({'episode': 's/e', 'speed': 0.3})['speed'] == 0.3  # Any speed from 0.1x to 1x.
    assert validate_request({'episode': 's/e', 'play': True, 'loop': 'list', 'playlist': ['s/e', 's/f']})[
        'playlist'
    ] == ['s/e', 's/f']
    for bad in (
        {'speed': 1},
        {'episode': 's/e', 'speed': 4},
        {'episode': 'nested/s/e'},
        {'episode': 's/'},
        {'episode': 's/e', 'x': 1},
        {'episode': 's/e', 'play': 'yes'},
        {'episode': 's/e', 'loop': 'forever'},
        {'episode': 's/e', 'loop': 'list'},
        {'episode': 's/e', 'loop': 'list', 'playlist': ['a/b/c']},
        {'episode': 's/e', 'loop': 'episode', 'playlist': ['s/e']},
        [],
    ):
        with pytest.raises(ValueError):
            validate_request(bad)
    assert SPEEDS == (0.1, 0.25, 0.5, 0.75, 1.0)


def test_a_pause_stops_the_clock_a_seek_pauses_where_it_lands_and_the_speed_changes_as_it_plays():
    source = EpisodeSource(('a',), [0.0, 1.0, 2.0], [[0.0], [1.0], [2.0]], speed=1.0)
    source.target('TELEOP', 10.0)
    source.target('TELEOP', 10.5)
    assert source.t == pytest.approx(0.5)
    source.paused = True
    source.target('TELEOP', 11.0)
    assert source.t == pytest.approx(0.5)  # Paused: the arms hold the frame while the lifecycle follows.
    source.paused = False
    source.target('TELEOP', 11.1)  # The clock picks up from this cycle, never catching up the paused time.
    source.target('TELEOP', 11.3)
    assert source.t == pytest.approx(0.7)
    source.set_speed(0.25)
    source.target('TELEOP', 11.7)
    assert source.t == pytest.approx(0.8)
    with pytest.raises(ValueError, match='Replay runs at'):
        source.set_speed(1.5)
    source.seek(1.75)
    assert source.paused and source.t == 1.75 and source.snapshot()['paused'] is True
    assert source.target('ENGAGING', 12.0)[0]['position'] == pytest.approx(1.75)  # Aligning: the clock waits.
    source.seek(99.0)
    assert source.t == 2.0 and not source.finished  # Kept within the episode; the end is reached by playing.
    for bad in (float('nan'), '1', None):
        with pytest.raises(ValueError, match='seek names a time'):
            source.seek(bad)


def test_replay_changes_are_checked():
    assert validate_control({'action': 'play'}) == {'action': 'play'}
    assert validate_control({'action': 'seek', 'time_s': 3}) == {'action': 'seek', 'time_s': 3.0}
    assert validate_control({'action': 'speed', 'speed': 0.75}) == {'action': 'speed', 'speed': 0.75}
    assert validate_control({'action': 'episode', 'episode': 's/e'}) == {'action': 'episode', 'episode': 's/e'}
    assert validate_control({'action': 'loop', 'loop': 'episode'}) == {
        'action': 'loop',
        'loop': 'episode',
        'playlist': [],
    }
    for bad in (
        {},
        {'action': 'rewind'},
        {'action': 'play', 'speed': 1},
        {'action': 'seek', 'time_s': -1},
        {'action': 'seek'},
        {'action': 'speed', 'speed': 3},
        {'action': 'episode', 'episode': '../x'},
        {'action': 'loop', 'loop': 'list', 'playlist': []},
        {'action': 'loop', 'loop': 'list', 'playlist': ['s/e'] * 501},
    ):
        with pytest.raises(ValueError):
            validate_control(bad)


def test_an_episode_is_read_for_the_loop_in_its_own_process(tmp_path, capsys):
    from robot_platform.teleop import episode_source

    assert episode_source.main([str(tmp_path / 'missing.hdf5'), 'a']) == 1
    assert capsys.readouterr().err.strip()


def record(directory, frames, *, finish=True):
    writer = TaskEpisodeWriter(
        directory, ROSTER, {'data_source': 'real', 'camera_roles': ['head']}, hz=15.0, max_pending=64
    )
    for i in range(frames):
        writer.append(
            q=[j + i / 100 for j in range(16)],
            qcmd=[j + i / 100 + 0.001 for j in range(16)],
            source_time=10.0 + i / 15,
            scene_time=None,
            images={'head': np.zeros((4, 6, 3), np.uint8)},
            camera_times={'head': 10.0 + i / 15 - 0.01},
            task_state={'i': i},
            authority='human',
        )
    if finish:
        return Path(writer.finish())
    import time

    deadline = time.monotonic() + 10.0
    while writer.status()['written_frames'] < frames and time.monotonic() < deadline:
        time.sleep(0.01)
    writer.abort('test')
    writer.wait_closed(timeout=5.0)
    return Path(writer.partial_path)


def test_a_recorded_episode_drives_the_receivers_joints_in_their_order(tmp_path):
    path = record(tmp_path / 'episodes', 10)
    right = tuple(name for name in NAMES if name.startswith('right'))  # A one-arm receiver.
    episode = EpisodeSource.load(path, right, episode='x/y')
    rows = episode.target('HOLD', 1.0)
    assert [row['name'] for row in rows] == list(right)
    assert positions(rows) == [round(NAMES.index(name) + 0.001, 6) for name in right]  # Its qcmd, by name.
    assert episode.duration == pytest.approx(9 / 15)
    head = EpisodeSource.load(path, ('head_tilt', 'head_pan'))  # The neck's columns, by name.
    assert positions(head.target('HOLD', 1.0)) == [15.001, 14.001]
    with pytest.raises(ValueError, match='has no waist'):
        EpisodeSource.load(path, NAMES + ('waist',))
    partial = record(tmp_path / 'partial', 5, finish=False)
    with pytest.raises(ValueError, match='Only a complete episode'):
        EpisodeSource.load(partial, NAMES)
    with h5py.File(path, 'r') as f:  # The recorded commands, not the measured positions.
        assert np.allclose(f['observations/qcmd'][0], [j + 0.001 for j in range(16)])


def test_an_episode_goes_back_to_the_loop_as_raw_numbers_not_text(tmp_path, capsysbinary):
    # A JSON parse of a replay's next episode held the loop's interpreter (2026-12-21): the loop's process now gets
    # float64 bytes, read back over them with no parse of each value.
    from robot_platform.teleop import episode_source

    directory = tmp_path / 'live-20261221T000000Z' / 'episodes'
    record(directory, 6)
    path = next(directory.glob('*.hdf5'))
    names = ['left_arm_j1', 'right_gripper']
    assert episode_source.main([str(path), ','.join(names)]) == 0
    data = capsysbinary.readouterr().out
    head = data.split(b'\n', 1)[0]
    assert json.loads(head) == {'frames': 6, 'joints': 2} and len(data) == len(head) + 1 + 8 * 6 * 3
    times, positions = episode_source.decode(data)
    expected_times, expected_positions = EpisodeSource.read(path, names)
    assert np.array_equal(times, expected_times) and np.array_equal(positions, expected_positions)
    with pytest.raises(ValueError, match='cut short'):
        episode_source.decode(data[:-8])


def test_a_playlist_is_read_in_one_process_each_episode_or_its_error_in_order(tmp_path, capsysbinary):
    from robot_platform.teleop import episode_source

    directory = tmp_path / 'live-20261221T000000Z' / 'episodes'
    record(directory, 5)
    record(directory, 7)
    paths = sorted(directory.glob('*.hdf5'))
    names = ['left_arm_j1', 'right_gripper']
    files = [str(paths[0]), str(tmp_path / 'missing.hdf5'), str(paths[1])]
    assert episode_source.main(['--many', ','.join(names), *files]) == 0
    first, missing, second = episode_source.decode_many(capsysbinary.readouterr().out)
    assert isinstance(missing, str) and missing
    for (times, positions), path in ((first, paths[0]), (second, paths[1])):
        expected_times, expected_positions = EpisodeSource.read(path, names)
        assert np.array_equal(times, expected_times) and np.array_equal(positions, expected_positions)
