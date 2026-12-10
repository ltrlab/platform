"""A replayed episode's own scene: the workcell, the cube and the grippers it was recorded with, or nothing guessed."""

from dataclasses import replace
import json

import h5py
import pytest

from robot_platform.simulation.recorded_scene import cube_pose, recorded_scene
from robot_platform.simulation.workcell import SYNTHETIC, resolve

CUBE = {'cube_position': [0.25, -0.36, 0.5], 'cube_quaternion': [0.9659258, 0.0, 0.0, 0.2588190]}


def episode(path, states=(CUBE, {}), **metadata):
    with h5py.File(path, 'w') as f:
        f.attrs['metadata_json'] = json.dumps(metadata)
        f['task_state'] = [json.dumps(state) for state in states]
    return path


def test_a_simulated_episode_gives_its_workcell_its_cube_and_its_grippers(tmp_path):
    workcell = replace(SYNTHETIC, name='another bench', bucket_yaw=0.2)
    drives = {'left_gripper': {'inertia': 0.002}, 'right_gripper': {'inertia': 0.002}}
    scene = {'workcell': workcell.describe(), 'gripper_drives': drives}
    recorded = recorded_scene(episode(tmp_path / 'driven.hdf5', data_source='simulation', scene=scene))
    assert resolve(recorded['workcell']) == workcell and recorded['grippers'] == drives
    assert recorded['cube'] == {
        'position': tuple(CUBE['cube_position']),
        'quaternion': tuple(CUBE['cube_quaternion']),
    }
    posed = dict(scene, gripper_drives=None)  # helm --sim's own recordings: the jaws were posed.
    path = episode(tmp_path / 'posed.hdf5', data_source='simulation', scene=posed)
    assert recorded_scene(path)['grippers'] is None


def test_an_episode_that_does_not_say_gives_nothing(tmp_path):
    scene = {'workcell': SYNTHETIC.describe()}
    # A robot's recording, a simulated one without its cube, and one without its workcell.
    for k, (states, metadata) in enumerate(
        (
            (({'i': 0},), {'data_source': 'real'}),
            ((CUBE,), {'data_source': 'real', 'scene': scene}),
            (({'success': False},), {'data_source': 'simulation', 'scene': scene}),
            ((CUBE,), {'data_source': 'simulation'}),
        )
    ):
        assert recorded_scene(episode(tmp_path / f'{k}.hdf5', states, **metadata)) is None


def test_a_recorded_scene_that_cannot_be_used_is_refused(tmp_path):
    def read(name, cube=CUBE, **workcell):
        scene = {'workcell': dict(SYNTHETIC.describe(), **workcell)}
        return recorded_scene(episode(tmp_path / name, (cube,), data_source='simulation', scene=scene))

    with pytest.raises(ValueError, match='not one this version reads'):
        read('newer.hdf5', new_field=1)
    with pytest.raises(ValueError):
        read('table.hdf5', table_top=-1.0)
    with pytest.raises(ValueError, match='placed by its position'):
        read('no-turn.hdf5', dict(CUBE, cube_quaternion=None))
    with pytest.raises(OSError):
        recorded_scene(tmp_path / 'missing.hdf5')


def test_a_cubes_pose_is_a_place_and_a_turn():
    good = {'position': [0.1, 0.2, 0.3], 'quaternion': [1, 0, 0, 0]}
    assert cube_pose(good) == {'position': (0.1, 0.2, 0.3), 'quaternion': (1.0, 0.0, 0.0, 0.0)}
    for bad in (
        {},
        dict(good, position=[0.1, 0.2]),
        dict(good, position=[0.1, 0.2, float('nan')]),
        dict(good, quaternion=[1, 1, 0, 0]),
        dict(good, quaternion='north'),
    ):
        with pytest.raises(ValueError):
            cube_pose(bad)
