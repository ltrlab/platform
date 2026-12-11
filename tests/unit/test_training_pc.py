"""scripts/training_pc/train_policy.py: the commands a person types, without the training environment."""

import importlib.util
from pathlib import Path
import sys

import pytest

from robot_platform.training import jobs
from robot_platform.training.store import Store

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def training(tmp_path, monkeypatch):
    """The script, its folder under tmp_path, with each job it does kept in `.did` and each module it runs in `.ran`."""
    spec = importlib.util.spec_from_file_location('train_policy', ROOT / 'scripts/training_pc/train_policy.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv('MINERVA_TRAINING', str(tmp_path))
    monkeypatch.setattr(Store, 'python', property(lambda self: Path(sys.executable)))
    module.did, module.ran = [], []
    monkeypatch.setattr(jobs, 'perform', lambda store, *asked: module.did.append(asked) or True)
    monkeypatch.setattr(module, 'environment', lambda store, *command: module.ran.append([str(p) for p in command]))
    return module


def test_a_project_and_its_steps_are_asked_for_by_name(training, tmp_path, capsys):
    assert training.main(['new', 'handoff', '--wanted', '20']) == 0 and (tmp_path / 'projects/handoff.json').is_file()
    assert '20 demonstrations from simulation' in capsys.readouterr().out
    assert training.main(['new', 'handoff']) == 1 and 'already' in capsys.readouterr().err
    assert training.main(['record', 'handoff', '--episodes', '5']) == 0
    assert training.main(['train', 'handoff', '--steps', '500', '--fresh']) == 0
    assert training.main(['score', 'handoff']) == 0
    assert training.did == [
        ('handoff', 'record', {'episodes': 5}),
        ('handoff', 'train', {'steps': 500, 'fresh': True}),
        ('handoff', 'score', {}),
    ]


def test_every_step_a_job_can_be_is_a_command_with_its_options(training):
    """What The Kitchen may start, a person may type."""
    for step in jobs.STEPS:
        args = training.parse([step, 'handoff'])
        assert args.handler is training.step and all(hasattr(args, option) for option in jobs.LIMITS[step]), step


def test_helm_opens_on_the_simulated_arms_with_the_projects_demonstrations(training, tmp_path):
    training.main(['new', 'handoff'])
    training.main(['helm', 'handoff', '--port', '8761'])
    (command,) = training.ran
    assert command[:5] == ['robot_platform', 'helm', '--sim', '--port', '8761']
    assert command[command.index('--episodes') + 1] == str(tmp_path.resolve() / 'recordings' / 'handoff')
    assert training.main(['helm', 'other']) == 1


def test_only_the_commands_that_say_so_reach_the_robot(training):
    from robot_platform.training import robot_data

    training.main(['fetch', 'real', '--session', 'live-20261210T120000Z', '--dry-run'])
    training.main(['install', 'real', '--step', '100'])
    training.main(['try', 'real', 'dropped_cube', '--pickup', '--note', 'slipped'])
    module = 'robot_platform.training.robot_data'
    assert training.ran == [
        [module, 'fetch', 'real', '--session', 'live-20261210T120000Z', '--dry-run'],
        [module, 'install', 'real', '--step', '100'],
        [module, 'try', 'real', 'dropped_cube', '--note', 'slipped', '--pickup'],
    ]
    assert {'fetch', 'inspect', 'install', 'try'} == set(robot_data.DO)
    assert not set(robot_data.DO) & set(jobs.STEPS)  # Nothing The Kitchen starts is one of them.
