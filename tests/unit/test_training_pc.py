"""Training on the simulation PC (scripts/training_pc): the commands it runs, without the training environment."""

import importlib.util
import json
from pathlib import Path

import pytest

from robot_platform.evaluation.__main__ import parser as evaluation_parser

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def training(tmp_path, monkeypatch):
    """The script, with its folder under tmp_path and every command it would run kept in `.ran`."""
    spec = importlib.util.spec_from_file_location('train_policy', ROOT / 'scripts/training_pc/train_policy.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv('MINERVA_TRAINING', str(tmp_path))
    module.ran = []
    monkeypatch.setattr(module, 'run', lambda *command, env=None: module.ran.append([str(part) for part in command]))
    (tmp_path / 'datasets/handoff/meta').mkdir(parents=True)
    (tmp_path / 'datasets/handoff/meta/info.json').write_text(json.dumps({'fps': 15}), encoding='utf-8')
    return module


def checkpoint(tmp_path, name, step):
    folder = tmp_path / 'checkpoints' / name / 'checkpoints' / step
    folder.mkdir(parents=True)
    return folder


def test_the_newest_checkpoint_is_the_highest_step_and_never_lerobots_link(training, tmp_path):
    for step in ('010000', '100000', '020000', 'last'):
        checkpoint(tmp_path, 'handoff', step)
    assert training.newest_checkpoint('handoff').name == '100000'
    with pytest.raises(SystemExit, match='train it'):
        training.newest_checkpoint('other')


def test_training_never_starts_over_a_run_and_resumes_from_its_newest_checkpoint(training, tmp_path):
    assert training.main(['train', 'handoff', '--steps', '500']) == 0
    (command,) = training.ran
    assert command[2] == 'train' and '--steps=500' in command and '--save_freq=500' in command
    assert f'--dataset.root={tmp_path.resolve() / "datasets" / "handoff"}' in command
    for step in ('000250', '000500'):
        checkpoint(tmp_path, 'handoff', step)
    with pytest.raises(SystemExit, match='add --resume'):
        training.main(['train', 'handoff'])
    training.main(['train', 'handoff', '--resume'])
    config = tmp_path.resolve() / 'checkpoints/handoff/checkpoints/000500/pretrained_model/train_config.json'
    assert f'--config_path={config}' in training.ran[-1] and '--resume=true' in training.ran[-1]


def test_a_check_saves_under_a_name_training_refuses(training, tmp_path):
    kept = checkpoint(tmp_path, 'handoff', '010000')
    earlier = checkpoint(tmp_path, 'handoff-untrained', '000000')
    training.main(['check', 'handoff'])
    (command,) = training.ran
    assert command[2] == 'check' and command[-1].endswith('handoff-untrained')
    assert kept.is_dir() and not earlier.exists()  # It clears only what an earlier check saved.
    with pytest.raises(SystemExit, match='pick another name'):
        training.main(['train', 'handoff-untrained', '--dataset', 'handoff'])


def test_the_score_is_an_evaluation_as_the_demonstrations_were_recorded(training):
    """The evaluator's own command line takes it, with the generator's grippers, cameras and bench."""
    command = training.score_command('handoff', '0,3')
    scored = evaluation_parser().parse_args(command[2:])
    recorded = evaluation_parser().parse_args(['generate', '--episodes', '1'])
    assert (scored.camera_size, scored.visual_mode) == (recorded.camera_size, recorded.visual_mode)
    assert scored.grippers == 'driven' and (ROOT / scored.workcell).is_file() and scored.trials == '0,3'
    assert scored.policy.startswith('lerobot:')
