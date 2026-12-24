"""A policy scored on layouts of its own (evaluation.layout_trials), without a simulator: which layouts, and what is kept."""

from types import SimpleNamespace

import pytest

from robot_platform.evaluation import generate, layout_trials
from robot_platform.evaluation.__main__ import parser
from robot_platform.evaluation.runner import RunConfig


class Runner:
    """Plans and runs whatever it is given: each trial's layout kept in `.ran`."""

    def __init__(self):
        self.stack, self.ran, self.said, self.workcell = {}, [], [], None

    def use_workcell(self, workcell):
        self.workcell = workcell

    def run_trial(self, policy, pose, index, recorder=None):
        self.ran.append((index, self.workcell, dict(pose)))
        return {'trial': index, 'outcome': 'success' if policy == 'good' else 'timeout'}

    def progress(self, line):
        self.said.append(line)


@pytest.fixture
def layouts(monkeypatch):
    """Every third drawn layout is one the demonstrator cannot do."""
    asked = []

    def draw(runner, planner, sampler, seed, camera=None):
        asked.append((planner, tuple(seed)))
        if seed[1] % 3 == 0:
            return None, []
        start = {'x': float(seed[1]), 'y': 0.0, 'yaw': 0.0}
        return SimpleNamespace(workcell=f'cell {seed[1]}', cube_start=start, describe=lambda: {'seed': list(seed)}), []

    monkeypatch.setattr(generate, 'draw_layout', draw)
    monkeypatch.setattr(generate, 'layout_checks', lambda stack, randomization: SimpleNamespace(close=lambda: None))
    return SimpleNamespace(asked=asked, sampler=SimpleNamespace(randomization=SimpleNamespace(name='any')))


def test_each_try_has_a_layout_of_its_own_that_the_demonstrator_can_do(layouts):
    runner, ended = Runner(), []
    records = layout_trials.run_layouts(
        runner, 'good', layouts.sampler, 4, planner='demonstrator', each=lambda record: ended.append(record['trial'])
    )
    assert [cell for _, cell, _ in runner.ran] == ['cell 1', 'cell 2', 'cell 4', 'cell 5']
    assert [record['trial'] for record in records] == ended == [0, 1, 2, 3]
    assert [record['layout']['attempt'] for record in records] == [1, 2, 4, 5]
    assert {planner for planner, _ in layouts.asked} == {'demonstrator'}  # Fair to the policy: never its own plan.
    assert runner.said[0] == 'trial 0: success'


def test_two_policies_are_scored_on_the_same_layouts(layouts):
    runs = []
    for policy in ('good', 'bad'):
        runner = Runner()
        layout_trials.run_layouts(runner, policy, layouts.sampler, 3, planner='demonstrator')
        runs.append(runner.ran)
    assert runs[0] == runs[1]


def test_layouts_that_can_never_be_done_end_the_score(layouts, monkeypatch):
    monkeypatch.setattr(generate, 'draw_layout', lambda *a, **k: (None, []))
    with pytest.raises(RuntimeError, match='only 0 of 3 layouts'):
        layout_trials.run_layouts(Runner(), 'good', layouts.sampler, 3, planner='demonstrator')


def test_a_policy_is_asked_again_as_often_as_the_run_says():
    assert RunConfig().describe()['replan_s'] is None
    assert RunConfig(replan_s=0.2).describe()['replan_s'] == 0.2
    for wrong in (0, -1, float('nan'), 100):
        with pytest.raises(ValueError, match='replan_s'):
            RunConfig(replan_s=wrong)
    args = parser().parse_args(
        ['run', '--policy', 'hold_still', '--replan', '0.2', '--randomize', 'file', '--layouts', '7']
    )
    assert (args.replan, args.layouts, args.video) == (0.2, 7, False)
