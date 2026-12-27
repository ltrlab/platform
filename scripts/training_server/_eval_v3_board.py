"""Live evaluation board, watcher, and status helpers for eval_v3.py."""

"""Closed-loop evaluation of the train-v3 Minerva checkpoints on held-out randomized layouts, with the repo's harness.

Every piece that decides an outcome is the repository's (tree-9ebb37b): evaluation.runner.TrialRunner.run_trial (the
native receiver, the armplant joints, driven grippers, the contact scene and its own events), the generator's layout
draw (simulation.layouts.LayoutSampler with the v3 randomization file, generate.layout_checks and generate.draw_layout
with the scripted demonstrator planning each draw, so every evaluation layout is one the demonstrator could do),
policies.MinervaCheckpointPolicy and report.build_report. `python -m robot_platform.evaluation run` draws no layouts,
so this file wires them together, runs a few trial workers on GPU 1, and adds a finer stage ladder, videos and a
TensorBoard scalar.

The checkpoint runs as the laptop's v2 evaluation ran it (scratchpad simproof.checkpoint): on the GPU, one predicted
row per recorded frame (action_dt 1/15 s, the episodes' record rate, not the harness default 50 ms), half a chunk per
inference with RTC, from the mean of the largest cluster of the training episodes' start poses (within 0.1 rad on every
joint) instead of the checkpoint's ready_pose, which averages left J5's +pi and -pi branches into a pose no episode had.

    eval_v3.py layouts [--n 30] [--seed 9000]        draw the held-out layouts once (eval/v3/layouts.json)
    eval_v3.py layouts --from eval/v3/layouts.json   the same draws on another tree (its look drawn last, same geometry)
    eval_v3.py run --policy demonstrator|<checkpoint.pt> --out DIR [--workers 2] [--video] [--limit N]
    eval_v3.py watch                                 tmux eval-v3: epoch 5 now, each new epoch, then the final best
    eval_v3.py status

Another suite (v3.1: its checkpoints on the room-look layouts) sets EVAL_TREE, EVAL_DIR, EVAL_CKPT_DIR, EVAL_TB,
EVAL_TRAIN_LOG and EVAL_TRAIN_SESSION; EVAL_LAYOUTS_FROM (redraw another suite's layouts on this tree),
EVAL_DEMONSTRATOR (reuse a demonstrator run on the same geometry) and EVAL_BASELINES (name=checkpoint,... evaluated once
each, shown as references). Unset, everything is v3's.
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time

S = Path(os.environ.get('AIZEE_SIM', Path.home() / 'aizee-sim'))
TREE = Path(os.environ.get('EVAL_TREE') or S / 'tree-9ebb37b')
TRAIN_SRC = S / 'train-0a4d8ef'
WORKCELL = TREE / 'config/devices/simulation/minerva-production-01-workcell.json'
RANDOMIZATION = TREE / 'config/devices/simulation/minerva-production-01-randomization.json'
CKPT = Path(os.environ.get('EVAL_CKPT_DIR') or S / 'ckpt/train-v3')
EVAL = Path(os.environ.get('EVAL_DIR') or S / 'eval/v3')
LAYOUTS = EVAL / 'layouts.json'
TB = Path(os.environ.get('EVAL_TB') or S / 'tb/train-v3-eval')
PYTHON = S / '.venv-eval/bin/python'
TRAIN_LOG = Path(os.environ.get('EVAL_TRAIN_LOG') or S / 'logs/train-v3.log')
TRAIN_SESSION = (os.environ.get('EVAL_TRAIN_SESSION') or 'train-v3').replace('.', '_')  # tmux's own spelling
LAYOUTS_FROM = os.environ.get('EVAL_LAYOUTS_FROM') or None
DEMONSTRATOR = Path(os.environ.get('EVAL_DEMONSTRATOR') or EVAL / 'demonstrator')
BASELINES = dict(item.split('=', 1) for item in (os.environ.get('EVAL_BASELINES') or '').split(',') if '=' in item)
GPU = '1'
HZ = 15.0  # The episodes' record rate: one chunk row per recorded frame.
TIMEOUT_S = 90.0  # Scene seconds per trial (generation: 70; the laptop's v2 evaluation: 90).
SEED = 9000  # Held out: generation drew layouts from [1000 + 100 k, attempt] (k the worker).
LADDER = ('reached', 'grasped', 'lifted', 'handed_over', 'over_bucket', 'released', 'in_bucket')
MIN_AVAILABLE_GB = 8.0  # Leave this much memory free on the shared box.
GB_PER_WORKER = 6.5  # A checkpoint worker peaked at 6.3 GB resident while loading (smoke test, 2026-10-18).
STAGGER_S = 45  # Workers start this far apart, so their loading peaks do not coincide.

ENV = {
    'PYTHONPATH': f'{TREE / "src"}:{TRAIN_SRC}',
    'ROBOT_CONTROL_HARNESS': str(S / 'bin/control_harness'),
    'ROBOT_COLLISION_LIBRARY': str(S / 'bin/librobot_collision.so'),
    'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
    'CUDA_VISIBLE_DEVICES': GPU,
    'MUJOCO_GL': 'egl',
    'MUJOCO_EGL_DEVICE_ID': GPU,
    'PYOPENGL_PLATFORM': 'egl',
    'OMP_NUM_THREADS': '2',
    'OPENBLAS_NUM_THREADS': '1',
    'MKL_NUM_THREADS': '1',
    'NUMEXPR_NUM_THREADS': '1',
    'TMPDIR': str(S / 'tmp'),
    'PYTHONUNBUFFERED': '1',
}
os.environ.update(ENV)  # Before mujoco or torch is imported: EGL and CUDA on GPU 1 only.
sys.path[:0] = [str(TREE / 'src'), str(TRAIN_SRC)]


def log(*parts):
    print(time.strftime('%H:%M:%S'), *parts, flush=True)


def plain(value):
    import numpy as np

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (Path, tuple, set)):
        return str(value) if isinstance(value, Path) else list(value)
    raise TypeError(f'not JSON: {type(value).__name__}')


def run_config(timeout_s=TIMEOUT_S):
    from robot_platform.evaluation.generate import APPEARANCE
    from robot_platform.evaluation.grid import GridSpec
    from robot_platform.evaluation.runner import RunConfig
    from robot_platform.simulation.workcell import resolve

    # As generation ran (gen-v3): 320x240 CAD views, driven grippers; the head camera stands where each layout puts it,
    # so the look varies lights, colours and the wrist cameras only. The grid only carries the seed here.
    grid = GridSpec.for_workcell(resolve(str(WORKCELL)), nx=6, ny=5, seed=SEED, jitter=1.0, yaw=0.785398, nominal=False)
    return RunConfig(
        plant='armplant',
        timeout_s=timeout_s,
        grid=grid,
        plant_seed=9,
        camera_size=(320, 240),
        visual_mode='cad',
        workcell=str(WORKCELL),
        grippers='driven',
        disturbance_seed=SEED,
        appearance=dict(APPEARANCE, cameras=('left_wrist', 'right_wrist')),
    )


def runner(directory, timeout_s=TIMEOUT_S):
    from robot_platform.evaluation.plants import derive_stack
    from robot_platform.evaluation.runner import TrialRunner

    return TrialRunner(
        run_config(timeout_s),
        stack=derive_stack(profile='minerva-teleop-direct.json'),
        directory=directory,
        progress=log,
    )


def start_mode(starts, within=0.1):
    """The mean of the largest cluster of start poses (within `within` rad of each other on every joint), and its
    size."""
    import numpy as np

    starts = np.asarray(starts, dtype=float)
    near = (np.abs(starts[:, None, :] - starts[None, :, :]).max(axis=2) < within).sum(axis=1)
    centre = starts[int(np.argmax(near))]
    members = np.abs(starts - centre).max(axis=1) < within
    return starts[members].mean(axis=0), int(members.sum())


class Board:
    """eval/... scalars per epoch in the suite's own TensorBoard run (EVAL_TB): each checkpoint's once, and each
    reference's rate (the demonstrator's, every baseline's) at that epoch once it exists."""

    def __init__(self):
        self.state_path = EVAL / 'tb_written.json'
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self.writer = None

    def _writer(self):
        if self.writer is None:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(TB))
        return self.writer

    def add(self, key, epoch, summary, references):
        if f'ckpt:{key}' not in self.state:
            w, s = self._writer(), summary['success']
            w.add_scalar('eval/success_rate', s['rate'], epoch)
            w.add_scalar('eval/success_wilson95_low', s['wilson95'][0], epoch)
            w.add_scalar('eval/success_wilson95_high', s['wilson95'][1], epoch)
            for stage, value in summary['stage_ladder'].items():
                w.add_scalar(f'eval_stages/{stage}', value['rate'], epoch)
            if summary['time_to_success_s']['mean'] is not None:
                w.add_scalar('eval/mean_time_to_success_s', summary['time_to_success_s']['mean'], epoch)
            w.flush()
            self.state[f'ckpt:{key}'] = epoch
        for name, reference in references.items():
            tag = 'demo' if name == 'demonstrator' else f'ref:{name}'
            if reference and f'{tag}:{epoch}' not in self.state:
                w = self._writer()
                w.add_scalar(f'eval/{name}_success_rate', reference['success']['rate'], epoch)
                w.flush()
                self.state[f'{tag}:{epoch}'] = reference['success']['rate']
        self.state_path.write_text(json.dumps(self.state, indent=1) + chr(10))


def evaluate_checkpoint(path, out, workers):
    command = [
        str(PYTHON),
        str(Path(__file__).resolve()),
        'run',
        '--policy',
        str(path),
        '--out',
        str(out),
        '--workers',
        str(workers),
        '--video',
    ]
    return subprocess.run(command, env=dict(os.environ, **ENV)).returncode


def summary_of(out):
    path = Path(out) / 'summary.json'
    return json.loads(path.read_text()) if path.exists() else None


def watch(args):
    from eval_v3 import draw_layouts, redraw_layouts, stable, training_done

    if not LAYOUTS.exists():
        if LAYOUTS_FROM:
            log(f'drawing the layouts of {LAYOUTS_FROM} again on {TREE.name}')
            redraw_layouts(LAYOUTS_FROM, LAYOUTS)
        else:
            log(f'drawing {args.n} held-out layouts from seed {SEED}')
            draw_layouts(args.n, SEED, LAYOUTS)
    demo = None
    if summary_of(DEMONSTRATOR) is None and DEMONSTRATOR.parent == EVAL:
        log('demonstrator reference: starting (1 worker, alongside)')
        demo = subprocess.Popen(
            [
                str(PYTHON),
                str(Path(__file__).resolve()),
                'run',
                '--policy',
                'demonstrator',
                '--out',
                str(DEMONSTRATOR),
                '--workers',
                '1',
            ],
            env=dict(os.environ, **ENV),
        )
    elif DEMONSTRATOR.parent != EVAL:
        log(f'demonstrator reference: {DEMONSTRATOR} (same geometry; the demonstrator does not see the look)')
    board = Board()
    references = lambda: {
        'demonstrator': summary_of(DEMONSTRATOR),  # noqa: E731
        **{name: summary_of(EVAL / name) for name in BASELINES},
    }
    finals, tries = set(), {}

    def attempt(path, out, label):
        if summary_of(out) is not None or tries.get(label, 0) >= 2 or not path.exists() or not stable(path):
            return
        tries[label] = tries.get(label, 0) + 1
        log(f'evaluating {label} (try {tries[label]})')
        log(f'{label}: exit {evaluate_checkpoint(path, out, args.workers)}')

    while True:
        for name, checkpoint in BASELINES.items():
            attempt(Path(checkpoint), EVAL / name, name)
        for path in sorted(CKPT.glob('minerva_epoch_*.pt')):
            attempt(path, EVAL / path.stem, path.name)
        if demo is not None and demo.poll() is not None:
            log(f'demonstrator reference: exit {demo.returncode}')
            demo = None
        for out in sorted(EVAL.glob('minerva_*')):
            summary = summary_of(out)
            if summary and summary.get('epoch'):
                board.add(out.name, summary['epoch'], summary, references())
        pending = [
            p.name
            for p in CKPT.glob('minerva_epoch_*.pt')
            if summary_of(EVAL / p.stem) is None and tries.get(p.name, 0) < 2
        ]
        pending += [name for name in BASELINES if summary_of(EVAL / name) is None and tries.get(name, 0) < 2]
        if training_done() and not pending:
            best = CKPT / 'minerva_best.pt'
            if best.exists() and 'best' not in finals and stable(best):
                finals.add('best')
                import torch

                epoch = int(torch.load(best, map_location='cpu', weights_only=False, mmap=True)['epoch']) + 1
                if summary_of(EVAL / f'minerva_epoch_{epoch:04d}') is None:
                    out = EVAL / f'minerva_best_epoch_{epoch:04d}'
                    log(f'final: minerva_best.pt is epoch {epoch}; evaluating it')
                    evaluate_checkpoint(best, out, args.workers)
                    summary = summary_of(out)
                    if summary:
                        summary['epoch'] = epoch
                        (out / 'summary.json').write_text(json.dumps(summary, indent=1) + chr(10))
                        board.add(out.name, epoch, summary, references())
                else:
                    log(f'final: minerva_best.pt is epoch {epoch}, already evaluated')
            if demo is None:
                log('all checkpoints evaluated; done')
                return 0
        time.sleep(120)


def status(args):
    rows = []
    outs = (
        ([DEMONSTRATOR] + sorted(p for p in EVAL.iterdir() if p.is_dir() and p != DEMONSTRATOR))
        if EVAL.exists()
        else []
    )
    for out in outs:
        path = out / 'summary.json'
        if not path.exists():
            shards = sum(len(p.read_text().splitlines()) for p in out.glob('shard-*.jsonl')) if out.exists() else 0
            if shards or out.name.startswith('minerva_'):
                rows.append(f'{out.name:28s} running or pending ({shards} trials recorded)')
            continue
        s = json.loads(path.read_text())
        rate, (low, high) = s['success']['rate'], s['success']['wilson95']
        ladder = ' '.join(f'{k}={v["count"]}' for k, v in s['stage_ladder'].items())
        ttc = s['time_to_success_s']['mean']
        rows.append(
            f'{out.name:28s} success {s["success"]["count"]}/{s["trials"]["counted"]} = {rate:.0%} '
            f'[{low:.0%}-{high:.0%}]  mean time {"-" if ttc is None else f"{ttc:.1f} s"}  {ladder}  '
            f'failures {s["failures"]}  trips {s.get("receiver_trips")}  videos {s["videos"]}'
        )
    print(chr(10).join(rows) if rows else 'nothing evaluated yet')
    return 0
