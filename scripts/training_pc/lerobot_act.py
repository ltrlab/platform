"""LeRobot's own training on this PC, run by train_policy.py in the environment its `setup` builds.

    lerobot_act.py train <LeRobot options>    lerobot.scripts.train, as it is
    lerobot_act.py check <LeRobot options>    all it does but change a weight
    lerobot_act.py start <dataset> <policy>   write where the demonstrations began into the packaged policy

LeRobot marks a run's newest checkpoint with a symbolic link, which Windows refuses an ordinary user, and would end
the training at its first checkpoint. Nothing needs the link: train_policy.py finds the newest by its step.

`train` says how it is getting on in lines a program reads, `@train {"step": 100, "loss": 8.1}`, and drops the
optimizer's state (two thirds of a saved copy) from each copy once a newer one is whole: only the newest is ever
trained on from.
"""

import json
import logging
from pathlib import Path
import shutil
import sys
import time

from lerobot.common.utils import train_utils

make_link = train_utils.update_last_checkpoint


def update_last_checkpoint(checkpoint_dir):
    try:
        make_link(checkpoint_dir)
    except OSError as exc:
        print(f'no `last` link to the checkpoint ({exc})', flush=True)
    newest = Path(checkpoint_dir)
    if (newest / 'pretrained_model').is_dir() and (newest / 'training_state').is_dir():
        for older in newest.parent.iterdir():
            if older.name.isdigit() and int(older.name) < int(newest.name):
                shutil.rmtree(older / 'training_state', ignore_errors=True)


class Progress(logging.Handler):
    """The trainer logs its metrics as one object (MetricsTracker): say its step and loss for a program to read."""

    def emit(self, record):
        tracker = record.msg
        if hasattr(tracker, 'steps') and 'loss' in (getattr(tracker, 'metrics', None) or {}):
            values = tracker.to_dict()
            print('@train ' + json.dumps({'step': values['steps'], 'loss': round(values['loss'], 5)}), flush=True)


def check(cfg, batches=40, warm=15):
    import torch
    from lerobot.common.datasets.factory import make_dataset
    from lerobot.common.optim.factory import make_optimizer_and_scheduler
    from lerobot.common.policies.factory import make_policy
    from lerobot.common.utils.random_utils import set_seed

    cfg.validate()
    set_seed(cfg.seed)
    dataset = make_dataset(cfg)
    print(f'dataset: {dataset.num_episodes} demonstrations, {dataset.num_frames} frames', flush=True)
    policy = make_policy(cfg=cfg.policy, ds_meta=dataset.meta)
    before = {name: value.detach().clone() for name, value in policy.named_parameters()}
    print(f'policy: {sum(p.numel() for p in policy.parameters()) / 1e6:.1f} M parameters', flush=True)
    optimizer, scheduler = make_optimizer_and_scheduler(cfg, policy)
    loader = torch.utils.data.DataLoader(
        dataset,
        num_workers=cfg.num_workers,
        batch_size=cfg.batch_size,
        shuffle=True,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
    )
    policy.train()
    started, times = time.perf_counter(), []
    for index, batch in enumerate(loader):
        batch = {k: v.to(cfg.policy.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        with torch.autocast('cuda', enabled=bool(cfg.policy.use_amp)):
            loss, _ = policy.forward(batch)
        loss.backward()  # The gradients, for their memory and time; no optimizer step ever takes them.
        value = loss.item()
        finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in policy.parameters())
        optimizer.zero_grad()
        times.append(time.perf_counter() - started)
        started = time.perf_counter()
        if index % 10 == 0:
            print(f'batch {index}: loss {value:.2f}, {times[-1]:.2f} s', flush=True)
        if not finite or value != value:
            raise SystemExit('the loss or a gradient is not a finite number')
        if index + 1 == batches:
            break
    # One optimizer step at a learning rate of zero: it moves no weight, and gives the checkpoint a state to resume from.
    rates = [group['lr'] for group in optimizer.param_groups]
    for group in optimizer.param_groups:
        group['lr'] = 0.0
    policy.forward(batch)[0].backward()
    optimizer.step()
    optimizer.zero_grad()
    for group, rate in zip(optimizer.param_groups, rates):
        group['lr'] = rate
    if any(not torch.equal(before[name], value) for name, value in policy.named_parameters()):
        raise SystemExit('a weight changed: this check must train nothing')
    print(f'GPU memory at its peak: {torch.cuda.max_memory_reserved() / 2**30:.1f} GB', flush=True)
    if len(times) > warm:  # The first batches wait for the loader's workers to start, then run on what they queued.
        pace = sum(times[warm:]) / len(times[warm:])
        print(f'{pace:.2f} s a step, so {cfg.steps} steps take about {cfg.steps * pace / 3600:.1f} h', flush=True)
    folder = train_utils.get_step_checkpoint_dir(cfg.output_dir, cfg.steps, 0)
    train_utils.save_checkpoint(folder, 0, cfg, policy, optimizer, scheduler)
    update_last_checkpoint(folder)
    step, _, _ = train_utils.load_training_state(folder, optimizer, scheduler)  # As --resume reads it.
    print(f'an untrained checkpoint, step {step}, saved and read back: {folder}', flush=True)


def start(dataset, policy):
    import pyarrow.parquet
    from robot_platform.data.lerobot_policy import typical_start, validate_meta

    rows = [
        pyarrow.parquet.ParquetFile(path)
        .read_row_group(0, columns=['observation.state'])['observation.state'][0]
        .as_py()
        for path in sorted(Path(dataset).glob('data/*/episode_*.parquet'))
    ]
    path = Path(policy) / 'minerva_policy.json'
    meta = json.loads(path.read_text(encoding='utf-8'))
    meta = validate_meta(dict(meta, start_pose=typical_start(rows)))
    path.write_text(json.dumps(meta, indent=1) + '\n', encoding='utf-8')
    print(f'starts as {len(rows)} demonstrations did: {[round(v, 2) for v in meta["start_pose"]]}')


def main():
    command = sys.argv.pop(1) if len(sys.argv) > 1 else None
    if command == 'start':
        return start(*sys.argv[1:])
    train_utils.update_last_checkpoint = update_last_checkpoint  # Before lerobot.scripts.train imports it.
    from lerobot.common.utils.utils import init_logging
    from lerobot.configs import parser
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.scripts.train import train

    init_logging()
    if command == 'train':
        logging.getLogger().addHandler(Progress())
        train()
    elif command == 'check':
        # LeRobot's parser reads the options into what the function's annotation names.
        def checked(cfg: TrainPipelineConfig):
            check(cfg)

        parser.wrap()(checked)()
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
