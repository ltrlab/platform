"""A policy scored on layouts it has not seen: each trial its own table, bucket and block, as each generated
demonstration has (simulation.layouts), and a video of what its cameras saw.

Trial k draws its layout from [seed, k] and, as the generator does, draws again when the scripted demonstrator cannot
plan it: every trial is one the demonstrator knows how to do, so a miss is the policy's. The same seed always gives
the same layouts, so two policies are scored on the same ones. SEED is far from the generator's (1000 and up): no
demonstration was recorded on a layout a score uses.
"""

from pathlib import Path

SEED = 900_000


class TrialVideo:
    """Records every trial as a video under `directory` (data.episode_video): runner.run_trial's `recorder`."""

    def __init__(self, directory, *, hz=10.0):
        self.directory, self.hz = Path(directory), float(hz)
        self.video, self.next_at, self.still = None, 0.0, None

    def start(self, scene, plant, context, policy):
        from robot_platform.data.episode_video import Video

        self.video = Video(self.directory / f'try-{context.index:02d}.mp4', self.hz)
        self.next_at, self.still = float(scene.data.time), None

    def sample(self, scene, plant):
        if self.video is None or scene.data.time < self.next_at - 1e-9:
            return
        from robot_platform.data.episode_video import ROLES, strip

        images = scene.render(ROLES)[0]
        self.video.add(strip(images))
        self.still = images['head']
        while self.next_at <= scene.data.time + 1e-9:
            self.next_at += 1 / self.hz

    def finish(self, record):
        from robot_platform.data.episode_video import save_still

        video, self.video = self.video, None
        path = None if video is None else video.close()
        if path is None:
            return None
        save_still(self.still, path.with_suffix('.jpg'))
        record['video'] = path.name
        return path


def run_layouts(runner, policy, sampler, count, *, planner, seed=SEED, recorder=None, each=None):
    """`count` trials of `policy`, each on its own layout, as records with the layout they ran on. `planner` is the
    demonstrator whose plan makes a layout fair; `each(record)` sees each trial as it ends."""
    from .generate import draw_layout, layout_checks

    records = []
    camera = layout_checks(runner.stack, sampler.randomization)
    try:
        attempt = 0
        while len(records) < count:
            attempt += 1
            if attempt > 4 * count + 10:
                raise RuntimeError(
                    f'only {len(records)} of {count} layouts could be drawn: see {sampler.randomization.name}'
                )
            layout, _rejected = draw_layout(runner, planner, sampler, [seed, attempt], camera=camera)
            if layout is None:
                continue
            runner.use_workcell(layout.workcell)
            index = len(records)
            record = runner.run_trial(
                policy, dict(layout.cube_start, cell='layout', index=index), index, recorder=recorder
            )
            record['layout'] = dict(layout.describe(), attempt=attempt)
            records.append(record)
            runner.progress(
                f'trial {index}: {record["outcome"]}' + (f' ({record["detail"]})' if record.get('detail') else '')
            )
            if each is not None:
                each(record)
    finally:
        camera.close()
    return records
