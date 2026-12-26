"""Export Minerva's kept demonstrations (task capture formats 8 and 9) to a LeRobot dataset for ACT and pi0/pi0.5 fine-tuning.

LeRobot dataset format v2.1, the version openpi pins (lerobot 0cf864870cf29f4738d3ade893e6fd13fbd7cdb5): run it where
that LeRobot is installed, beside the episodes copied off the robot (docs/data/DATASET_PIPELINE.md):

    python -m robot_platform.data.lerobot_export --evidence ~/minerva-episodes --out datasets/minerva-handoff \\
        --repo-id minerva/handoff [--joints left,right] [--fps 15] [--task TEXT] [--include-unreviewed]
        [--pre-takeover-s 1] [--min-stretch-s 0.5] [--hold-out 10] [--dry-run]

Each episode, as recorded:
  - Only complete episodes reviewed Keep in Replay (the session's reviews.jsonl), unless --include-unreviewed.
  - A teleop episode's span runs from the first to the last row a human drove with a valid action (`authority`
    'human' and `action_valid`): the terminal row has no next command. A row inside the span that is not both refuses
    the episode.
  - A policy session's episode (policy corrections, helm.teleop: every row the policy's or a correction) keeps the
    stretches the policy drove and the ones the operator corrected (corrected_stretches): each a run of rows one of
    them drove while the arms followed, and each its own LeRobot episode, in recorded order. The holds and the
    alignments to the next driver between them are left out, so no exported episode jumps across them. A policy
    stretch the operator took over from loses its last --pre-takeover-s, where the policy went wrong.
  - A generated demonstration (`robot_platform.evaluation generate`: data_source simulation, collection_mode
    scripted_demonstrator) is kept whole, as the demonstrator's one stretch. Its rows say authority 'policy', but no
    policy session recorded it: nothing held the arms or took over, and the generator kept it only because the
    scene's own events called it a success.
  - Resampled onto a fixed grid of `fps` by the robot-clock timestamps (`timestamps/telem`): each grid time takes the
    latest recorded frame at or before it, so nothing comes from the future. A grid time more than 2.5 periods after
    its frame (two dropped frames in a row) is a gap in the recording and refuses the episode.
  - observation.state = qpos and action = actions (the next commanded position), both in receiver motor radians:
    every recorded joint in the episode's own order, or with --joints the joints it names, picked by name and in the
    robot definition's order. observation.images.<role> per camera, as stored (HxWx3 uint8).
  - Format 9 (16 axes: both arms, both grippers and the neck) adds, when every exported row has it for the exported
    joints: observation.effort (the motors' measured effort, N m), observation.velocity (rad/s) and
    observation.head_camera_pose (the head camera's [x, y, z, qx, qy, qz, qw] in the robot frame). docs/data/EPISODE_FORMAT.md
--joints takes names or groups of the robot definition (robots/definitions/minerva.json): `left,right` is both arms and
their grippers, the 14 axes policy mode drives, from a format 8 or a format 9 episode alike.
Episodes with different joints, cameras, image sizes or extra features are never mixed in one dataset: format 8
recorded the arms alone (14 axes), format 9 the whole robot (16). Nor are the robot's and the simulation's.
A sidecar meta/minerva_provenance.json records each exported episode's source, hash, review, span and who drove it.

The selection and resampling need only numpy and h5py; LeRobot is imported only to write.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

# No hardcoded fallback task prompt: recordings without a language_instruction must receive an explicit --task
# (ISO/IEC 5259 label-provenance guard against silently mislabelling a new campaign with an old task).
TASK = ''
MAX_TASK_LEN = 500
FORMATS = (8, 9)
# Format 9's extra observations: (LeRobot feature, episode dataset, validity mask, width, names or None for the joints).
EXTRAS = (
    ('observation.effort', 'observations/torques', 'observations/torque_valid', None, None),
    ('observation.velocity', 'observations/qvel', 'observations/qvel_valid', None, None),
    (
        'observation.head_camera_pose',
        'observations/head_camera_pose',
        'timestamps/head_valid',
        7,
        ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'],
    ),
)
MAX_GAP_PERIODS = 2.5  # One dropped camera frame (a two-period gap) passes; two in a row refuse the episode.
CORRECTED = ('policy', 'correction')  # Who drives a policy session's frames (helm.teleop._capture_label).
GENERATED = ('simulation', 'scripted_demonstrator')  # A generated episode's data_source and collection_mode.
PRE_TAKEOVER_S = 1.0  # A policy stretch the operator took over from loses its last second: where it went wrong.
MIN_STRETCH_S = 0.5  # A kept stretch shorter than this (after that) is left out.


class ExportError(ValueError):
    pass


def _text(value):
    if isinstance(value, bytes):
        return value.decode(errors='replace')
    return value.item() if hasattr(value, 'item') else value


def clean_task(value):
    """Normalize a language task instruction to one bounded line of text, or '' when empty."""
    if value is None:
        return ''
    if not isinstance(value, str):
        raise ExportError('task instruction must be text')
    cleaned = ' '.join(value.split())
    if len(cleaned) > MAX_TASK_LEN:
        raise ExportError(f'task instruction exceeds {MAX_TASK_LEN} characters')
    return cleaned


def joint_modality_group(name):
    """Semantic modality group of one robot joint name, for Isaac GR00T's modality.json."""
    for prefix, group in (
        ('left_arm', 'left_arm'),
        ('left_gripper', 'left_gripper'),
        ('right_arm', 'right_arm'),
        ('right_gripper', 'right_gripper'),
        ('head_', 'head'),
        ('neck_', 'head'),
        ('lift', 'lift'),
        ('torso_', 'lift'),
        ('waist_', 'waist'),
        ('base_', 'base'),
        ('wheel_', 'base'),
    ):
        if name == prefix or name.startswith(prefix):
            return group
    return name


def modality_slices(joints):
    """Contiguous (group, start, end) slices partitioning `joints` for modality.json and GR00T client/server mapping."""
    joints = tuple(joints)
    if not joints:
        raise ExportError('modality requires at least one joint')
    runs = []
    for index, joint in enumerate(joints):
        group = joint_modality_group(joint)
        if runs and runs[-1][0] == group:
            runs[-1] = (group, runs[-1][1], index + 1)
        else:
            runs.append((group, index, index + 1))
    groups = [group for group, _start, _end in runs]
    if len(set(groups)) != len(groups):
        return tuple((joint, index, index + 1) for index, joint in enumerate(joints))
    return tuple(runs)


def modality(joints, roles):
    """Isaac GR00T `meta/modality.json` mapping flat LeRobot v2.1 state/action arrays, camera videos and task text."""
    slices = modality_slices(joints)
    return {
        'state': {group: {'start': start, 'end': end} for group, start, end in slices},
        'action': {group: {'start': start, 'end': end, 'absolute': True} for group, start, end in slices},
        'video': {role: {'original_key': f'observation.images.{role}'} for role in roles},
        'annotation': {'human.action.task_description': {'original_key': 'task_index'}},
    }


def resolve_joints(spec, robot='minerva'):
    """The joints `spec` names (a comma-separated string, or a list, of joint and group names of the robot's
    definition), once each, in the definition's order."""
    from robot_platform.robots import load_robot

    definition = load_robot(robot)
    items = [item.strip() for item in (spec.split(',') if isinstance(spec, str) else spec) if item.strip()]
    if not items:
        raise ExportError('--joints names no joint')
    chosen = set()
    for item in items:
        if item in definition.groups:
            chosen.update(definition.groups[item])
        elif item in definition.joint_names:
            chosen.add(item)
        else:
            raise ExportError(
                f'{item!r} is neither a joint nor a group of {definition.name}: '
                f'groups {", ".join(definition.groups)}; joints {", ".join(definition.joint_names)}'
            )
    return tuple(name for name in definition.joint_names if name in chosen)


def read_episode(path, joints=None):
    """An episode's arrays and identity, images left in the file: {'joints', 'recorded_joints', 'roles',
    'image_shape', 'telem', 'qpos', 'actions', 'action_valid', 'authority', 'lifecycle', 'complete', 'collected_at',
    'language_instruction', 'data_source', 'generated'}.
    `joints`: the joints to export, picked from the recording by name (resolve_joints); None for every recorded joint
    in its recorded order. A recording without one of them is refused.
    `lifecycle`: a policy session's lifecycle state for each row, from its task state; None for any other episode.
    `generated`: whether the simulator's scripted demonstrator recorded it (evaluation.generate)."""
    import h5py
    import numpy as np

    with h5py.File(path, 'r') as f:
        attrs = f.attrs
        version = int(_text(attrs.get('format_version', 0)) or 0)
        if version not in FORMATS:
            raise ExportError(f'{path.name}: format {version}, not a task capture format {FORMATS}')
        recorded = [name for name in str(_text(attrs.get('minerva_joints', ''))).split(',') if name]
        joints = recorded if joints is None else list(joints)
        missing = [name for name in joints if name not in recorded]
        if missing:
            raise ExportError(f'{path.name}: recorded no {", ".join(missing)} (it has {", ".join(recorded)})')
        columns = [recorded.index(name) for name in joints]
        roles = json.loads(_text(attrs.get('camera_roles', '[]')))
        shapes = {role: tuple(f[f'observations/images/{role}'].shape[1:]) for role in roles}
        if len(set(shapes.values())) != 1:
            raise ExportError(f'{path.name}: cameras of different sizes {shapes}')
        authority = [_text(value) for value in f['authority'][:]]
        source = _text(attrs.get('data_source'))
        metadata = json.loads(_text(attrs.get('metadata_json', '{}')))
        generated = (source, metadata.get('collection_mode')) == GENERATED
        lifecycle = None
        if not generated and authority and set(authority) <= set(CORRECTED):
            lifecycle = [json.loads(_text(value)).get('lifecycle') for value in f['task_state'][:]]
        extras = {}
        for name, dataset, mask, width, _names in EXTRAS:
            if dataset in f and mask in f:
                values, valid = np.asarray(f[dataset][:], dtype=np.float32), np.asarray(f[mask][:], dtype=bool)
                if width is None:  # One value per joint: the exported joints' columns, and only their validity.
                    values = values[:, columns]
                    valid = valid[:, columns] if valid.ndim > 1 else valid
                extras[name] = (values, valid.all(axis=-1) if valid.ndim > 1 else valid)
        return dict(
            joints=joints,
            recorded_joints=recorded,
            roles=roles,
            image_shape=next(iter(shapes.values())),
            version=version,
            extras=extras,
            telem=np.asarray(f['timestamps/telem'][:], dtype=np.float64),
            qpos=np.asarray(f['observations/qpos'][:], dtype=np.float32)[:, columns],
            actions=np.asarray(f['actions'][:], dtype=np.float32)[:, columns],
            action_valid=np.asarray(f['action_valid'][:], dtype=bool),
            authority=authority,
            lifecycle=lifecycle,
            complete=bool(_text(attrs.get('complete', False))),
            collected_at=_text(attrs.get('collected_at')),
            language_instruction=_text(attrs.get('language_instruction', '')) or '',
            data_source=source,
            generated=generated,
        )


def usable_span(action_valid, authority, driver='human'):
    """(first, last) row a human (or `driver`) drove with a valid action; every row between must be both."""
    good = [bool(valid) and who == driver for valid, who in zip(action_valid, authority)]
    if not any(good):
        raise ExportError(f'no row with a {driver}-driven valid action')
    first, last = good.index(True), len(good) - 1 - good[::-1].index(True)
    bad = [i for i in range(first, last + 1) if not good[i]]
    if bad:
        raise ExportError(f'rows {bad[:5]} inside the span are not {driver}-driven with a valid action')
    return first, last


def corrected_stretches(
    telem, action_valid, authority, lifecycle, *, pre_takeover_s=PRE_TAKEOVER_S, min_stretch_s=MIN_STRETCH_S
):
    """A policy session's kept stretches, in recorded order: [{'first', 'last', 'authority', 'trimmed_s'}].
    - A stretch is a run of rows one driver drove (the policy, or the operator's correction) while the arms followed:
      the row and the next one, whose command is the row's action, both in Teleop, and a valid action. The holds, and
      the alignments to the next driver after them, are left out.
    - The operator took over from a policy stretch when a correction comes after it, before the policy drives again:
      its last pre_takeover_s is where the policy went wrong, and is left out (trimmed_s says how much).
    - A stretch shorter than min_stretch_s after that is left out."""
    n = len(authority)

    def drives(i, who):
        return (
            i + 1 < n
            and bool(action_valid[i])
            and authority[i] == who
            and who in CORRECTED
            and lifecycle[i] == 'TELEOP'
            and lifecycle[i + 1] == 'TELEOP'
        )

    runs, i = [], 0
    while i < n:
        who = authority[i]
        if not drives(i, who):
            i += 1
            continue
        last = i
        while drives(last + 1, who):
            last += 1
        runs.append((i, last, who))
        i = last + 1
    stretches = []
    for index, (first, last, who) in enumerate(runs):
        end, trimmed = last, 0.0
        policy_again = next((run[0] for run in runs[index + 1 :] if run[2] == 'policy'), n)
        if who == 'policy' and 'correction' in authority[last + 1 : policy_again]:
            cut = telem[last] - pre_takeover_s
            while end >= first and telem[end] > cut:
                end -= 1
            trimmed = float(telem[last] - telem[max(end, first)])
        if end < first or telem[end] - telem[first] < min_stretch_s:
            continue
        stretches.append(dict(first=first, last=end, authority=who, trimmed_s=round(trimmed, 3)))
    return stretches


def resample(telem, first, last, fps):
    """The source row for each time on a fixed grid from telem[first] to telem[last]: the latest at or before it."""
    import numpy as np

    span = float(telem[last] - telem[first])
    grid = telem[first] + np.arange(int(math.floor(span * fps + 1e-9)) + 1) / fps
    rows = np.searchsorted(telem[first : last + 1], grid, side='right') - 1 + first
    lag = grid - telem[rows]
    if lag.max() > MAX_GAP_PERIODS / fps:
        at = int(lag.argmax())
        raise ExportError(
            f'a gap of {lag.max() * 1000:.0f} ms at {grid[at] - telem[first]:.2f} s: '
            f'over {MAX_GAP_PERIODS} periods of {fps} fps'
        )
    return rows


def features(joints, roles, image_shape, extras=()):
    """The LeRobot features of one dataset: state and action in the episodes' joint order, a video per camera, and
    the format 9 extras every episode has (EXTRAS)."""
    vector = {'dtype': 'float32', 'shape': (len(joints),), 'names': list(joints)}
    result = {'observation.state': dict(vector), 'action': dict(vector)}
    for name, _dataset, _mask, width, names in EXTRAS:
        if name in extras:
            result[name] = dict(vector) if width is None else {'dtype': 'float32', 'shape': (width,), 'names': names}
    for role in roles:
        result[f'observation.images.{role}'] = {
            'dtype': 'video',
            'shape': tuple(image_shape),
            'names': ['height', 'width', 'channels'],
        }
    return result


def complete_extras(episode, rows):
    """The format 9 extras every one of the grid's `rows` has: no NaN, nothing filled in."""
    return tuple(
        name
        for name, _dataset, _mask, _width, _names in EXTRAS
        if name in episode['extras'] and bool(episode['extras'][name][1][rows].all())
    )


def agent_outcomes(session_dir):
    """{episode filename: latest outcome dict} from a session's agent-episodes.jsonl, or {} when absent."""
    path = Path(session_dir) / 'agent-episodes.jsonl'
    if not path.is_file():
        return {}
    latest = {}
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        ep = row.get('episode')
        if isinstance(ep, str) and ep.strip():
            latest[Path(ep).name] = row
    return latest


def plan_episode(
    path,
    fps,
    *,
    joints=None,
    pre_takeover_s=PRE_TAKEOVER_S,
    min_stretch_s=MIN_STRETCH_S,
    include_agent_outcomes=False,
):
    """What one episode exports as: its identity and its stretches, each a span and its grid rows (a teleop
    episode's one human span, a generated one's demonstrator's, a policy session's corrected_stretches, or an
    outcome-verified agent success when `include_agent_outcomes=True`), or an ExportError."""
    episode = read_episode(path, joints)
    if not episode['complete']:
        raise ExportError(f'{path.name}: the recording did not finish')
    if episode['lifecycle'] is not None:
        if None in episode['lifecycle']:
            raise ExportError(f'{path.name}: a policy episode whose rows do not all say their lifecycle state')
        stretches = corrected_stretches(
            episode['telem'],
            episode['action_valid'],
            episode['authority'],
            episode['lifecycle'],
            pre_takeover_s=pre_takeover_s,
            min_stretch_s=min_stretch_s,
        )
        if not stretches:
            raise ExportError(f'{path.name}: no stretch the policy or a correction drove for {min_stretch_s:g} s')
        for stretch in stretches:
            stretch['rows'] = resample(episode['telem'], stretch['first'], stretch['last'], fps)
        rows = [int(row) for stretch in stretches for row in stretch['rows']]
        return dict(episode, path=path, stretches=stretches, exported_extras=complete_extras(episode, rows))
    if episode['authority'] and set(episode['authority']) == {'agent'}:
        if not include_agent_outcomes:
            # Helm's agent drove it (helm.agent): recorded for trying things, never a human demonstration by default.
            raise ExportError(f'{path.name}: an agent drove this episode (Helm MCP); it is not a human demonstration')
        session_dir = path.parent.parent if path.parent.name == 'episodes' else path.parent
        outcome_row = agent_outcomes(session_dir).get(path.name)
        outcome = (outcome_row or {}).get('outcome')
        if outcome != 'success':
            raise ExportError(
                f'{path.name}: agent episode outcome is {outcome!r} (only logged "success" outcomes export)'
            )
        first, last = usable_span(episode['action_valid'], episode['authority'], 'agent')
        rows = resample(episode['telem'], first, last, fps)
        return dict(
            episode,
            path=path,
            first=first,
            last=last,
            rows=rows,
            agent_outcome='success',
            exported_extras=complete_extras(episode, rows),
            stretches=[dict(first=first, last=last, authority='agent', trimmed_s=0.0, rows=rows)],
        )
    # The generator marks its rows authority 'policy' (evaluation.generate): the demonstrator's, not a policy session's.
    driver = 'policy' if episode['generated'] else 'human'
    first, last = usable_span(episode['action_valid'], episode['authority'], driver)
    who = 'demonstrator' if episode['generated'] else 'human'
    rows = resample(episode['telem'], first, last, fps)
    return dict(
        episode,
        path=path,
        first=first,
        last=last,
        rows=rows,
        exported_extras=complete_extras(episode, rows),
        stretches=[dict(first=first, last=last, authority=who, trimmed_s=0.0, rows=rows)],
    )


def frames(plan, task, rows=None):
    """LeRobot frames for one planned episode (or the grid `rows` of one of its stretches), images read one source
    row at a time."""
    import h5py

    with h5py.File(plan['path'], 'r') as f:
        images = {role: f[f'observations/images/{role}'] for role in plan['roles']}
        cached = (None, None)
        for row in plan['rows'] if rows is None else rows:
            row = int(row)
            if cached[0] != row:  # A repeated row (a grid finer than the recording) reads its images once.
                cached = (row, {role: images[role][row] for role in plan['roles']})
            frame = {'observation.state': plan['qpos'][row], 'action': plan['actions'][row], 'task': task}
            frame.update({name: plan['extras'][name][0][row] for name in plan['exported_extras']})
            frame.update({f'observation.images.{role}': image for role, image in cached[1].items()})
            yield frame


def select(evidence, *, include_unreviewed=False):
    """The episodes to export, oldest first: (path, review) for each complete one reviewed Keep (or not reviewed at
    all, with include_unreviewed), never one reviewed Discard. Reviews come from Replay's reviews.jsonl."""
    from robot_platform.helm.episode_worker import Episodes, resolve_episode

    root = Path(evidence).expanduser().resolve()
    chosen = []
    for entry in Episodes(root).list():
        verdict = (entry.get('review') or {}).get('verdict')
        if entry['partial'] or not entry['complete'] or entry.get('error'):
            continue
        if verdict == 'keep' or (include_unreviewed and verdict is None):
            chosen.append((resolve_episode(root, f'{entry["session"]}/{entry["name"]}'), entry.get('review')))
    return sorted(chosen, key=lambda item: item[0].stat().st_mtime)


def plan(
    evidence,
    fps,
    *,
    joints=None,
    include_unreviewed=False,
    include_agent_outcomes=False,
    require_privacy_cleared=False,
    pre_takeover_s=PRE_TAKEOVER_S,
    min_stretch_s=MIN_STRETCH_S,
):
    """(plans, refused): each selected episode planned, or refused with its reason. Mixed rosters are refused; with
    `joints` (read_episode) the roster is the exported joints, so episodes recorded in other orders or with more
    joints can share one dataset."""
    plans, refused = [], []
    for path, review in select(evidence, include_unreviewed=include_unreviewed):
        if require_privacy_cleared and (review or {}).get('privacy_cleared') is not True:
            refused.append((path, 'missing privacy_cleared: true attestation in reviews.jsonl'))
            continue
        try:
            planned = plan_episode(
                path,
                fps,
                joints=joints,
                pre_takeover_s=pre_takeover_s,
                min_stretch_s=min_stretch_s,
                include_agent_outcomes=include_agent_outcomes,
            )
        except ExportError as exc:
            refused.append((path, str(exc)))
            continue
        planned['review'] = review
        if plans and planned['data_source'] != plans[0]['data_source']:
            refused.append(
                (
                    path,
                    f"data_source {planned['data_source']}, and the first episode's is {plans[0]['data_source']}: "
                    'export the robot and the simulation as their own datasets',
                )
            )
            continue
        key = ('joints', 'roles', 'image_shape', 'exported_extras')
        if plans and tuple(planned[k] for k in key) != tuple(plans[0][k] for k in key):
            refused.append(
                (
                    path,
                    'different joints, cameras, image size or extra features from the first episode: '
                    'export them as their own dataset',
                )
            )
            continue
        plans.append(planned)
    return plans, refused


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def hold_out(plans, every):
    """(the plans to train on, those kept back): one in `every`, spread over the recordings in order, so that the
    same ones stay back when more are recorded after them. With fewer than `every` none is."""
    if every is None:
        return list(plans), []
    if type(every) is not int or every < 2:
        raise ExportError('--hold-out keeps back one recording in 2 or more')
    kept = [planned for index, planned in enumerate(plans) if index % every != every - 1]
    return kept, [planned for index, planned in enumerate(plans) if index % every == every - 1]


def in_memory():
    """LeRobot's dataset, but an episode's pictures wait in memory for its videos. LeRobot writes each to a file of its
    own and reads it back twice, and a virus scanner looks at every one: three quarters of the time an export took."""
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import patch

    from lerobot.common.datasets import compute_stats, lerobot_dataset  # openpi's pinned revision: format v2.1

    class InMemory(lerobot_dataset.LeRobotDataset):
        pictures = None

        def _save_image(self, image, fpath):
            if self.pictures is None:
                self.pictures = {}
            self.pictures[str(fpath)] = image

        def save_episode(self, *args, **kwargs):
            read = lambda path, dtype, channel_first: self.pictures[str(path)].transpose(2, 0, 1)  # noqa: E731
            with patch.object(compute_stats, 'load_image_as_numpy', read):
                super().save_episode(*args, **kwargs)
            self.pictures = None

        def encode_episode_videos(self, episode_index):
            paths = {key: self.root / self.meta.get_video_file_path(episode_index, key) for key in self.meta.video_keys}

            def encode(key):
                first = self._get_image_file_path(episode_index=episode_index, image_key=key, frame_index=0).parent
                ours = [image for path, image in self.pictures.items() if Path(path).parent == first]
                encode_video(ours, paths[key], self.fps)

            with ThreadPoolExecutor(len(paths)) as pool:
                list(pool.map(encode, paths))
            return {key: str(path) for key, path in paths.items()}

    return InMemory


def encode_video(images, path, fps):
    """`images` (height, width, 3) as the video LeRobot's encode_video_frames makes of them."""
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), 'w') as output:
        stream = output.add_stream('libsvtav1', fps, options={'g': '2', 'crf': '30'})
        stream.pix_fmt = 'yuv420p'
        stream.height, stream.width = images[0].shape[:2]
        for image in images:
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format='rgb24')):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def episode_task(planned, task=TASK, *, override_task=False, require_recorded_task=False):
    """The task a planned episode's frames are labelled with: the one recorded with it (the operator's words in Helm,
    or the generator's), else `task`, for a recording that named none."""
    name = planned['path'].name if 'path' in planned else 'episode'
    recorded = clean_task(planned.get('language_instruction', ''))
    default = clean_task(task)
    if override_task and require_recorded_task:
        raise ExportError('--override-task and --require-recorded-task cannot be used together')
    if override_task:
        if not default:
            raise ExportError('--override-task requires a non-empty --task')
        return default
    if require_recorded_task and not recorded:
        raise ExportError(f'{name}: recorded no language_instruction')
    chosen = recorded or default
    if not chosen:
        raise ExportError(f'{name}: recorded no language_instruction and --task is empty')
    return chosen


def write(
    plans,
    out,
    repo_id,
    fps,
    task=TASK,
    *,
    create=None,
    held_out=(),
    override_task=False,
    require_recorded_task=False,
):
    """Write the planned episodes as one LeRobot dataset under `out`, with the provenance and modality sidecars: a
    LeRobot episode for each stretch (a teleop episode has one; a policy session's has one per stretch the policy or a
    correction drove), its provenance saying which recorded rows it came from and who drove them. Each is labelled with
    its own recorded task (episode_task); `task` labels those recorded without one."""
    if not plans:
        raise ExportError('nothing to export: no episode is kept for training')
    resolved_tasks = [
        episode_task(planned, task, override_task=override_task, require_recorded_task=require_recorded_task)
        for planned in plans
    ]
    if create is None:
        create = in_memory().create
    out = Path(out)
    first = plans[0]
    dataset = create(
        repo_id=repo_id,
        fps=fps,
        root=out,
        robot_type='minerva',
        features=features(first['joints'], first['roles'], first['image_shape'], first['exported_extras']),
        use_videos=True,
    )
    provenance = []
    for number, (planned, ep_task) in enumerate(zip(plans, resolved_tasks), start=1):
        digest = _sha256(planned['path'])
        for stretch in planned['stretches']:
            rows = stretch['rows']
            for frame in frames(planned, ep_task, rows):
                dataset.add_frame(frame)
            dataset.save_episode()
            provenance.append(
                dict(
                    episode_index=len(provenance),
                    source=f'{planned["path"].parent.parent.name}/{planned["path"].stem}',
                    sha256=digest,
                    recorded_joints=planned['recorded_joints'],
                    collected_at=planned['collected_at'],
                    data_source=planned['data_source'],
                    review=planned['review'],
                    task=ep_task,
                    source_span=[int(stretch['first']), int(stretch['last'])],
                    source_rows=int(stretch['last'] - stretch['first'] + 1),
                    frames=len(rows),
                    repeated_rows=int(len(rows) - len(set(int(r) for r in rows))),
                    authority=stretch['authority'],
                    trimmed_s=stretch['trimmed_s'],
                    **({'agent_outcome': planned['agent_outcome']} if planned.get('agent_outcome') else {}),
                )
            )
        print(f'wrote demonstration {number} of {len(plans)}', flush=True)
    meta = out / 'meta'
    meta.mkdir(parents=True, exist_ok=True)
    (meta / 'modality.json').write_text(
        json.dumps(modality(first['joints'], first['roles']), indent=2) + '\n',
        encoding='utf-8',
    )
    (meta / 'minerva_provenance.json').write_text(
        json.dumps(
            dict(
                fps=fps,
                task=task,  # For the recordings that named no task of their own.
                tasks=sorted(set(resolved_tasks)),
                format=f'minerva task capture {first["version"]} -> LeRobot v2.1',
                state='qpos',
                action='actions',
                extras=list(first['exported_extras']),
                joints=first['joints'],
                cameras=first['roles'],
                episodes=provenance,
                # Recordings kept out of the dataset, to check a policy on what it never saw.
                held_out=[
                    dict(
                        source=f'{planned["path"].parent.parent.name}/{planned["path"].stem}',
                        sha256=_sha256(planned['path']),
                        collected_at=planned['collected_at'],
                    )
                    for planned in held_out
                ],
            ),
            indent=1,
        )
        + '\n',
        encoding='utf-8',
    )
    return dataset


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python -m robot_platform.data.lerobot_export',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--evidence',
        required=True,
        help="a copy of ~/minerva/evidence (live-*/episodes, reviews), or a generated run's folder",
    )
    parser.add_argument('--out', help='the dataset directory to create (must not exist)')
    parser.add_argument('--repo-id', default='minerva/handoff')
    parser.add_argument('--fps', type=int, default=15)
    parser.add_argument(
        '--task',
        default=TASK,
        help='the task for recordings that named none (each recording that named one is labelled with its own)',
    )
    parser.add_argument(
        '--override-task',
        action='store_true',
        help='write --task for every episode, replacing each recording language_instruction',
    )
    parser.add_argument(
        '--require-recorded-task',
        action='store_true',
        help='refuse any episode that recorded an empty language_instruction',
    )
    parser.add_argument(
        '--joints',
        help='joints or groups of the robot definition to export, comma-separated (left,right: both arms and their '
        'grippers); default every recorded joint',
    )
    parser.add_argument('--include-unreviewed', action='store_true', help='also export episodes not yet reviewed')
    parser.add_argument(
        '--include-agent-outcomes',
        action='store_true',
        help='also export agent-driven episodes logged with outcome "success" in agent-episodes.jsonl',
    )
    parser.add_argument(
        '--require-privacy-cleared',
        action='store_true',
        help='refuse episodes whose reviews.jsonl entry does not carry privacy_cleared: true (ISO/IEC 27701)',
    )
    parser.add_argument(
        '--pre-takeover-s',
        type=float,
        default=PRE_TAKEOVER_S,
        help='seconds left out before each take over from the policy (policy sessions)',
    )
    parser.add_argument(
        '--min-stretch-s',
        type=float,
        default=MIN_STRETCH_S,
        help='the shortest policy or correction stretch kept (policy sessions)',
    )
    parser.add_argument(
        '--hold-out',
        type=int,
        metavar='N',
        help='keep one recording in N out of the dataset and list it in the provenance, to check a policy on',
    )
    parser.add_argument('--dry-run', action='store_true', help='show what would be exported; needs no LeRobot')
    args = parser.parse_args(argv)
    if not 1 <= args.fps <= 60:
        parser.error('--fps is 1 to 60')
    if not (0 <= args.pre_takeover_s <= 10 and 0 <= args.min_stretch_s <= 60):
        parser.error('--pre-takeover-s is 0 to 10 s and --min-stretch-s 0 to 60 s')
    try:
        joints = None if args.joints is None else resolve_joints(args.joints)
    except ExportError as exc:
        parser.error(str(exc))
    plans, refused = plan(
        args.evidence,
        args.fps,
        joints=joints,
        include_unreviewed=args.include_unreviewed,
        include_agent_outcomes=args.include_agent_outcomes,
        require_privacy_cleared=args.require_privacy_cleared,
        pre_takeover_s=args.pre_takeover_s,
        min_stretch_s=args.min_stretch_s,
    )
    try:
        plans, held_out = hold_out(plans, args.hold_out)
    except ExportError as exc:
        parser.error(str(exc))
    for planned in held_out:
        print(f'held out {planned["path"].parent.parent.name}/{planned["path"].stem}')
    for planned in plans:
        for stretch in planned['stretches']:
            rows = stretch['rows']
            who = '' if stretch['authority'] == 'human' else f' {stretch["authority"]}'
            trimmed = f', {stretch["trimmed_s"]:g} s before the take over left out' if stretch['trimmed_s'] else ''
            print(
                f'export {planned["path"].parent.parent.name}/{planned["path"].stem}:{who} rows {stretch["first"]}-'
                f'{stretch["last"]} -> {len(rows)} frames at {args.fps} fps '
                f'({len(rows) / args.fps:.1f} s, {len(rows) - len(set(rows.tolist()))} repeated{trimmed})'
            )
    tasks = {}
    try:
        for planned in plans:
            named = episode_task(
                planned,
                args.task,
                override_task=args.override_task,
                require_recorded_task=args.require_recorded_task,
            )
            tasks[named] = tasks.get(named, 0) + 1
    except ExportError as exc:
        print(exc, file=sys.stderr)
        return 1
    for named, count in sorted(tasks.items()):
        own = '' if any(planned.get('language_instruction') == named for planned in plans) else ' (--task)'
        print(f'task{own}: "{named}", {count} recording{"" if count == 1 else "s"}')
    for path, reason in refused:
        print(f'refused {path.parent.parent.name}/{path.stem}: {reason}', file=sys.stderr)
    if args.dry_run:
        return 0
    if not args.out:
        parser.error('--out is required unless --dry-run')
    if Path(args.out).exists():
        parser.error(f'{args.out} exists: LeRobot creates the dataset directory itself')
    try:
        write(
            plans,
            args.out,
            args.repo_id,
            args.fps,
            args.task,
            held_out=held_out,
            override_task=args.override_task,
            require_recorded_task=args.require_recorded_task,
        )
    except ExportError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(
        f'wrote {sum(len(planned["stretches"]) for planned in plans)} episodes from {len(plans)} recordings '
        f'to {args.out}'
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
