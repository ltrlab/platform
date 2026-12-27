# What the training PC reports

The training PC holds the demonstrations, the datasets, the training and the scores
([scripts/training_pc](../../scripts/training_pc/README.md)). `train_policy.py serve` gives what is there as JSON, so a
page elsewhere can show it: The Kitchen's **Policies** page reads it. The server
(`src/robot_platform/training/report_server.py`) knows the files; the page knows only this.

- It listens on this computer only (`127.0.0.1:8796`) unless `--host` says otherwise, and then it needs a token. The
  token is kept in the data folder as `report-token`, readable by this user only, and made there the first time it
  serves another computer; `MINERVA_REPORT_TOKEN`, if set, is used instead.
- It answers programs, not web pages: a request that names the page it came from is refused.
- It shows; it starts nothing, unless it was started with `--allow-start`.
- Nothing it can start reaches a robot. Copying recordings from the robot, and copying a policy to it, are done at the
  training PC ([LIVE_POLICY_RUN.md](../operator/LIVE_POLICY_RUN.md)).

## Asking

Every request is `GET` (or a `POST` below) under `/v1/`. With a token: `Authorization: Bearer <token>`. Times are
ISO 8601 UTC, durations seconds, lengths metres, angles degrees. A missing value is `null`. An error answers
`{"error": "<what is wrong, in words>"}` with its HTTP status. A reader ignores fields it does not know.

| Request | Answers |
| --- | --- |
| `GET /v1/status` | The computer, the job it is running, and every project in brief. |
| `GET /v1/projects/<project>` | One project whole. |
| `GET /v1/projects/<project>/demonstrations/<id>/video` | `video/mp4`, 960 x 240: left wrist, head, right wrist. Takes `Range`. |
| `GET /v1/projects/<project>/demonstrations/<id>/poster` | `image/jpeg`: the head camera, part way through. |
| `GET /v1/projects/<project>/scores/<score>/tries/<n>/video` | The same for one try of a score. |
| `GET /v1/projects/<project>/scores/<score>/tries/<n>/poster` | The same. |

A video that is not ready yet answers 202 with `{"state": "preparing"}`: ask again in a few seconds.

### `GET /v1/status`

```json
{
  "schema": "minerva_pipeline/1",
  "now": "2026-12-11T14:00:04Z",
  "computer": {
    "title": "Training PC",
    "gpu": {"name": "NVIDIA GeForce RTX 3080", "used_gb": 1.7, "total_gb": 10.0, "busy_percent": 97},
    "disk_free_gb": 98.2,
    "disk_low": false
  },
  "starts": {"allowed": true, "why": null},
  "helm_url": "http://127.0.0.1:8760",
  "job": {"...": "a JOB, or null when nothing runs"},
  "projects": ["a PROJECT_BRIEF each"]
}
```

`starts.allowed` says whether the `POST`s below work here; `why` says why not. `helm_url` is where Helm on the
simulated arms answers **on the training PC itself**, or null while none does.

### JOB

```json
{
  "id": "20261211T091000Z-train-handoff-1",
  "project": "handoff-1",
  "step": "train",
  "title": "Training handoff-1",
  "state": "running",
  "started": "2026-12-11T14:10:00Z",
  "ended": null,
  "progress": {"done": 42000, "total": 100000, "unit": "steps"},
  "eta": "2026-12-11T19:27:00Z",
  "message": null
}
```

`step`: `record`, `dataset`, `check`, `train`, `package`, `score`, `preflight` (what can be checked of a policy
before it drives the real arms), or `all` (every step left, one after another).
`state`: `waiting`, `running`, `done`, `failed` or `stopped`. `progress` and `eta` are null until known. `message` is
why it failed, in words. One job runs at a time.

### PROJECT_BRIEF

```json
{
  "name": "handoff-1",
  "title": "Cube handoff",
  "task": "Pick up the cube with the left hand, pass it to the right, and drop it in the box.",
  "robot": "Minerva",
  "source": "simulation",
  "steps": [
    {"key": "demonstrations", "title": "Demonstrations", "state": "working", "value": "2 recorded", "detail": "About 100 wanted"},
    {"key": "dataset", "title": "Dataset", "state": "done", "value": "Ready", "detail": "1,514 frames, checked"},
    {"key": "training", "title": "Training", "state": "todo", "value": "Not started", "detail": null},
    {"key": "score", "title": "Score", "state": "todo", "value": "No score yet", "detail": "Needs a trained policy"}
  ],
  "next": {"step": "record", "title": "Record more demonstrations", "words": "There are 2 so far...", "done": 2, "total": 100}
}
```

`source` is `simulation` (the demonstrations are the simulator's) or `robot` (people's, recorded on the robot). A
robot project has a fifth step, `robot`: the tries on the real arms. A step's `state` is `todo`, `working` (under way
or part done), `done` or `attention` (a person should look). A page shows `steps` in order, as they come. `next` is
null when nothing is left; its `step` is a job's `step`, or null when a person does it.

### `GET /v1/projects/<project>`

A PROJECT_BRIEF, and:

| Field | Holds |
| --- | --- |
| `wanted` | Target number of demonstrations for the project |
| `demonstrations` | `{"wanted", "attempts", "outcomes": {"success": 2}, "items": [DEMONSTRATION], "area": AREA or null}`, newest first |
| `dataset` | `{"name", "made", "demonstrations", "held_out", "frames", "rate_hz", "joints", "cameras", "checked"}` or null |
| `training` | TRAINING or null |
| `policies` | `[{"id": "handoff-1@100000", "step", "packaged", "sha256", "helm_name"}]`, newest first |
| `scores` | `[SCORE]`, newest first. `source` `robot` is the tries on the real arms |
| `checks` | `[{"when", "title", "ok", "items": [{"title", "ok", "words"}]}]`, newest first: what was checked before a live run. An item's `ok` is null when it could not be checked |
| `jobs` | `[JOB]`, newest first, at most 20 |

AREA is the table from above, in the robot's frame (`x` toward the robot's left, `y` backward; the robot stands at
`y` 0 and faces `-y`, so a drawing with the robot at the bottom puts `-x` right and `y` down):
`{"table": {"center": [x, y], "size": [across, deep]}, "cube": [[x, y], ...], "box": [[x, y], ...]}`. `cube` and `box`
outline where each may start, or are null.

#### DEMONSTRATION

```json
{
  "id": "task_episode_890b97d773d24363a9448dd4250547be",
  "name": "Demonstration 1",
  "recorded": "2026-12-10T23:58:48Z",
  "seconds": 50.0,
  "frames": 750,
  "events": [{"kind": "pickup", "title": "Picked up", "at": 10.1}, {"kind": "handoff", "title": "Passed over", "at": 27.3}, {"kind": "bucket", "title": "In the box", "at": 49.9}],
  "outcome": "success",
  "review": null,
  "reviewable": true,
  "layout": {
    "cube": {"x": 0.393, "y": -0.494, "yaw": 21.4, "size": [0.047, 0.032, 0.041], "mass_kg": 0.039},
    "box": {"x": -0.139, "y": -0.577, "yaw": -24.9, "size": [0.151, 0.232]},
    "table": {"x": -0.026, "y": -0.004, "yaw": -2.0}
  },
  "helm_episode": "handoff-1/task_episode_890b97d773d24363a9448dd4250547be",
  "video": true
}
```

`review` is `keep`, `discard` or null. `outcome` and `layout` are null for a recording from the robot, and `events` is
empty: nothing there judges it. `box.size` is its inside, across then deep, before its yaw. `table` is how far the
table was moved from its usual place. `helm_episode` is the episode's name in Helm's Replay:
`<helm_url>/#replay=<helm_episode>` opens it.

#### TRAINING

```json
{
  "name": "handoff-1",
  "state": "running", "step": 42000, "steps": 80000,
  "started": "2026-12-11T14:10:00Z", "ended": null, "eta": "2026-12-11T19:27:00Z", "seconds_per_step": 0.19,
  "losses": [[100, 8.1], [200, 5.2]],
  "copies": [{"step": 40000, "saved": "2026-12-11T16:17:00Z"}],
  "dataset": "handoff-1", "demonstrations": 100, "method": "ACT", "batch": 32, "from": null
}
```

`state`: `running`, `done` or `stopped` (`failed` is on `JOB.state`). `losses` holds at most 400 points. `from` names
the project whose policy this one started from, or null.

#### SCORE

```json
{
  "id": "20261212T150000Z", "when": "2026-12-12T15:24:00Z", "source": "simulation",
  "policy": "handoff-1@100000", "step": 100000, "layouts": "random",
  "success": {"count": 6, "of": 10, "low": 0.31, "high": 0.83},
  "stages": [{"key": "pickup", "title": "Picked up", "count": 9}, {"key": "handoff", "title": "Passed over", "count": 7}, {"key": "bucket", "title": "In the box", "count": 6}],
  "tries": [{"n": 1, "ok": true, "outcome": "success", "title": "In the box", "detail": null, "seconds": 46.0, "events": [], "cube": {"x": 0.17, "y": -0.48, "yaw": 0.0}, "box": {"x": -0.155, "y": -0.587, "yaw": -19.4, "size": [0.155, 0.242]}, "video": true}]
}
```

`low` and `high` bound the true success rate (95%). `layouts`: `fixed` (one table and box, the cube moved), `random`
(each try its own) or `robot`. A try's `events` are a demonstration's. `cube` and `box` may be null.

## Starting work

Refused (403) unless `starts.allowed`.

| Request | Body | Does |
| --- | --- | --- |
| `POST /v1/jobs` | `{"project", "step", "options": {}}` | Starts the job: 201 with the JOB. 409 while another runs. |
| `POST /v1/jobs/<id>/stop` | `{}` | Stops it: 200 with the JOB. Training goes on from its last copy when started again. |
| `POST /v1/projects` | `{"name", "title", "source", "wanted"}` | A new project: 201 with its PROJECT_BRIEF. |
| `POST /v1/projects/<project>/demonstrations/<id>/review` | `{"verdict": "keep", "discard" or null, "note": ""}` | 200 with the DEMONSTRATION (`note` max 500 chars). |
| `POST /v1/projects/<project>/tries` | `{"outcome", "pickup": bool, "handoff": bool, "seconds": null, "note": "", "policy": null}` | One try on the real arms, as a person saw it: 201 with the SCORE it went into (`policy` optional). Robot projects only. `outcome`: `success`, `dropped_cube`, `hit_something`, `timeout` or `stopped`. |

`options` by step, each optional: `record` `{"episodes", "workers"}`; `train` `{"steps", "batch", "fresh"}`; `check`
`{"steps", "batch"}`; `package` `{"step"}`; `score` `{"tries", "fixed"}`; `all` `{"episodes", "workers", "steps",
"tries", "batch"}`. A new project may also take `learn_from`, the project whose policy its training starts from.
`project` and `name` match `[a-z0-9][a-z0-9-]{0,47}`; demonstration and score `id`s match `[A-Za-z0-9_-]{1,80}`; job
`id`s match `[A-Za-z0-9-]{1,120}`.
