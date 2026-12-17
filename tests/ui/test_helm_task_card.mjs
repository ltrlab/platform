import assert from 'node:assert/strict';
import { lastEpisode, readiness, taskView } from '../../src/robot_platform/helm/static/task_view.js';

// The Task card: Record works in any session on Live both arms, says why it cannot otherwise, and a failed episode
// leaves the next one possible (2026-11-08: a session started without Set up task could never record, and an episode
// that failed locked recording until the session was stopped).
const ready = { available: true, capture_ready: true, recording: { state: 'idle', active: false } };
const robot = (teleop) =>
  taskView({ mode: 'robot', teleop: { phase: 'running', state: 'HOLD', task: ready, ...teleop } });

// Before a session: no setup step on the robot; the card says whether a session started now records.
let view = taskView({ mode: 'robot', teleop: { phase: 'stopped', recording_unavailable: null } });
assert.equal(view.setup.shown, false);
assert.equal(view.record.enabled, false);
assert.match(view.status, /Every session on Live both arms can record/);
view = taskView({
  mode: 'robot',
  teleop: {
    phase: 'stopped',
    recording_unavailable: 'Recording needs both arms live: choose Live and Both, then start a session',
  },
});
assert.match(view.status, /^A session started now records nothing: Recording needs both arms live/);

// In a session: ready while holding or following; otherwise why not.
view = robot({});
assert.equal(view.record.enabled, true);
assert.equal(view.record.reason, null);
assert.match(view.status, /^Ready: Record \(or pedal A\)/);
assert.equal(robot({ state: 'TELEOP' }).record.enabled, true);
for (const state of ['DISABLED', 'IDLE', 'ENGAGING', 'SHUTDOWN']) {
  view = robot({ state });
  assert.equal(view.record.enabled, false);
  assert.match(view.record.reason, /hold \(E\) or follow \(T\)/);
}
view = robot({ task: null, task_unavailable: 'A session of the head alone records nothing' });
assert.equal(view.record.enabled, false);
assert.equal(view.record.reason, 'A session of the head alone records nothing');
const stale = {
  ...ready,
  capture_ready: false,
  cameras: { left_wrist: { fresh: false, error: null }, right_wrist: { fresh: true }, head: { fresh: true } },
};
view = robot({ task: stale });
assert.equal(view.record.enabled, false);
assert.equal(view.record.reason, 'Waiting for camera frames: left_wrist.');
assert.equal(
  readiness({ cameras: { head: { fresh: true } }, head: { fresh: false } }),
  'Waiting for the head pose: the head must be running in this session.',
);

// A failed episode: kept, its reason shown, and the next one can start in the same session.
const failed = {
  ...ready,
  recording: {
    active: false,
    state: 'failed',
    episode: 1,
    error: 'left_wrist: no fresh camera frame available at the observation cutoff',
  },
};
view = robot({ task: failed });
assert.equal(view.record.enabled, true);
assert.equal(view.failure, failed.recording.error);
assert.match(
  view.status,
  /^Episode failed: left_wrist: no fresh camera frame.*Its partial file is kept; Record starts the next episode\.$/,
);

// Recording: the one button finishes it.
assert.deepEqual([robot({}).record.action, robot({}).record.label], ['start_record', 'Record']);
view = robot({ task: { ...ready, recording: { active: true, state: 'recording', episode: 2 } } });
assert.deepEqual(view.record, { action: 'stop_record', label: 'Finish recording', enabled: true, reason: null });
assert.match(view.status, /^Recording episode 2\. Finish recording \(or pedal A\) saves it\.$/);
const asked = (action, recording) =>
  robot({ task: { ...ready, recording, last_command: { id: 1, action, state: 'pending' } } });
view = asked('start_record', { state: 'idle', active: false });
assert.deepEqual([view.record.label, view.record.enabled], ['Starting…', false]);
view = asked('stop_record', { state: 'recording', active: true });
assert.deepEqual([view.record.label, view.record.enabled, view.status], ['Saving…', false, 'Saving the episode…']);

// Readiness: Helm's steady word, not the capture's own, which changes many times a second on the robot.
assert.equal(robot({ task: { ...stale, record_ready: true } }).record.enabled, true);
assert.equal(robot({ task: { ...ready, record_ready: false } }).record.enabled, false);

// A start the capture refused says why, and the next press may start.
view = robot({
  task: {
    ...ready,
    error: 'head: no fresh head pose sample',
    last_command: { id: 3, action: 'start_record', state: 'failed', error: 'head: no fresh head pose sample' },
  },
});
assert.equal(view.record.enabled, true);
assert.equal(view.status, 'It did not start: head: no fresh head pose sample. Press Record again.');

// The last saved episode, in words; never while another records.
const saved = { complete: true, state: 'complete', active: false, frames: 1174, hz: 15 };
assert.equal(robot({ task: { ...ready, recording: saved } }).last, 'Last episode saved · 1:18 · 1,174 frames');
assert.equal(lastEpisode({ complete: true }), 'Last episode saved');
assert.equal(lastEpisode({ ...saved, active: true }), null);
assert.equal(lastEpisode(undefined), null);

// The capture stopped (its worker exited): nothing more records this session, and the card says so.
view = robot({ task: { ...ready, failed: true, error: 'capture worker exited' } });
assert.equal(view.record.enabled, false);
assert.match(view.record.reason, /^Recording stopped in this session \(capture worker exited\): stop the session/);

// The session's own log failed: the latch stays until the session stops.
view = robot({ recording_fault: 'disk full', task: { ...ready, recording: { active: true, state: 'recording' } } });
assert.equal(view.record.enabled, false);
assert.equal(view.status, 'Recording failed for this session.');

// The simulator keeps its scene choice before the session.
view = taskView({
  mode: 'simulation',
  teleop: {
    phase: 'stopped',
    recording_unavailable: 'Recording in the simulator needs its task scene: Set up task before the session',
  },
});
assert.equal(view.setup.shown, true);
assert.equal(view.setup.enabled, true);
assert.equal(
  taskView({ mode: 'simulation', teleop: { phase: 'running', state: 'HOLD', task: ready } }).setup.enabled,
  false,
);
console.log('Helm task card: record in any session, its reasons and a failed episode passed.');
