import assert from 'node:assert/strict';
import { headView, lookView, signedDegrees } from '../../src/robot_platform/helm/static/head.js';
import { degrees, poseMessage } from '../../src/robot_platform/helm/static/xr_status.js';

// No session and no headset: no card.
assert.equal(headView(null, null, 'minerva:8760').shown, false);
assert.equal(headView({ phase: 'stopped' }, { connected: false }, 'minerva:8760').shown, false);

// A session with a head and no headset: it holds at its zero, and the card says where the headset page is.
const idle = headView(
  { head: { state: 'HOLD', source: 'zero' } },
  { connected: false, tracking: false },
  'minerva:8760',
);
assert.deepEqual([idle.shown, idle.fault, idle.zero], [true, false, false]);
assert.equal(idle.readout, 'Head hold');
assert.equal(idle.headset, 'No headset: the head holds at its zero. On the Quest, open https://minerva:8760/xr');

// Without a headset the sliders aim the head, in whole degrees inside its range.
const look = { pan: 0.0434, tilt: -0.912, range: { pan: [-0.964, 0.964], tilt: [-0.964, 0.964] } };
const aimed = headView({ head: { state: 'TELEOP', source: 'look', look } }, {}, 'h');
assert.equal(aimed.readout, 'Head teleop · looking where it is aimed');
assert.equal(aimed.headset, 'No headset: the sliders aim the head. It moves slowly, while the arms hold or follow.');
assert.match(headView({ head: { state: 'IDLE', look } }, {}, 'h').headset, /It goes there once it is engaged \(T\)\.$/);
assert.equal(
  headView({ head: { state: 'TELEOP', source: 'posing', look } }, {}, 'h').readout,
  'Head posed from here · the arms hold',
);
assert.deepEqual(lookView({ phase: 'running', head: { look } }), {
  pan: { value: 2, min: -55, max: 55 },
  tilt: { value: -52, min: -55, max: 55 },
  table: false,
  locked: null,
});
assert.equal(lookView({ phase: 'running', head: { look: { ...look, table: { pan: 0, tilt: -0.9 } } } }).table, true);
// They are locked while an episode records, and while the head faulted or goes back to its rest.
const locked = (teleop) => lookView({ phase: 'running', ...teleop, head: { look, ...teleop.head } }).locked;
assert.match(locked({ task: { recording: { active: true } } }), /^An episode is recording/);
assert.equal(locked({ task: { recording: { active: false } } }), null);
assert.match(locked({ head: { fault: 'no bus' } }), /faulted/);
assert.match(locked({ head: { returning: 'centre' } }), /going back to its rest/);
assert.equal(lookView({ phase: 'running', head: { look: null } }), null);
assert.equal(lookView({ phase: 'stopped', head: { look } }), null);
assert.equal(lookView(null), null);

// Following: where the head's targets come from, and the headset's rate and angles.
const following = headView(
  { head: { state: 'TELEOP', source: 'headset' } },
  { connected: true, tracking: true, device: 'Quest headset', rate_hz: 59.6, yaw: 0.5, pitch: -0.1 },
  'minerva:8760',
);
assert.equal(following.readout, 'Head teleop · following the headset');
assert.equal(following.headset, 'Quest headset tracking · 60 Hz · yaw +29° · pitch -6°');
assert.equal(following.zero, true);
assert.equal(
  headView({ head: { state: 'TELEOP', source: 'holding' } }, {}, 'h').readout,
  'Head teleop · holding: the headset went quiet',
);
assert.equal(headView({ head: { state: 'TELEOP', source: 'zero' } }, {}, 'h').readout, 'Head teleop · at its zero');

// Connected but not tracking (the page is open, the XR session is not).
const open = headView({ head: { state: 'IDLE' } }, { connected: true, tracking: false, device: 'Quest headset' }, 'h');
assert.equal(open.headset, 'Quest headset connected: start head tracking in it.');
assert.equal(open.zero, false);

// A head that failed: its fault, as a fault; a headset connected without a session still shows the card.
const failed = headView({ head: { state: null, fault: 'Head receiver did not start: no bus' } }, {}, 'h');
assert.deepEqual([failed.readout, failed.fault], ['Head receiver did not start: no bus', true]);
assert.equal(
  headView(null, { connected: true, tracking: false }, 'h').readout,
  'No session: the head moves only while one follows (T).',
);
assert.equal(headView({ phase: 'running', head: null }, { connected: true }, 'h').readout, 'No head in this session.');
assert.equal(headView(null, { connected: true, tracking: false }, 'h').shown, true);

// A head its receiver stopped, while the arms hold: Restart head can act (helm/teleop.py says when); while it
// restarts the card says so, and nothing else can restart it.
assert.equal(idle.restart, false);
const stopped = headView(
  { head: { state: 'FAULT', fault: 'Head receiver stopped: command_expired', restartable: true } },
  {},
  'h',
);
assert.deepEqual(
  [stopped.readout, stopped.fault, stopped.restart],
  ['Head receiver stopped: command_expired', true, true],
);
const restarting = headView(
  { head: { state: 'FAULT', fault: 'Head receiver stopped: command_expired', restarting: true, restartable: false } },
  {},
  'h',
);
assert.deepEqual(
  [restarting.readout, restarting.fault, restarting.restart],
  ['Restarting the head where its receiver holds it…', false, false],
);

assert.equal(signedDegrees(0), '+0°');
assert.equal(signedDegrees(-Math.PI / 2), '-90°');

// The headset page's pose message and its angles.
assert.deepEqual(poseMessage({ x: 0.1, y: 0.2, z: 0.3, w: 0.9 }, 7), { type: 'pose', seq: 7, q: [0.1, 0.2, 0.3, 0.9] });
assert.equal(degrees(null), '—');
assert.equal(degrees(Math.PI / 4), '+45.0°');
