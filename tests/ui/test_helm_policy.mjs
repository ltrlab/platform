import assert from 'node:assert/strict';
import {
  canSwitchPolicyTask,
  driverText,
  HOLD_STILL,
  policyLabel,
  policyNote,
  policyOptions,
  policyStats,
  switchLabel,
} from '../../src/robot_platform/helm/static/policy.js';

// The choices: hold_still always, then each exported or remote LAN policy; one Minerva could not read is listed but not offered.
const options = policyOptions({
  policies: [
    {
      name: 'act-002',
      path: '/home/ltr/minerva/policies/act-002',
      policy_type: 'act',
      fps: 15,
      camera_roles: ['left_wrist', 'right_wrist', 'head'],
    },
    {
      name: 'smolvla-001',
      path: '/home/ltr/minerva/policies/smolvla-001',
      kind: 'minerva_remote_policy',
      spec: 'remote:/home/ltr/minerva/policies/smolvla-001',
      policy_type: 'smolvla',
      fps: 15,
      camera_roles: ['left_wrist', 'right_wrist', 'head'],
      endpoint: 'tcp://127.0.0.1:5580',
      task: 'Pick up the cube and hand it over.',
    },
    { name: 'broken', path: '/home/ltr/minerva/policies/broken', error: 'policy.pt is missing' },
  ],
});
assert.deepEqual(
  options.map((option) => [option.value, option.disabled]),
  [
    [HOLD_STILL, false],
    ['lerobot:/home/ltr/minerva/policies/act-002', false],
    ['remote:/home/ltr/minerva/policies/smolvla-001', false],
    ['lerobot:/home/ltr/minerva/policies/broken', true],
  ],
);
assert.match(options[1].label, /^act-002 · act 15 fps · 3 cameras$/);
assert.match(options[2].label, /^smolvla-001 · smolvla 15 fps · 3 cameras · remote$/);
assert.equal(options[2].task, 'Pick up the cube and hand it over.');
assert.match(options[3].label, /policy\.pt is missing/);
assert.deepEqual(
  policyOptions(null).map((option) => option.value),
  [HOLD_STILL],
); // Minerva unreachable: hold_still only.

assert.equal(policyLabel('lerobot:/home/ltr/minerva/policies/act-002'), 'act-002');
assert.equal(policyLabel('remote:/home/ltr/minerva/policies/smolvla-001'), 'smolvla-001');
assert.equal(policyLabel('lerobot:C:\\policies\\act-003\\'), 'act-003');
assert.equal(policyLabel(HOLD_STILL), HOLD_STILL);

assert.equal(policyStats({ loading: true }), 'loading the policy…');
assert.equal(
  policyStats({ chunks: 41, chunk_age_s: 0.083, inference_ms: 37.4, stale_cycles: 0 }),
  '41 chunks · 0.08 s old · 37 ms',
);
assert.equal(
  policyStats({ chunks: 3, chunk_age_s: null, inference_ms: null, stale_cycles: 6 }),
  '3 chunks · 6 stale cycles',
);

assert.match(policyNote('HOLD', { aligned: false }), /^Computing the policy's first action/);
assert.match(policyNote('HOLD', { aligned: true }), /^Engage \(T\) moves the arms to the policy's first action/);
assert.match(policyNote('ENGAGING', { aligned: true }), /^Aligning/);
assert.match(policyNote('TELEOP', { aligned: true }), /^The policy drives the arms/);
assert.match(policyNote('DISABLED', {}), /^Idle \(I\)/);
assert.match(policyNote('HOLD', { loading: true }), /^Loading the policy/);
assert.equal(policyNote('TELEOP', null), '');
// Policy corrections: who drives, the switch O offers, and what to do next while the operator drives.
const policy = { takeover: true, driver: 'policy', aligned: true },
  you = { ...policy, driver: 'leaders' };
assert.equal(driverText({ aligned: true }), ''); // A policy session without takeover.
assert.equal(driverText(policy), 'The policy drives');
assert.match(driverText(you), /^You drive/);
assert.equal(switchLabel('TELEOP', policy), 'Take over (O)');
assert.equal(switchLabel('HOLD', you), 'Hand back (O)');
assert.equal(switchLabel('SHUTDOWN', policy), null);
assert.equal(switchLabel('TELEOP', { aligned: true }), null);
assert.equal(switchLabel('HOLD', { ...policy, loading: true }), null);
assert.match(policyNote('TELEOP', policy), /Take over \(pedal B or O\)/);
assert.match(policyNote('TELEOP', { aligned: true }), /Hold \(T\) pauses/);
assert.match(policyNote('TELEOP', you), /^You drive the arms with the leaders: a correction/);
assert.match(policyNote('HOLD', you), /^You drive next: line up the leaders/);
assert.match(policyNote('ENGAGING', you), /to your leaders/);
assert.match(policyNote('IDLE', you), /^You drive first/);
assert.equal(canSwitchPolicyTask('HOLD', policy), true);
assert.equal(canSwitchPolicyTask('IDLE', policy), true);
assert.equal(canSwitchPolicyTask('DISABLED', policy), true);
assert.equal(canSwitchPolicyTask('TELEOP', policy), false);
assert.equal(canSwitchPolicyTask('ENGAGING', policy), false);
assert.equal(canSwitchPolicyTask('TELEOP', you), true); // Leaders drive; policy is paused.
assert.equal(canSwitchPolicyTask('HOLD', policy, true), false); // Recording active: task locked.
assert.equal(canSwitchPolicyTask('HOLD', { ...policy, loading: true }), false);
console.log('policy mode page checks passed');
