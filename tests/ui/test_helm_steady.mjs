import assert from 'node:assert/strict';
import { STEADY, steadyView } from '../../src/robot_platform/helm/static/steady.js';

// Before a session: the level kept for the next one.
assert.equal(steadyView(null).shown, false);
assert.deepEqual(steadyView({ phase: 'stopped', steady_level: 'strong' }), {
  shown: true,
  level: 'strong',
  text: STEADY.strong.text,
});
// In a session: the level asked for, and that it waits while the arms follow.
const running = (steady) => steadyView({ phase: 'running', steady_level: 'off', steady });
assert.equal(running({ level: 'light', wanted: 'light' }).text, STEADY.light.text);
const waiting = running({ level: 'off', wanted: 'strong' });
assert.equal(waiting.level, 'strong');
assert.match(waiting.text, /It starts once the arms hold \(T\)\.$/);
// A session without leaders (the head alone) has nothing to steady.
assert.equal(running(null).shown, false);
console.log('Helm Steady arms card passed.');
