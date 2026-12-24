import assert from 'node:assert/strict';
import { agentView } from '../../src/robot_platform/helm/static/agent_view.js';

// Helm without the endpoint says so; with it, who called and when.
assert.equal(agentView({ phase: 'stopped' }, null).link.state, 'Unavailable');
const idle = agentView({ phase: 'stopped' }, { connected: [], last_call: null });
assert.equal(idle.link.state, 'Not connected');
assert.match(idle.status, /Idle \(I\) and Enable \(E\)/);
const desk = {
  connected: [{ client: 'claude-code', seen_s: 2 }],
  last_call: { tool: 'move_hand', ok: false, ago_s: 3 },
};
const engaged = agentView(
  {
    phase: 'running',
    state: 'TELEOP',
    agent: {
      following: true,
      move: { id: 4, remaining_s: 1.25 },
      finished: { id: 3, reached: true },
      moves: 4,
      refused: 1,
    },
  },
  desk,
);
assert.deepEqual(engaged.link, { state: 'claude-code', detail: 'move_hand refused 3 s ago', tone: 'ok' });
assert.deepEqual(engaged.move, { state: 'Moving (#4)', detail: '1.3 s left', tone: 'ok' });
assert.match(engaged.status, /The agent drives the arms/);
const held = agentView(
  { phase: 'running', state: 'HOLD', agent: { move: null, finished: { id: 4, reached: false }, moves: 4, refused: 1 } },
  desk,
);
assert.equal(held.move.state, 'Move #4 stopped');
assert.equal(held.move.detail, '4 moves, 1 refused');
assert.match(held.status, /the agent may engage/);
assert.match(agentView({ phase: 'starting', agent: { loading: true } }, desk).status, /Starting the agent/);
// The grant: shown on the robot only; on, the agent starts and enables; off, the operator does.
const robotOff = agentView({ phase: 'stopped' }, { connected: [], grant: { enabled: false }, simulation: false });
assert.equal(robotOff.grant.shown, true);
assert.equal(robotOff.grant.checked, false);
assert.match(robotOff.grant.note, /you start the session/);
const robotOn = agentView(
  { phase: 'stopped' },
  { connected: [], grant: { enabled: true, at: '2026-12-13T21:00:00Z', device: 'tablet' }, simulation: false },
);
assert.equal(robotOn.grant.checked, true);
assert.match(robotOn.grant.note, /tablet.*foot switch/);
assert.match(robotOn.status, /start the session and enable the motors itself/);
assert.equal(
  agentView({ phase: 'stopped' }, { connected: [], grant: { enabled: false }, simulation: true }).grant.shown,
  false,
);
console.log('agent card checks passed');
