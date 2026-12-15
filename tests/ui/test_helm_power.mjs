import assert from 'node:assert/strict';
import { eventLine, powerView, uptime } from '../../src/robot_platform/helm/static/power.js';

assert.equal(uptime(670000), '7 d 18 h');
assert.equal(uptime(3720), '1 h 2 min');
assert.equal(uptime(20), 'under a minute');
assert.equal(uptime(undefined), null);

const reading = {
  version: 1,
  sensor: 'ok',
  source: 'external',
  charge: 'charging',
  level: 'ok',
  percent: 87,
  voltage_v: 12.31,
  current_a: 0.42,
  power_w: 5.17,
  cell_v: 4.103,
  minutes_left: null,
  battery_since: null,
  shutdown: null,
  dry_run: false,
  thresholds: { low_percent: 25, shutdown_percent: 10, floor_cell_v: 3.35 },
};
const profile = { cells: 3, capacity_wh: 28, pack_ohm: 0.2, notice_s: 30, grace_s: 60, terminate_s: 30, assumed: true };
const roster = ['left_arm_j1', 'left_gripper', 'right_arm_j1'].map((name) => ({
  name,
  label: name.replaceAll('_', ' '),
  arm: name.startsWith('left') ? 'left' : 'right',
}));
const robot = (extra = {}) => ({
  mode: 'robot',
  ups: {
    status: 'ok',
    state: reading,
    age_s: 1,
    host: { uptime_s: 670000, temperatures_c: { 'cpu-thermal': 47.2, 'tj-thermal': 48.9 } },
    events: [
      { at: '2026-11-21T18:02:11+00:00', event: 'on_battery', voltage_v: 11.92, current_a: -1.38 },
      { at: '2026-11-21T18:09:40+00:00', event: 'power_back', on_battery_s: 449, used_wh: 1.8 },
    ],
  },
  power: { ups_profile: profile, arms_cutoff: false },
  limits: { rows: [...roster, { name: 'head_pan', label: 'Head pan', arm: 'other' }] },
  telemetry: { rows: [{ motor: 'left_arm_j1', temperature_c: 24.4, stale: false }] },
  supply: {
    left_arm_j1: { volts: 47.83, age_s: 0.4 },
    left_gripper: { volts: 47.61, age_s: 2.1 },
    right_arm_j1: { volts: 46.9, age_s: 95 },
  },
  feed: { state: 'reading', fresh: true },
  teleop: { phase: 'idle' },
  head_setup: null,
  ...extra,
});

// Simulation: nothing to read, said plainly, and no empty tables.
const simulated = powerView({ mode: 'simulation', ups: null, power: { ups_profile: null } });
assert.equal(simulated.ups.shown, false);
assert.equal(simulated.ups.headline, '—');
assert.match(simulated.ups.summary, /simulation/);
assert.equal(simulated.jetson, null);
assert.match(simulated.arms.status, /^Simulation/);
assert.deepEqual(simulated.arms.sides, []);

// On the charger: the figures, the thresholds the running service uses, and the pack in a sentence.
const charging = powerView(robot());
assert.equal(charging.ups.headline, '87%');
assert.equal(charging.ups.tone, 'good');
assert.equal(charging.ups.summary, 'On the charger, charging.');
const rows = Object.fromEntries(charging.ups.rows.map(([term, value]) => [term, value]));
assert.equal(rows['Pack voltage'], '12.31 V (4.10 V a cell)');
assert.equal(rows.Current, '+0.42 A into the pack');
assert.equal(rows.Source, 'Charger');
assert.equal(rows['Shuts down at'], '10%, or 3.35 V a cell under load');
assert.equal('Time to shutdown' in rows, false);
assert.match(charging.ups.notes[0], /3 lithium cells in series, 28 Wh, a capacity assumed/);
assert.match(charging.ups.notes[1], /30 s later with no session, or within 90 s/);
// The service's transitions, newest first.
assert.deepEqual(
  charging.ups.events.map((event) => event.text),
  ['Charger back · after 7 min · 1.8 Wh used', 'Unplugged: on battery · 11.92 V · -1.38 A'],
);
assert.equal(eventLine({ event: 'something_new' }).text, 'something new');
// The Jetson: up for days, its hottest zone first.
assert.equal(charging.jetson.up, '7 d 18 h');
assert.deepEqual(charging.jetson.zones[0], { zone: 'tj-thermal', text: '48.9 °C' });

// On battery: where it stands against its shutdown.
const onBattery = powerView(
  robot({
    ups: {
      status: 'ok',
      state: {
        ...reading,
        source: 'battery',
        charge: 'discharging',
        percent: 64,
        current_a: -1.38,
        minutes_left: 58,
        battery_since: 1.8e9,
      },
    },
  }),
);
const batteryRows = new Map(onBattery.ups.rows.map(([term, value, extra]) => [term, { value, extra }]));
assert.equal(batteryRows.get('Source').value, 'Battery');
assert.equal(batteryRows.get('Source').extra.since, 1.8e9);
assert.equal(batteryRows.get('Time to shutdown').value, 'about 58 min');
assert.equal(batteryRows.get('Current').value, '-1.38 A from the pack');
assert.equal(onBattery.ups.tone, 'warn');
assert.match(onBattery.ups.summary, /running on its UPS battery/);
assert.equal(onBattery.jetson, null); // No reading of the Jetson in that line.

// Not heard: no figures, the reason, and the history it last had.
const unreachable = powerView(robot({ ups: { status: 'unreachable', error: 'timed out', events: [] } }));
assert.deepEqual(unreachable.ups.rows, []);
assert.match(unreachable.ups.summary, /offline or unreachable/);

// The arms: the supply from the recent readings only, by drive, with an old one's age.
const arms = charging.arms;
assert.equal(arms.tone, 'good');
assert.equal(arms.summary, 'about 47.7 V (47.6–47.8 V across 2 drives)');
assert.deepEqual(
  arms.sides.map((side) => [side.title, side.drives.map((drive) => [drive.name, drive.volts, drive.age, drive.stale])]),
  [
    [
      'Left arm',
      [
        ['left_arm_j1', '47.8 V', '', false],
        ['left_gripper', '47.6 V', '', false],
      ],
    ],
    ['Right arm', [['right_arm_j1', '46.9 V', '2 min ago', true]]],
  ],
);
assert.equal(arms.sides[0].drives[0].temperature, '24 °C');
assert.equal(arms.sides[0].drives[1].temperature, '—');
assert.match(arms.note, /no software can/);
// Drives that do not answer: motor power off or the foot switch, as Check says it.
const waiting = powerView(robot({ feed: { state: 'waiting', message: 'Not answering: Left J1.' } })).arms;
assert.equal(waiting.tone, 'bad');
assert.match(waiting.status, /^Not answering: Left J1\. When none answers, motor power is off or the foot switch/);
// A session holds the drives; a session of the head alone leaves them to the reader.
const session = (receiver) => powerView(robot({ teleop: { phase: 'running', receiver } })).arms;
assert.match(session({ mode: 'live' }).status, /^In a session/);
assert.equal(session({ mode: 'live', arm: 'head' }).tone, 'good');
const automatic = powerView(robot({ feed: { state: 'disconnected' }, supply: {} })).arms;
assert.match(automatic.status, /whenever Minerva is online/);
// Without the automatic reader, Connect is what reads them.
const manual = powerView(robot({ feed: { state: 'disconnected' }, live_view: { enabled: false } })).arms;
assert.match(manual.status, /^Not read now: Connect/);
assert.equal(powerView(robot({ supply: {} })).arms.summary, null);

// The head: its servos' supply while its setup reads them, else where to read it.
const head = powerView(
  robot({
    head_setup: {
      reading: true,
      servos: [{ name: 'head_pan', label: 'Head pan', voltage_v: 12.1, temperature_c: 31, torque: false, alarms: [] }],
    },
  }),
).head;
assert.equal(head.tone, 'good');
assert.deepEqual(head.servos[0], {
  label: 'Head pan',
  volts: '12.1 V',
  temperature: '31 °C',
  torque: 'Limp',
  alarms: '',
});
const unread = powerView(robot({ head_setup: { reading: false, servos: [{ name: 'head_pan' }] } })).head;
assert.match(unread.status, /^Not read now/);
assert.match(charging.head.status, /Helm on Minerva/);

console.log('power view ok');
