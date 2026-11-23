// Settings → Power without the DOM: Minerva's UPS on the Jetson (helm.ups, ops.ups), the Jetson itself, the arms'
// motor power as each drive reads it (the stopped reader's supply voltages, helm.session) and the head's servos
// (helm.head_setup). Nothing here is guessed: a value no reader has is shown as not read, with where to read it.

import { duration, upsView } from './ups.js';

const fixed = (value, digits) => (Number.isFinite(value) ? value.toFixed(digits) : null);

// A long time, as an uptime: days and hours, else as duration says it.
export function uptime(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return null;
  const days = Math.floor(seconds / 86400),
    hours = Math.floor((seconds % 86400) / 3600);
  if (days) return `${days} d ${hours} h`;
  return seconds < 60 ? 'under a minute' : duration(seconds / 60);
}
const RECENT_S = 60; // A drive's supply voltage older than this is shown with its age, and left out of the summary.

const EVENTS = {
  on_battery: 'Unplugged: on battery',
  power_back: 'Charger back',
  on_power: 'On the charger',
  level_low: 'Battery low',
  level_critical: 'Battery critical',
  level_ok: 'Battery level back to normal',
  shutdown_pending: 'Shutdown announced',
  shutdown_cancelled: 'Shutdown cancelled: the charger came back',
  session_terminated: "A session's loop was stopped",
  poweroff: 'The Jetson powered off',
  poweroff_retry: 'Power-off asked again',
  sensor_error: 'The UPS sensor stopped reading',
  sensor_recovered: 'The UPS sensor reads again',
  dry_run_skipped: 'Rehearsal: a step was skipped',
};

// One line of the service's event log (ops.ups EventLog): {at (ISO time), text}.
export function eventLine(row) {
  const parts = [EVENTS[row.event] || String(row.event || 'event').replaceAll('_', ' ')];
  if (Number.isFinite(row.voltage_v)) parts.push(`${row.voltage_v.toFixed(2)} V`);
  if (Number.isFinite(row.current_a)) parts.push(`${row.current_a > 0 ? '+' : ''}${row.current_a.toFixed(2)} A`);
  if (Number.isFinite(row.on_battery_s)) parts.push(`after ${duration(row.on_battery_s / 60) || 'under a minute'}`);
  if (Number.isFinite(row.used_wh)) parts.push(`${row.used_wh.toFixed(1)} Wh used`);
  if (row.reason) parts.push(row.reason);
  if (row.error) parts.push(row.error);
  return { at: row.at || null, text: parts.join(' · ') };
}

function upsRows(state, profile) {
  const rows = [];
  const charge = { charging: 'charging', full: 'full', on_power: 'on the charger', discharging: 'discharging' };
  rows.push(['Charge', `about ${state.percent}%${charge[state.charge] ? ', ' + charge[state.charge] : ''}`]);
  if (state.source === 'battery') rows.push(['Source', 'Battery', { since: state.battery_since }]);
  else if (state.source === 'external') rows.push(['Source', 'Charger']);
  const volts = fixed(state.voltage_v, 2),
    cell = fixed(state.cell_v, 2);
  if (volts) rows.push(['Pack voltage', `${volts} V${cell ? ` (${cell} V a cell)` : ''}`]);
  if (Number.isFinite(state.current_a))
    rows.push([
      'Current',
      state.current_a >= 0
        ? `+${state.current_a.toFixed(2)} A into the pack`
        : `${state.current_a.toFixed(2)} A from the pack`,
    ]);
  if (Number.isFinite(state.power_w)) rows.push(['Power', `${state.power_w.toFixed(1)} W`]);
  if (state.source === 'battery') {
    const left = duration(state.minutes_left);
    rows.push(['Time to shutdown', left ? `about ${left}` : 'estimating']);
  }
  const limits = state.thresholds || {};
  if (Number.isFinite(limits.low_percent)) rows.push(['Warns at', `${Math.round(limits.low_percent)}%`]);
  if (Number.isFinite(limits.shutdown_percent))
    rows.push([
      'Shuts down at',
      `${Math.round(limits.shutdown_percent)}%` +
        (Number.isFinite(limits.floor_cell_v) ? `, or ${limits.floor_cell_v.toFixed(2)} V a cell under load` : ''),
    ]);
  return rows;
}

// What the figures do not say, in sentences: the pack, and what happens at the shutdown level.
function upsNotes(state, profile) {
  const notes = [];
  if (profile && Number.isFinite(profile.cells))
    notes.push(
      `The pack is ${profile.cells} lithium cells in series, ${profile.capacity_wh} Wh` +
        (profile.assumed ? ', a capacity assumed until a logged discharge measures it.' : '.'),
    );
  if (profile && Number.isFinite(profile.notice_s) && Number.isFinite(profile.grace_s))
    notes.push(
      'At the shutdown level Helm ends any session first, lowering the arms, and the Jetson powers off ' +
        `${Math.round(profile.notice_s)} s later with no session, or within ` +
        `${Math.round(profile.grace_s + (profile.terminate_s || 0))} s. The charger coming back cancels it.`,
    );
  if (state.dry_run) notes.push('The UPS service runs as a rehearsal: it never powers the Jetson off.');
  return notes;
}

function jetsonView(host) {
  if (!host) return null;
  const zones = Object.entries(host.temperatures_c || {})
    .filter(([, value]) => Number.isFinite(value))
    .sort((a, b) => b[1] - a[1]);
  const up = uptime(host.uptime_s);
  if (!zones.length && !up) return null;
  return {
    up,
    hottest: zones.length ? { zone: zones[0][0], celsius: zones[0][1] } : null,
    zones: zones.map(([zone, celsius]) => ({ zone, text: `${celsius.toFixed(1)} °C` })),
  };
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b),
    middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function armsView(state) {
  const simulation = state.mode === 'simulation';
  const roster = (state.limits?.rows || []).filter((row) => row.arm === 'left' || row.arm === 'right');
  const temperatures = new Map((state.telemetry?.rows || []).map((row) => [row.motor, row]));
  const supply = state.supply || {};
  const sides = ['left', 'right'].map((arm) => ({
    title: arm === 'left' ? 'Left arm' : 'Right arm',
    drives: roster
      .filter((row) => row.arm === arm)
      .map((row) => {
        const reading = supply[row.name],
          telemetry = temperatures.get(row.name);
        const recent = reading && reading.age_s <= RECENT_S;
        return {
          name: row.name,
          label: row.label || row.name,
          volts: reading ? `${reading.volts.toFixed(1)} V` : '—',
          age: reading && !recent ? `${uptime(reading.age_s)} ago` : '',
          stale: !recent,
          temperature: Number.isFinite(telemetry?.temperature_c) ? `${Math.round(telemetry.temperature_c)} °C` : '—',
          temperatureStale: !telemetry || telemetry.stale !== false,
        };
      }),
  }));
  const recent = Object.values(supply)
    .filter((reading) => reading.age_s <= RECENT_S && Number.isFinite(reading.volts))
    .map((reading) => reading.volts);
  const summary = recent.length
    ? `about ${median(recent).toFixed(1)} V` +
      (recent.length > 1
        ? ` (${Math.min(...recent).toFixed(1)}–${Math.max(...recent).toFixed(1)} V across ${recent.length} drives)`
        : ' (one drive read so far)')
    : null;
  const phase = state.teleop?.phase;
  const headOnly = state.teleop?.receiver?.arm === 'head'; // A session of the head alone leaves the arms to the reader.
  const feed = state.feed || {};
  let status, tone;
  if (simulation) [status, tone] = ['Simulation: there are no motors.', 'muted'];
  else if (['starting', 'running'].includes(phase) && !headOnly)
    [status, tone] = [
      'In a session: the receiver holds the drives. The reader reads their supply again once it ends.',
      'info',
    ];
  else if (feed.state === 'reading' && feed.fresh)
    [status, tone] = ['On: every drive answers the reader, with the motors disabled.', 'good'];
  else if (feed.state === 'waiting')
    [status, tone] = [
      `${feed.message || 'Some drives do not answer.'} ` +
        'When none answers, motor power is off or the foot switch is pressed.',
      'bad',
    ];
  else if (feed.state === 'fault') [status, tone] = [feed.message || 'The reader stopped.', 'bad'];
  else if (feed.state === 'connecting' || feed.state === 'reconnecting')
    [status, tone] = ['Reading the drives…', 'muted'];
  else if (state.live_view?.enabled === false)
    // Helm started without its automatic reader (--no-live, as Helm on Minerva's service may be installed).
    [status, tone] = ['Not read now: Connect, in the header, reads the drives with the motors disabled.', 'muted'];
  else
    [status, tone] = [
      'Not read now: Helm reads the drives, motors disabled, whenever Minerva is online and nothing else holds them.',
      'muted',
    ];
  const cutoff = state.power?.arms_cutoff;
  return {
    status,
    tone,
    summary,
    sides: simulation ? [] : sides,
    note:
      'Each drive reads the supply it runs on; the reader asks one drive a frame, in turn. The foot switch cuts the ' +
      (cutoff === false ? "arms' motor power, and no software can." : "arms' motor power.") +
      ' The arms are not held when it is cut.',
  };
}

function headView(setup) {
  if (!setup)
    return { status: 'The head is read on Helm on Minerva (Limits → Head).', tone: 'muted', servos: [] };
  const servos = (setup.servos || []).map((servo) => ({
    label: servo.label || servo.name,
    volts: Number.isFinite(servo.voltage_v) ? `${servo.voltage_v.toFixed(1)} V` : '—',
    temperature: Number.isFinite(servo.temperature_c) ? `${Math.round(servo.temperature_c)} °C` : '—',
    torque: servo.torque === true ? 'Torque on' : servo.torque === false ? 'Limp' : '',
    alarms: (servo.alarms || []).join(', '),
  }));
  const read = (setup.servos || []).some((servo) => Number.isFinite(servo.voltage_v));
  const uncut = "The neck's 12 V is not cut by the foot switch.";
  return {
    status:
      setup.reading && read
        ? `Read by the head's setup, once a second. ${uncut}`
        : `Not read now: Limits → Head → Read shows each servo's supply. ${uncut}`,
    tone: setup.reading && read ? 'good' : 'muted',
    servos,
  };
}

// The whole page from Helm's state: {ups, jetson, arms, head}.
export function powerView(state) {
  const ups = state.ups ?? null;
  const pill = upsView(ups);
  const profile = state.power?.ups_profile || null;
  const reading = ups?.status === 'ok' && ups.state && ups.state.sensor === 'ok' ? ups.state : null;
  return {
    ups: {
      shown: !!ups,
      tone: pill.tone,
      level: pill.level,
      headline: reading ? `${reading.percent}%` : ups ? pill.text : '—',
      // The banner's words when it shows; with a reading, the pill title's first clause (its figures are the rows).
      summary: !ups
        ? 'Helm runs in simulation here: there is no UPS.'
        : pill.banner?.text || (reading ? `${pill.title.split(':')[0]}.` : pill.title),
      rows: reading ? upsRows(reading, profile) : [],
      notes: reading ? upsNotes(reading, profile) : [],
      events: (ups?.events || []).map(eventLine).reverse(), // The newest first.
    },
    jetson: jetsonView(ups?.host),
    arms: armsView(state),
    head: headView(state.head_setup),
  };
}
