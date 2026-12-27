import { createCalibrationViews } from './helm_calibration_views.js';
// Helm setup, device status, calibration, twin, and maps workspaces (extracted from helm.js).
import { GRIP_SETTINGS, gripLive, gripSettingText, gripSliderValue, gripView } from './grip.js';
import { upsView } from './ups.js';
import { powerView } from './power.js';
import { headsetLinks, networkView } from './network.js';
import { headView, lookView, signedDegrees } from './head.js';
import { steadyView } from './steady.js';
import { HeadsetMirror } from './headset_mirror.js';
import { SimOverview } from './sim_overview.js';
import { headSetupView } from './head_setup.js';
import { recordingMode } from './pedals.js';
import {
  captureBlock,
  countsText,
  headCaptureBlock,
  headCountsText,
  headLastText,
  headResultLines,
  lastText,
  resultLines,
} from './calibration.js';
import {
  firstStep,
  headProgress,
  headVerdict,
  HOW,
  nextStep,
  sessionChecks,
  solveCurrent,
  STEPS,
  stepStatus,
  stepWarning,
  WRISTS,
  wristProgress,
  wristVerdict,
} from './calibration_guide.js';
import { mapCaptureBlock, mapLines, mapStatusText } from './maps.js';
import { twinCanApply, twinLines, twinStatusText } from './twin.js';
import { NOTE_MS, pauseStillText, stillOutcome, stillTaking } from './teleop_mode.js';

export function createSetupViews(ctx) {
  const { $, act, build, pauseStill, poll, render, request, say, showTab, teleopView, update } = ctx;

  // Minerva's UPS (helm.ups): a battery pill in the header on every tab, and a banner on battery or shutting down.
  // Minerva's network (network.js): the header pill and Settings → Network with the access point switch.
  let networkShown = { hidden: true };
  function renderNetwork(network) {
    const view = (networkShown = networkView(network));
    const pill = $('net-pill');
    pill.hidden = view.hidden || !view.text;
    if (!pill.hidden) {
      pill.textContent = view.text;
      pill.dataset.tone = view.tone;
      pill.title = view.title;
    }
    $('network-mode').textContent = network ? view.mode || '' : 'Helm runs on this PC: the network belongs to Minerva.';
    $('network-lines').replaceChildren(
      ...(view.lines || []).map((line) => {
        const item = document.createElement('li');
        item.textContent = line;
        return item;
      }),
    );
    $('network-ap').hidden = !network || !network.installed;
    $('network-ap').textContent = view.apLabel || 'Turn the access point on';
    $('network-ap').disabled = !view.apEnabled;
  }
  $('network-ap').onclick = () => {
    const view = networkShown;
    if (!view.apConfirm || !window.confirm(view.apConfirm)) return;
    say(view.apOn ? 'Switching the access point off…' : 'Switching the access point on…');
    act('/api/helm/network/ap', { on: !view.apOn }, view.apOn ? 'Access point off.' : 'Access point on.');
  };

  // Settings → Paired devices (helm/pairing.py): computers like the Kitchen, each with a token of its own, paired by a
  // one-time code made here and typed there. The code is shown once, here, and never again.
  function pairingAge(seconds) {
    if (seconds == null) return 'not seen since Helm started';
    if (seconds < 90) return `seen ${Math.round(seconds)} s ago`;
    return `seen ${Math.round(seconds / 60)} min ago`;
  }
  let pairingShown = null; // The name the code on screen pairs, until it is used or runs out.
  function renderPairing(pairing) {
    $('pairing-make').disabled = !pairing;
    if (!pairing) {
      $('pairing-devices').replaceChildren();
      $('pairing-status').textContent = 'Helm runs on this PC: only Helm on Minerva pairs devices.';
      return;
    }
    const rows = (pairing.devices || []).map((device) => {
      const item = document.createElement('li');
      const words = document.createElement('span');
      words.textContent =
        `${device.name}: ${device.scope === 'operate' ? 'operate' : 'watch'}, paired ${device.paired_at || ''}` +
        `${device.paired_from ? ` from ${device.paired_from}` : ''}, ${pairingAge(device.last_seen_s)}`;
      const unpair = document.createElement('button');
      unpair.type = 'button';
      unpair.textContent = 'Unpair';
      unpair.onclick = () => {
        if (
          !window.confirm(`Unpair ${device.name}? Its token stops working at once; it needs a new code to pair again.`)
        )
          return;
        act('/api/helm/pairing/unpair', { id: device.id }, `Unpaired ${device.name}.`);
      };
      item.append(words, unpair);
      return item;
    });
    for (const code of pairing.codes || []) {
      const item = document.createElement('li');
      item.dataset.tone = 'muted';
      item.textContent = `A code for ${code.name} (${code.scope}) is waiting: ${Math.max(0, Math.ceil(code.expires_in_s / 60))} min left.`;
      rows.push(item);
    }
    $('pairing-devices').replaceChildren(...rows);
    if (pairingShown && !(pairing.codes || []).some((code) => code.name === pairingShown)) {
      // The code shown here was used, or ran out: it is no longer worth showing.
      const paired = (pairing.devices || []).some((device) => device.name === pairingShown);
      $('pairing-code').hidden = true;
      $('pairing-status').textContent = paired ? `${pairingShown} is paired.` : 'The code ran out unused.';
      pairingShown = null;
    }
    if (!rows.length && !pairingShown && !$('pairing-status').textContent)
      $('pairing-status').textContent = 'No paired devices.';
  }
  $('pairing-make').onclick = async () => {
    const name = $('pairing-name').value.trim(),
      scope = $('pairing-scope').value;
    if (!name) return say('Name the device the code pairs, like kitchen.', 'bad');
    try {
      const made = await request('/api/helm/pairing/code', { name, scope });
      const shown = $('pairing-code');
      shown.hidden = false;
      shown.textContent = `${made.code}  pairs ${name} to ${scope}, once, for ${Math.round(made.expires_in_s / 60)} minutes.`;
      $('pairing-status').textContent = 'Type it into that computer now. It is not shown again.';
      pairingShown = name.split(/\s+/).join(' ').slice(0, 40);
      renderPairing(made.pairing);
    } catch (error) {
      say(error.message, 'bad');
    }
  };

  function renderUps(ups) {
    const view = upsView(ups);
    const pill = $('ups-pill');
    pill.hidden = view.hidden;
    pill.dataset.tone = view.tone;
    pill.dataset.charging = String(view.charging);
    pill.title = view.title;
    pill.querySelector('.battery-fill').style.width = `${view.level ?? 0}%`;
    $('ups-text').textContent = view.text;
    const banner = $('ups-banner');
    banner.hidden = !view.banner;
    banner.textContent = view.banner?.text || '';
    banner.dataset.tone = view.banner?.tone || '';
    pill.setAttribute('aria-label', `${view.title}. Open Settings, Power.`);
  }
  // The battery pill opens Settings → Power (power.js), the page that tells the UPS, the Jetson and the motors' supply.
  $('ups-pill').onclick = () => {
    showTab('settings');
    ctx.settingsPanel.show('power');
  };

  function clock(at) {
    const time = typeof at === 'number' ? new Date(at * 1000) : at ? new Date(at) : null;
    return time && !Number.isNaN(time.getTime())
      ? time.toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
      : '';
  }
  function definitions(host, rows) {
    host.replaceChildren(
      ...rows.flatMap(([term, value]) => {
        const dt = document.createElement('dt'),
          dd = document.createElement('dd');
        dt.textContent = term;
        dd.textContent = value;
        return [dt, dd];
      }),
    );
  }
  function renderPower(state) {
    if ($('settings-power').hidden) return; // Drawn while on screen only; the page reads the latest state when shown.
    const view = powerView(state);
    const ups = view.ups;
    $('power-ups').dataset.tone = ups.tone;
    $('power-ups-headline').textContent = ups.headline;
    $('power-ups-fill').style.width = `${ups.level ?? 0}%`;
    $('power-ups-summary').textContent = ups.summary;
    definitions(
      $('power-ups-rows'),
      ups.rows.map(([term, value, extra]) =>
        extra?.since ? [term, `${value} since ${clock(extra.since) || 'a moment ago'}`] : [term, value],
      ),
    );
    $('power-ups-notes').replaceChildren(
      ...ups.notes.map((note) => {
        const line = document.createElement('p');
        line.textContent = note;
        return line;
      }),
    );
    $('power-ups-history').hidden = !ups.events.length;
    $('power-ups-events').replaceChildren(
      ...ups.events.map((event) => {
        const item = document.createElement('li'),
          when = document.createElement('time');
        when.textContent = clock(event.at);
        if (event.at) when.dateTime = event.at;
        item.append(when, document.createTextNode(event.text));
        return item;
      }),
    );
    const jetson = view.jetson;
    $('power-jetson-status').textContent = jetson
      ? 'Read with the UPS, every 2 s.'
      : state.ups
        ? 'Not read now: Minerva is not heard.'
        : 'Helm runs in simulation here: there is no Jetson to read.';
    definitions($('power-jetson-rows'), [
      ...(jetson?.up ? [['Up', jetson.up]] : []),
      ...(jetson?.zones || []).map((zone) => [zone.zone, zone.text]),
    ]);
    const arms = view.arms;
    $('power-arms-status').textContent = arms.status;
    $('power-arms-status').dataset.tone = arms.tone;
    $('power-arms-summary').textContent = arms.summary ? `Supply ${arms.summary}` : '';
    $('power-arms-summary').hidden = !arms.summary;
    $('power-arms-sides').replaceChildren(
      ...arms.sides
        .filter((side) => side.drives.length)
        .map((side) => {
          const table = document.createElement('table'),
            caption = table.createCaption(),
            head = table.createTHead().insertRow();
          caption.textContent = side.title;
          for (const title of ['Drive', 'Supply', 'Temperature']) {
            const cell = document.createElement('th');
            cell.scope = 'col';
            cell.textContent = title;
            head.append(cell);
          }
          const body = table.createTBody();
          for (const drive of side.drives) {
            const row = body.insertRow();
            const name = document.createElement('th');
            name.scope = 'row';
            name.textContent = drive.label;
            row.append(name);
            const volts = row.insertCell();
            volts.textContent = drive.volts;
            if (drive.age) {
              const age = document.createElement('small');
              age.textContent = drive.age;
              volts.append(age);
            }
            volts.dataset.stale = String(drive.stale);
            const heat = row.insertCell();
            heat.textContent = drive.temperature;
            heat.dataset.stale = String(drive.temperatureStale);
          }
          return table;
        }),
    );
    $('power-arms-note').textContent = arms.note;
    const head = view.head;
    $('power-head-status').textContent = head.status;
    $('power-head-status').dataset.tone = head.tone;
    $('power-head-servos').replaceChildren(
      ...head.servos.map((servo) => {
        const line = document.createElement('p');
        line.textContent = [servo.label, servo.volts, servo.temperature, servo.torque, servo.alarms]
          .filter(Boolean)
          .join(' · ');
        return line;
      }),
    );
  }

  // Gripper force feedback: the leader trigger pushes open while the robot's gripper squeezes, only while following.
  // Teleop shows the switch and a force bar per gripper; Settings → Grippers holds the saved maximum and strength.
  let gripPending = false;
  // Steady arms (steady.js): the leaders' shake that sets Minerva's arms wobbling, taken out of their commands.
  function renderSteady(teleop) {
    const view = steadyView(teleop);
    $('t-steady').hidden = !view.shown;
    for (const button of document.querySelectorAll('[data-steady]'))
      button.setAttribute('aria-pressed', String(button.dataset.steady === view.level));
    $('steady-note').textContent = view.text;
  }
  for (const button of document.querySelectorAll('[data-steady]'))
    button.onclick = () => act('/api/helm/teleop/steady', { level: button.dataset.steady });
  // The head and the headset steering it (head.js).
  function renderHead(state) {
    const view = headView(state.teleop, state.xr, location.host);
    $('t-head').hidden = !view.shown;
    $('head-readout').textContent = view.readout;
    $('head-readout').className = view.fault ? 'bad' : 'muted';
    $('head-headset').textContent = view.headset;
    $('head-zero').disabled = !view.zero;
    $('head-restart').hidden = !view.restart;
    const look = lookView(state.teleop);
    $('head-look').hidden = !look;
    if (look) {
      for (const id of ['head-pan', 'head-tilt', 'head-look-table', 'head-look-ahead'])
        $(id).disabled = Boolean(look.locked);
      $('head-look-table').hidden = !look.table;
      $('head-look-note').textContent =
        look.locked || (state.mode === 'simulation' ? 'Not kept in simulation.' : 'Kept for later sessions.');
    }
    if (!look || performance.now() - headAimedAt < 1000) return; // The sliders are the operator's while they move them.
    for (const axis of ['pan', 'tilt']) {
      const slider = $(`head-${axis}`);
      Object.assign(slider, { min: look[axis].min, max: look[axis].max });
      slider.value = look[axis].value;
      showAim(axis);
    }
  }
  // The head's sliders: the newest aim, at most ten a second.
  let headAim = null,
    headAimedAt = -Infinity;
  const showAim = (axis) =>
    ($(`head-${axis}-value`).textContent = signedDegrees((Number($(`head-${axis}`).value) * Math.PI) / 180));
  async function aimHead(aim) {
    try {
      await request('/api/helm/teleop/head/look', aim);
    } catch (error) {
      say(error.message, 'bad');
    }
  }
  for (const axis of ['pan', 'tilt']) {
    $(`head-${axis}`).oninput = (event) => {
      if (!headAim)
        setTimeout(() => {
          const aim = headAim;
          headAim = null;
          aimHead(aim);
        }, 100);
      headAimedAt = performance.now();
      headAim = { ...headAim, [axis]: (Number(event.target.value) * Math.PI) / 180 };
      showAim(axis);
    };
  }
  for (const [id, aim] of [
    ['head-look-table', { table: true }],
    ['head-look-ahead', { pan: 0, tilt: 0 }],
  ])
    $(id).onclick = () => {
      headAimedAt = -Infinity;
      aimHead(aim);
    };
  $('head-zero').onclick = () =>
    act('/api/helm/xr/zero', {}, "Zeroed: where the headset looks is the head's straight ahead.");
  $('head-restart').onclick = () => act('/api/helm/teleop/head/restart', {}, 'Restarting the head…');

  // Settings → Headset: the headset's state, Zero, the 3D view's preview and what the headset shows (headset_mirror.js).
  const headsetMirror = new HeadsetMirror({
    picture: $('headset-picture'),
    strip: $('headset-strip'),
    panel: $('headset-panel'),
  });
  // helm --sim: the whole task scene while it runs, drawn by the simulation and orbited here (sim_overview.js).
  const simOverview = new SimOverview({
    canvas: $('sim-overview'),
    status: $('sim-overview-status'),
    reset: $('sim-overview-reset'),
    post: (view) => request('/api/helm/sim/view', view),
  });
  function renderHeadset(state) {
    const view = headView(state.teleop, state.xr, location.host),
      xr = state.xr || {};
    $('headset-state').textContent = view.headset;
    $('headset-zero').disabled = !view.zero;
    const preview = $('headset-preview');
    preview.disabled = !xr.preview_available;
    preview.title = xr.preview_available ? '' : 'The 3D view has no head model to preview';
    if (document.activeElement !== preview) preview.checked = !!xr.preview;
    const links = headsetLinks(state.network);
    $('headset-links').replaceChildren(
      ...links.links.map((link) => {
        const item = document.createElement('li'),
          anchor = document.createElement('a');
        anchor.href = link.url;
        anchor.textContent = link.text;
        item.dataset.tone = link.tone;
        item.append(anchor);
        return item;
      }),
    );
    $('headset-links-hint').textContent = links.hint;
    headsetMirror.update(
      state,
      document.body.dataset.tab === 'settings' && !$('settings-headset').hidden && !document.hidden,
    );
  }
  $('headset-zero').onclick = $('head-zero').onclick;

  // The Limits tab's Head section (head_setup.js): the head's own limp reader, its reference, directions and limits.
  const HEAD_API = { limits: '/api/helm/head/limits', direction: '/api/helm/head/direction' };
  const headCards = new Map();
  let headSetupShown = null;
  function renderHeadSetup(state) {
    const view = (headSetupShown = headSetupView(state.head_setup));
    $('hs-note').hidden = view.available;
    $('hs-note').textContent = view.note || '';
    $('hs-steps').hidden = !view.available;
    if (!view.available) return;
    $('hs-read').textContent = view.readLabel;
    $('hs-reading').textContent = view.readingText;
    $('hs-reading').className = `muted ${view.readingTone}`;
    $('hs-reference').textContent = view.referenceLabel;
    $('hs-reference').disabled = !view.referenceEnabled;
    $('hs-reference-text').textContent = view.referenceText;
    $('hs-save').textContent = view.saveLabel;
    $('hs-save').disabled = !view.saveEnabled;
    $('hs-corner').textContent = view.cornerLabel;
    $('hs-corner').disabled = !view.cornerEnabled;
    $('hs-corners-clear').disabled = !view.clearEnabled;
    $('hs-clearance-save').disabled = !view.clearanceSaveEnabled;
    $('hs-clearance-text').textContent = view.clearanceText;
    $('hs-limits-text').textContent = [view.limitsText, view.status].filter(Boolean).join(' ');
    if ([...headCards.keys()].join() !== view.rows.map((row) => row.name).join()) {
      headCards.clear();
      $('head-joints').replaceChildren(
        ...view.rows.map((row) => {
          const card = build(row, HEAD_API);
          headCards.set(row.name, card);
          return card;
        }),
      );
    }
    for (const row of view.rows) update(headCards.get(row.name), row, view.live);
  }
  $('hs-read').onclick = () => {
    const reading = !!headSetupShown?.reading;
    act(
      '/api/helm/head/read',
      { on: !reading },
      reading ? 'Stopped reading the head.' : 'Reading the head: its servos stay limp.',
    );
  };
  $('hs-reference').onclick = () => {
    if (!headSetupShown || !window.confirm(headSetupShown.referenceConfirm)) return;
    act(
      '/api/helm/head/reference',
      {},
      'Reference set: both servos read mid-turn with the head straight ahead and level.',
    );
  };
  $('hs-save').onclick = () =>
    act('/api/helm/head/limits/save', {}, "Head limits saved, and each servo's own limits set just outside them.");
  $('hs-corner').onclick = () =>
    act(
      '/api/helm/head/corner',
      { action: 'record' },
      "Corner recorded. Record each side's end and halfway, then save the shoulder clearance.",
    );
  $('hs-corners-clear').onclick = () => act('/api/helm/head/corner', { action: 'clear' }, 'Corners cleared.');
  $('hs-clearance-save').onclick = () =>
    act(
      '/api/helm/head/clearance/save',
      {},
      'Shoulder clearance saved: the head keeps above its corners from the next session.',
    );
  $('headset-preview').onchange = () => {
    const on = $('headset-preview').checked;
    act(
      '/api/helm/xr/preview',
      { on },
      on ? "Preview on: the 3D view's head follows the headset; no motors move." : 'Preview off.',
    );
  };

  function renderGripFeedback(teleop) {
    const view = gripView(teleop);
    const on = $('grip-on');
    on.disabled = !view.usable || gripPending;
    if (document.activeElement !== on) on.checked = view.enabled;
    document.querySelector('.grip-feedback').dataset.active = String(view.active);
    for (const bar of document.querySelectorAll('.force-bar')) {
      const side = view.sides[bar.dataset.side];
      const fill = bar.querySelector('.force-fill');
      fill.style.width = `${side.percent}%`;
      fill.style.backgroundColor = side.color;
      bar.querySelector('b').textContent = `${side.percent}%`;
    }
    $('grip-readout').textContent = view.text;
    for (const setting of GRIP_SETTINGS) {
      const input = $(setting.id),
        value = Number(view.settings[setting.key]);
      input.disabled = !teleop || gripPending;
      if (document.activeElement !== input && Number.isFinite(value)) input.value = gripSliderValue(setting, value);
      $(`${setting.id}-value`).textContent = gripSettingText(setting, input.value);
    }
    $('grip-defaults').disabled = !teleop || gripPending;
    $('grip-live').textContent = gripLive(teleop);
  }
  async function setGripFeedback(payload, done) {
    gripPending = true;
    renderGripFeedback(ctx.last?.teleop);
    try {
      render(await request('/api/helm/teleop/grip_feedback', payload));
      if (done) $('grip-settings-status').textContent = done;
    } catch (error) {
      if (done) $('grip-settings-status').textContent = error.message;
      else say(error.message, 'bad');
    } finally {
      gripPending = false;
      renderGripFeedback(ctx.last?.teleop);
    }
  }
  $('grip-on').onchange = () => setGripFeedback({ enabled: $('grip-on').checked });
  for (const setting of GRIP_SETTINGS) {
    const input = $(setting.id);
    input.oninput = () => {
      $(`${setting.id}-value`).textContent = gripSettingText(setting, input.value);
    };
    input.onchange = () =>
      setGripFeedback(
        { [setting.key]: Number(input.value) / setting.scale },
        `Saved: ${setting.label} ${gripSettingText(setting, input.value)}.`,
      );
  }
  $('grip-defaults').onclick = () => setGripFeedback({ reset: true }, 'Saved: the default settings.');

  // Recording, seen from the leader arms: a frame round the whole window and a big badge over the view, red while
  // recording (with the time since this page saw it start), amber while it starts or saves; a short green "Saved", or
  // red "Recording failed", when it ends, or "Did not start".
  const REC_FLASH_MS = { saved: 5000, failed: 10000, refused: 8000 };
  let recIndicator = { mode: 'off', since: null, shown: 'off', until: 0, elapsed: 0 };
  function recClock(ms) {
    const s = Math.max(0, Math.floor(ms / 1000));
    return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
  }
  function renderRecording(state) {
    const running = ['running', 'starting'].includes(state.teleop?.phase);
    const mode = running ? recordingMode(state.teleop?.task) : 'off';
    const now = performance.now();
    if (mode === 'recording' && recIndicator.since === null) recIndicator.since = now;
    if (['recording', 'finishing'].includes(mode) && recIndicator.since !== null)
      recIndicator.elapsed = now - recIndicator.since;
    if (mode !== recIndicator.mode) {
      if (mode in REC_FLASH_MS && ['recording', 'starting', 'finishing'].includes(recIndicator.mode)) {
        recIndicator.shown = mode;
        recIndicator.until = now + REC_FLASH_MS[mode];
      } else if (['starting', 'recording', 'finishing'].includes(mode)) {
        recIndicator.shown = mode;
      } else {
        recIndicator.shown = 'off';
      }
      if (!['recording', 'finishing'].includes(mode)) recIndicator.since = null;
      recIndicator.mode = mode;
    }
    if (recIndicator.shown in REC_FLASH_MS && now > recIndicator.until) recIndicator.shown = 'off';
    const shown = recIndicator.shown;
    document.body.dataset.recording = shown;
    $('rec-badge').hidden = shown === 'off';
    $('rec-frame').hidden = !['starting', 'recording', 'finishing'].includes(shown);
    $('rec-text').textContent =
      {
        starting: 'REC starting',
        recording: 'REC',
        finishing: 'Saving',
        saved: 'Saved',
        failed: 'Recording failed',
        refused: 'Did not start',
      }[shown] || 'REC';
    $('rec-time').textContent =
      ['recording', 'finishing', 'saved'].includes(shown) && recIndicator.elapsed ? recClock(recIndicator.elapsed) : '';
    const title = shown === 'recording' ? `● REC ${recClock(recIndicator.elapsed)} · Helm` : 'Helm';
    if (document.title !== title) document.title = title;
  }

  // Camera calibration, guided (calibration_guide.js) in three steps: the wrist cameras' stills and solve
  // (helm.calibration), the head camera's alignment, saved for the head's pose feed (helm.head_alignment), and the
  // digital twin (helm.twin). The card says the one thing to do next, each camera's progress, and what a solve means.

  const { captureStill, renderCalibration, renderMaps, renderTwin, stillBusy, stillLine } = createCalibrationViews(ctx);

  return {
    captureStill,
    renderCalibration,
    renderGripFeedback,
    renderHead,
    renderHeadSetup,
    renderHeadset,
    renderMaps,
    renderNetwork,
    renderPairing,
    renderPower,
    renderRecording,
    renderSteady,
    renderTwin,
    renderUps,
    simOverview,
    stillBusy,
    stillLine,
  };
}
