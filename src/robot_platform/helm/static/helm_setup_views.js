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
  let calibrationStep = null,
    wristRole = 'left_wrist',
    calibrationPending = false,
    calibrationNext = null;
  try {
    const step = localStorage.getItem('helm-calibration-step'),
      role = localStorage.getItem('helm-calibration-role');
    if (STEPS.includes(step)) calibrationStep = step;
    if (WRISTS.includes(role)) wristRole = role;
    else if (role === 'head') calibrationStep ??= 'head'; // Chosen before the steps.
  } catch {
    /* storage unavailable */
  }
  const headSelected = () => calibrationStep === 'head';
  const calibrationRole = () => (headSelected() ? 'head' : wristRole);
  let stillNote = { text: null, until: 0 }; // What the ctx.last still found (stillOutcome), shown for NOTE_MS.
  // A still is being taken (this page's, or another's Helm reports): the arms hold until it is saved.
  const stillBusy = (state = ctx.last) =>
    stillTaking({ pending: calibrationPending, calibration: state?.calibration, headAlignment: state?.head_alignment });
  function stillLine(now) {
    return pauseStillText(pauseStill.remaining(now), calibrationRole(), {
      taking: stillBusy(),
      note: now < stillNote.until ? stillNote.text : null,
      input: teleopView(ctx.last?.teleop).input,
    });
  }
  function calibrationBlock(state) {
    if (calibrationStep === 'twin') return 'The digital twin takes no stills.';
    return headSelected()
      ? headCaptureBlock(state?.head_alignment, state?.teleop)
      : captureBlock(state?.calibration, state?.teleop);
  }
  function chooseStep(step) {
    calibrationStep = step;
    try {
      localStorage.setItem('helm-calibration-step', step);
    } catch {
      /* storage unavailable */
    }
    if (ctx.last) renderCalibration(ctx.last);
  }
  function chooseRole(role) {
    wristRole = role;
    calibrationStep = 'wrists';
    try {
      localStorage.setItem('helm-calibration-role', role);
      localStorage.setItem('helm-calibration-step', 'wrists');
    } catch {
      /* storage unavailable */
    }
    if (ctx.last) renderCalibration(ctx.last);
  }
  const listItems = (texts, className = '') =>
    texts.map((text) => Object.assign(document.createElement('li'), { textContent: text, className }));
  function renderCalibration(state) {
    const section = $('calibration');
    section.hidden =
      (!state.calibration && !state.head_alignment && !state.twin) || !teleopView(state.teleop).cards.calibration;
    if (section.hidden) return;
    const statuses = stepStatus(state);
    calibrationStep ??= firstStep(statuses);
    const step = calibrationStep,
      head = step === 'head';
    for (const button of document.querySelectorAll('#cal-steps button')) {
      const key = button.dataset.step,
        status = statuses[key];
      button.dataset.status = status.status;
      button.setAttribute('aria-current', key === step ? 'step' : 'false');
      button.querySelector('small').textContent = status.summary;
    }
    const next = (calibrationNext = nextStep(state, step, wristRole));
    $('cal-next').dataset.tone = next.tone;
    $('cal-next-text').textContent = next.text;
    const moves = Boolean(next.action && typeof next.action === 'object');
    $('cal-next-go').hidden = !moves;
    if (moves) $('cal-next-go').textContent = next.label;
    const checks = sessionChecks(state.teleop, step);
    $('cal-checks').hidden = checks.every((check) => check.ok);
    $('cal-checks').replaceChildren(
      ...checks.map((check) =>
        Object.assign(document.createElement('li'), {
          textContent: check.text,
          className: check.ok ? 'ok' : 'missing',
        }),
      ),
    );
    const warning = stepWarning(state, step);
    $('cal-warning').hidden = !warning;
    $('cal-warning').textContent = warning || '';
    $('cal-how-list').replaceChildren(...listItems(HOW[step]));
    $('cal-stills').hidden = step === 'twin';
    $('twin').hidden = step !== 'twin';
    if (step === 'twin') return;
    const calibration = head ? state.head_alignment : state.calibration;
    $('calibration-auto').textContent = stillLine(performance.now());
    const blocked = calibrationBlock(state);
    $('calibration-role').hidden = head;
    for (const button of document.querySelectorAll('#calibration-role button')) {
      button.setAttribute('aria-pressed', String(button.dataset.role === wristRole));
      button.disabled = !state.calibration;
    }
    const idle = !calibrationPending && Boolean(calibration) && !calibration.busy && !calibration.solving;
    $('calibration-capture').disabled = calibrationPending || Boolean(blocked);
    $('calibration-capture').title =
      blocked ||
      (head
        ? 'Average a stack of frames and find the tags; the head must stay still (P)'
        : 'Average a stack of frames and find the tags; the arm must stay still (P)');
    const stills = head ? calibration?.stills || 0 : calibration?.counts?.[wristRole]?.stills || 0;
    $('calibration-undo').disabled = !idle || !stills;
    $('calibration-solve').disabled =
      !idle || !(head ? calibration.tagged : Object.values(calibration.counts || {}).some((count) => count.tagged));
    $('calibration-solve').title = head
      ? "Fit the head camera's mount and the board to the run's stills"
      : "Fit both cameras to the run's stills";
    $('calibration-new').disabled = !idle;
    $('calibration-save').hidden = !head;
    $('calibration-save').disabled = !idle || !calibration?.result || Boolean(calibration.result.error);
    // The guide's next action is the card's primary button.
    const primary = {
      capture: 'calibration-capture',
      solve: 'calibration-solve',
      save: 'calibration-save',
      new: 'calibration-new',
    }[next.action];
    for (const id of ['calibration-capture', 'calibration-solve', 'calibration-save', 'calibration-new']) {
      $(id).classList.toggle('primary', id === primary);
    }
    $('calibration-counts').textContent = head ? headCountsText(calibration) : countsText(calibration);
    renderCalibrationProgress(state, head);
    const shown = calibration?.last;
    $('calibration-last').hidden = !shown;
    if (shown) {
      const thumb = $('calibration-thumb');
      thumb.hidden = !shown.thumbnail;
      const source = head ? 'head-alignment' : 'calibration';
      if (shown.thumbnail && thumb.dataset.still !== `${source}/${shown.name}`) {
        // Once per still, not every state.
        thumb.dataset.still = `${source}/${shown.name}`;
        thumb.src = `/api/helm/${source}/thumbnail?still=${encodeURIComponent(shown.name)}`;
      }
      $('calibration-last-text').textContent = head ? headLastText(shown) : lastText(shown);
    }
    const verdict = head ? headVerdict(calibration?.result) : wristVerdict(calibration?.result);
    $('cal-verdict').hidden = !verdict;
    if (verdict) {
      const stale = !solveCurrent(calibration);
      $('cal-verdict').dataset.level = verdict.level;
      $('cal-verdict-title').textContent =
        VERDICT_TITLES[verdict.level] + (stale ? ' · stills were added since: Solve again' : '');
      $('cal-verdict-reasons').replaceChildren(
        ...listItems(verdict.reasons),
        ...listItems(verdict.notes || [], 'note'),
      );
    }
    const lines = head ? headResultLines(calibration?.result) : resultLines(calibration?.result);
    $('cal-details').hidden = !lines.length;
    $('calibration-result').replaceChildren(
      ...lines.map((line) => {
        const item = document.createElement('li');
        const title = document.createElement('b');
        title.textContent = line.title;
        item.append(title, document.createTextNode(` ${line.text}`));
        if (line.bad) item.className = 'bad';
        return item;
      }),
    );
    $('calibration-error').hidden = !calibration?.error;
    $('calibration-error').textContent = calibration?.error || '';
  }
  const VERDICT_TITLES = {
    good: 'Good: ready to use',
    check: 'Usable: check the points below',
    redo: 'Not usable yet',
  };
  // Each wrist camera's stills against its target, with where in its image tags have been seen; or the head's stills,
  // how far it turned and tilted, and a map of its stills' poses with the head now. Rebuilt only when it changes.
  function renderCalibrationProgress(state, head) {
    const box = $('cal-progress');
    const progress = head ? headProgress(state.head_alignment, state.teleop) : wristProgress(state.calibration);
    const key = JSON.stringify([head, wristRole, progress]);
    if (box.dataset.key === key) return;
    box.dataset.key = key;
    if (!head) {
      box.replaceChildren(
        ...progress.map((row) => {
          const item = progressRow(
            row.label,
            row.count,
            row.target,
            `${row.count} of ${row.target} with tags` +
              (row.stills > row.count ? ` · ${row.stills - row.count} without` : ''),
          );
          item.classList.toggle('chosen', row.role === wristRole);
          item.append(coverageGrid(row.grid, row.seen));
          return item;
        }),
      );
      return;
    }
    box.replaceChildren(
      progressRow(
        'Head',
        progress.count,
        progress.target,
        `${progress.count} of ${progress.target} with tags` +
          (progress.stills > progress.count ? ` · ${progress.stills - progress.count} without` : ''),
      ),
      progressRow(
        'Turned',
        progress.turned,
        progress.spreadTarget,
        `${progress.turned.toFixed(0)}° of ${progress.spreadTarget}°`,
      ),
      progressRow(
        'Tilted',
        progress.tilted,
        progress.spreadTarget,
        `${progress.tilted.toFixed(0)}° of ${progress.spreadTarget}°`,
      ),
      headPlot(progress),
      Object.assign(document.createElement('p'), {
        className: 'muted cal-plot-note',
        textContent:
          'Each dot is a still ' +
          'where the head pointed (green: three or more tags, amber: fewer, a ring: none); the cross is the head now, ' +
          'the dashed box the spread to cover.',
      }),
    );
  }
  function progressRow(label, value, target, text) {
    const row = document.createElement('div');
    row.className = 'cal-row';
    row.dataset.done = String(value >= target);
    const name = Object.assign(document.createElement('span'), { className: 'cal-row-name', textContent: label });
    const bar = Object.assign(document.createElement('span'), { className: 'cal-bar' });
    const fill = document.createElement('span');
    fill.style.width = `${Math.round(100 * Math.min(1, value / target))}%`;
    bar.append(fill);
    row.append(
      name,
      bar,
      Object.assign(document.createElement('span'), { className: 'cal-row-text', textContent: text }),
    );
    return row;
  }
  function coverageGrid(grid, seen) {
    const box = Object.assign(document.createElement('span'), {
      className: 'cal-grid',
      title: `Tags seen in ${seen} of 12 parts of the image`,
    });
    box.setAttribute('role', 'img');
    box.setAttribute('aria-label', box.title);
    for (const row of grid) {
      for (const count of row)
        box.append(Object.assign(document.createElement('span'), { className: count ? 'seen' : '' }));
    }
    return box;
  }
  // The head's stills on a map of its turn (left to the left) and tilt (up at the top), its axes crossing at straight
  // ahead and level, the dashed box the ranges they should cover (headTarget), and a cross where the head is now.
  function headPlot(progress) {
    const NS = 'http://www.w3.org/2000/svg',
      W = 240,
      H = 132,
      PAN = 40,
      UP = 5,
      DOWN = -65;
    const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
    const x = (pan) => W / 2 - (clamp(pan, -PAN, PAN) * (W / 2 - 14)) / PAN;
    const y = (tilt) => 12 + ((UP - clamp(tilt, DOWN, UP)) * (H - 24)) / (UP - DOWN);
    const element = (name, attributes, text) => {
      const node = document.createElementNS(NS, name);
      for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, String(v));
      if (text) node.textContent = text;
      return node;
    };
    const svg = element('svg', {
      viewBox: `0 0 ${W} ${H}`,
      class: 'cal-plot',
      role: 'img',
      'aria-label': `The head's stills: turned ${progress.turned.toFixed(0)}°, tilted ${progress.tilted.toFixed(0)}°`,
    });
    svg.append(
      element('rect', { x: 0.5, y: 0.5, width: W - 1, height: H - 1, class: 'frame' }),
      element('line', { x1: x(0), y1: 4, x2: x(0), y2: H - 4, class: 'axis' }),
      element('line', { x1: 4, y1: y(0), x2: W - 4, y2: y(0), class: 'axis' }),
      element('text', { x: 6, y: y(0) - 4, class: 'label' }, 'left'),
      element('text', { x: W - 6, y: y(0) - 4, class: 'label end' }, 'right'),
      element('text', { x: x(0) + 4, y: 12, class: 'label' }, 'up'),
      element('text', { x: x(0) + 4, y: H - 5, class: 'label' }, 'down'),
    );
    const box = progress.box;
    if (box) {
      svg.append(
        element('rect', {
          x: x(box.pan[1]),
          y: y(box.tilt[1]),
          width: x(box.pan[0]) - x(box.pan[1]),
          height: y(box.tilt[0]) - y(box.tilt[1]),
          class: 'target',
        }),
      );
    }
    for (const point of progress.points) {
      const dot = element('circle', {
        cx: x(point.pan),
        cy: y(point.tilt),
        r: 3.5,
        class: point.tags >= 3 ? 'still' : point.tags ? 'still few' : 'still none',
      });
      dot.append(
        element(
          'title',
          {},
          `${point.name}: ${point.tags} tag${point.tags === 1 ? '' : 's'}, turned ` +
            `${point.pan.toFixed(1)}°, tilted ${point.tilt.toFixed(1)}°`,
        ),
      );
      svg.append(dot);
    }
    if (progress.now) {
      const cx = x(progress.now.pan),
        cy = y(progress.now.tilt);
      svg.append(
        element('path', { d: `M${cx - 7} ${cy}h14M${cx} ${cy - 7}v14`, class: 'now' }),
        element('circle', { cx, cy, r: 5, class: 'now' }),
      );
    }
    return svg;
  }
  async function calibrationAction(action, payload = {}, timeoutMs = 15000) {
    if (calibrationPending) return;
    calibrationPending = true;
    if (ctx.last) renderCalibration(ctx.last);
    const role = calibrationRole(),
      head = headSelected();
    let note = null,
      tone = 'bad';
    try {
      const path = head ? `/api/helm/head-alignment/${action}` : `/api/helm/calibration/${action}`;
      const state = await request(path, head ? {} : payload, timeoutMs);
      render(state);
      if (action === 'capture') {
        // From the reply: the page's state may keep an older poll.
        const still = (head ? state?.head_alignment : state?.calibration)?.last;
        [note, tone] = [stillOutcome(still, null, role), still?.tags?.length ? 'good' : 'bad'];
      }
    } catch (error) {
      $('calibration-error').hidden = false;
      $('calibration-error').textContent = error.message;
      if (action === 'capture') note = stillOutcome(null, error.message, role);
    } finally {
      if (note) {
        // The card says it for NOTE_MS; the status line, until the next message.
        stillNote = { text: note, until: performance.now() + NOTE_MS };
        say(note, tone);
      }
      calibrationPending = false;
      if (ctx.last) renderCalibration(ctx.last);
    }
  }
  function captureStill() {
    if (calibrationBlock(ctx.last) === null) calibrationAction('capture', { role: calibrationRole() });
  }
  // Calibrate: the still a pause takes once the arms have held SETTLE_MS (teleop_mode.js), checked every 100 ms.
  setInterval(() => {
    const now = performance.now();
    if (pauseStill.due(ctx.last?.teleop, now, teleopView(ctx.last?.teleop).mode)) captureStill();
    if (ctx.last && !$('calibration').hidden) $('calibration-auto').textContent = stillLine(now);
  }, 100);
  for (const button of document.querySelectorAll('#cal-steps button'))
    button.onclick = () => chooseStep(button.dataset.step);
  for (const button of document.querySelectorAll('#calibration-role button')) {
    button.onclick = () => chooseRole(button.dataset.role);
  }
  $('cal-next-go').onclick = () => {
    const action = calibrationNext?.action;
    if (action?.step) chooseStep(action.step);
    else if (action?.role) chooseRole(action.role);
  };
  $('calibration-capture').onclick = captureStill;
  $('calibration-undo').onclick = () => calibrationAction('undo', { role: calibrationRole() });
  $('calibration-solve').onclick = () => calibrationAction('solve', {}, 600000);
  $('calibration-new').onclick = () => calibrationAction('new');
  // A solve that is not usable saves only on a second press within 4 s (asked in the page: embedded browsers suppress
  // confirm()); the headset's 3D view and model would draw through its mount.
  let saveArmed = 0;
  $('calibration-save').onclick = () => {
    if (headVerdict(ctx.last?.head_alignment?.result)?.level === 'redo' && performance.now() > saveArmed) {
      saveArmed = performance.now() + 4000;
      $('calibration-save').textContent = 'Save anyway? It is not usable';
      setTimeout(() => {
        if (performance.now() > saveArmed) $('calibration-save').textContent = 'Save alignment';
      }, 4100);
      return;
    }
    saveArmed = 0;
    $('calibration-save').textContent = 'Save alignment';
    calibrationAction('save');
  };

  // The digital twin's correction (helm.twin), drawing only: Apply saves the proposal, Remove takes it away. It is the
  // calibration card's third step.
  let twinPending = false;
  function renderTwin(state) {
    const twin = state.twin;
    if (!twin) return;
    $('twin-apply').disabled = twinPending || !twinCanApply(twin);
    $('twin-apply').classList.toggle('primary', !$('twin-apply').disabled);
    $('twin-clear').disabled = twinPending || twin.busy || !twin.applied;
    $('twin-status').textContent = twinStatusText(twin);
    $('twin-lines').replaceChildren(
      ...twinLines(twin).map((line) => {
        const item = document.createElement('li');
        const title = document.createElement('b');
        title.textContent = line.title;
        item.append(title, document.createTextNode(line.title ? ` ${line.text}` : line.text));
        if (line.bad) item.className = 'bad';
        return item;
      }),
    );
    $('twin-error').hidden = !twin.error;
    $('twin-error').textContent = twin.error || '';
  }
  async function twinAction(action) {
    if (twinPending) return;
    twinPending = true;
    if (ctx.last) renderTwin(ctx.last);
    try {
      render(await request(`/api/helm/twin/${action}`, {}));
    } catch (error) {
      $('twin-error').hidden = false;
      $('twin-error').textContent = error.message;
    } finally {
      twinPending = false;
      if (ctx.last) renderTwin(ctx.last);
    }
  }
  $('twin-apply').onclick = () => twinAction('apply');
  $('twin-clear').onclick = () => twinAction('clear');

  // Splat maps: a head scene capture in a live session, and the captures and maps (helm.maps).
  let mapSeconds = 30,
    mapsPending = false;
  function renderMaps(state) {
    const maps = state.maps,
      section = $('maps');
    section.hidden = !maps;
    if (!maps) return;
    const blocked = mapCaptureBlock(maps, state.teleop);
    for (const button of document.querySelectorAll('#maps-seconds button')) {
      button.setAttribute('aria-pressed', String(Number(button.dataset.seconds) === mapSeconds));
      button.disabled = mapsPending || maps.busy;
    }
    $('maps-capture').disabled = mapsPending || Boolean(blocked);
    $('maps-capture').textContent = maps.busy ? 'Capturing…' : `Capture ${mapSeconds} s`;
    $('maps-status').textContent = mapStatusText(maps) + (blocked && !maps.busy ? ` · ${blocked}` : '');
    $('maps-list').replaceChildren(
      ...mapLines(maps).map((line) => {
        const item = document.createElement('li');
        const title = document.createElement('b');
        title.textContent = line.title;
        item.append(title, document.createTextNode(` ${line.text}`));
        if (line.bad) item.className = 'bad';
        return item;
      }),
    );
    $('maps-error').hidden = !maps.error;
    $('maps-error').textContent = maps.error || '';
  }
  async function captureMap() {
    if (mapsPending || mapCaptureBlock(ctx.last?.maps, ctx.last?.teleop) !== null) return;
    mapsPending = true;
    if (ctx.last) renderMaps(ctx.last);
    try {
      render(await request('/api/helm/maps/capture', { seconds: mapSeconds }, (mapSeconds + 90) * 1000));
    } catch (error) {
      $('maps-error').hidden = false;
      $('maps-error').textContent = error.message;
    } finally {
      mapsPending = false;
      if (ctx.last) renderMaps(ctx.last);
    }
  }
  for (const button of document.querySelectorAll('#maps-seconds button')) {
    button.onclick = () => {
      mapSeconds = Number(button.dataset.seconds);
      if (ctx.last) renderMaps(ctx.last);
    };
  }
  $('maps-capture').onclick = captureMap;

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
