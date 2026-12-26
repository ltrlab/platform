import { createSetupViews } from './helm_setup_views.js';
import { createTuneCheckViews } from './helm_tune_check.js';
import { createManualTuning } from './helm_manual_tuning.js';
import { SettingsPanel } from './settings.js';
import { LiveCameraView } from './camera_live.js';
import { PedalControls, presentation, recordingLabel, recordingMode, StateOrder } from './pedals.js';
import { steadyView } from './steady.js';
import { LiveReplayCard, ReplayView, replayTelemetry, linkedEpisode } from './replay.js';
import {
  canSwitchPolicyTask,
  driverText,
  HOLD_STILL,
  policyLabel,
  policyNote,
  policyOptions,
  policyStats,
  switchLabel,
} from './policy.js';
import { GRIP_SETTINGS, gripLive, gripSettingText, gripSliderValue, gripView } from './grip.js';
import { upsView } from './ups.js';
import { powerView } from './power.js';
import { bridgeView, headsetLinks, networkView } from './network.js';
import { headView, lookView, signedDegrees } from './head.js';
import { taskNameView, taskView, tidyTask } from './task_view.js';
import { agentView } from './agent_view.js';
import { HeadsetMirror } from './headset_mirror.js';
import { SimOverview } from './sim_overview.js';
import { headSetupView } from './head_setup.js';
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
import { jointZeroBlocked, jointZeroResult, jointZeroStatus, pendingLines, zeroChoices } from './joint_zero.js';
import {
  headsetArm,
  inputChoice,
  knownInput,
  knownMode,
  modeCards,
  modeChoice,
  NO_RECORDING,
  NOTE_MS,
  PauseStill,
  pauseStillText,
  sessionInput,
  sessionMode,
  STILL_PENDING,
  stillOutcome,
  stillTaking,
} from './teleop_mode.js';

// Helm operator page. Reads /api/helm/state; every action needs the session token.
const $ = (id) => document.getElementById(id);
const DEG = 180 / Math.PI;
const cards = new Map();
let token = null,
  last = null,
  busy = false,
  lockNoticeShown = false;
let replayView = null; // Built once the page's other panels are; showTab may run before.
let replayCard = null; // Teleop's live replay card, built with replayView.
let policyListing = null,
  policyListedAt = -Infinity; // Policy mode's choices, read from Minerva when Teleop opens.
// Teleop's mode (teleop_mode.js), remembered in this browser: Direct, Calibrate or Policy.
let teleopMode = 'direct';
try {
  teleopMode = knownMode(localStorage.getItem('helm-teleop-mode'));
} catch {
  /* storage unavailable */
}
// Teleop's input (teleop_mode.js), remembered in this browser too: the GELLO leaders or the headset's controllers.
let teleopInput = 'gello';
try {
  teleopInput = knownInput(localStorage.getItem('helm-teleop-input'));
} catch {
  /* storage unavailable */
}
const pauseStill = new PauseStill(); // Calibrate: the still a pause takes.
const responseMeta = new WeakMap(),
  stateOrder = new StateOrder();
let requestId = 0;
let pendingConfirm = null; // An open live confirmation: {kind: 'start' | 'stop' | 'grant', arm}

const signed = (q, digits = 3) =>
  q == null || !Number.isFinite(q) ? '—' : `${q < 0 ? '−' : '+'}${Math.abs(q).toFixed(digits)}`;
const range = (entry) => `${signed(entry.min_rad, 2)} … ${signed(entry.max_rad, 2)} rad`;

async function request(path, payload, timeoutMs = payload === undefined ? 3000 : 15000) {
  const meta = { id: ++requestId, startedAt: performance.now() };
  const options =
    payload === undefined
      ? { cache: 'no-store', signal: AbortSignal.timeout(timeoutMs) }
      : {
          method: 'POST',
          cache: 'no-store',
          signal: AbortSignal.timeout(timeoutMs),
          body: JSON.stringify(payload),
          headers: { 'Content-Type': 'application/json', 'X-Helm-Token': token || '' },
        };
  const response = await fetch(path, options);
  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }
  if (response.status === 401 && data?.login) location.href = '/login'; // Helm on Minerva: the session ended.
  if (!response.ok) throw new Error(data?.error || `Helm returned HTTP ${response.status}`);
  if (data && typeof data === 'object') responseMeta.set(data, meta);
  return data;
}

const STATUS = {
  check: 'check-status',
  limits: 'action-status',
  leaders: 'leaders-status',
  teleop: 'teleop-status',
  tune: 'tune-status',
  settings: 'settings-status',
  replay: 'replay-status',
};

function say(text, kind = '') {
  const status = $(STATUS[document.body.dataset.tab] || 'action-status');
  status.textContent = text;
  status.className = kind;
}

async function act(path, payload, done) {
  if (busy) return;
  busy = true;
  try {
    render(await request(path, payload));
    if (done) say(typeof done === 'function' ? done() : done, 'good');
  } catch (error) {
    say(error.message, 'bad');
  } finally {
    busy = false;
  }
}

// A joint card's steps: the arms' endpoints, or the head's (Head section, below).
const ARM_API = { limits: '/api/helm/limits', direction: '/api/helm/direction' };
function build(row, api = ARM_API) {
  const card = document.createElement('div');
  card.className = 'joint';
  card.innerHTML = `<div class="joint-top"><div><span class="joint-name"></span><span class="motor"></span></div>
      <span class="direction"><span class="chip" title="Motor-to-model direction"></span>
        <button class="flip" title="The model moves the opposite way: reverse it">Flip</button>
        <button class="accept" title="The model moves the same way as the arm">Looks right</button></span></div>
    <div class="bar" aria-hidden="true"><span class="zero"></span><span class="saved" hidden></span><span class="held" hidden></span><span class="now" hidden></span></div>
    <div class="numbers"><span>now<b class="v-now"></b></span><span>min<b class="v-min"></b></span><span>max<b class="v-max"></b></span><span>span<b class="v-span"></b></span></div>
    <div class="joint-foot"><span class="status" role="status"></span><button class="reset">Reset</button><button class="confirm primary">Confirm</button></div>`;
  card.querySelector('.joint-name').textContent = row.label;
  card.querySelector('.motor').textContent = row.name;
  card.querySelector('.reset').onclick = () =>
    act(api.limits, { action: 'reset', motor: row.name }, `Cleared the sweep for ${row.label}.`);
  card.querySelector('.confirm').onclick = () => {
    const undo = ['confirmed', 'changed'].includes(card.dataset.status);
    act(
      api.limits,
      { action: undo ? 'unconfirm' : 'confirm', motor: row.name },
      undo ? `${row.label} is no longer confirmed.` : `${row.label} confirmed. Save when you are done.`,
    );
  };
  if (row.direction && row.direction.editable !== false) {
    card.querySelector('.flip').onclick = () =>
      act(
        api.direction,
        { action: 'flip', joint: row.direction.joint },
        `Reversed the model direction for ${row.label}.`,
      );
    card.querySelector('.accept').onclick = () =>
      act(api.direction, { action: 'accept', joint: row.direction.joint }, `Direction confirmed for ${row.label}.`);
  } else {
    card.querySelector('.flip').remove();
    card.querySelector('.accept').remove();
  }
  return card;
}

function place(element, from, to, extent) {
  const at = (q) => 50 + Math.max(-1, Math.min(1, q / extent)) * 50;
  element.hidden = false;
  element.style.left = `${at(from)}%`;
  if (to !== undefined) element.style.width = `${Math.max(at(to) - at(from), 0.6)}%`;
}

function update(card, row, live) {
  const { saved, confirmed } = row;
  const untouched = !row.samples || (row.span_rad != null && row.span_rad < 0.02);
  const problem = untouched ? 'Not swept yet: move it to each end and hold there' : row.problem;
  const sameAsSaved =
    saved &&
    Number.isFinite(row.min_rad) &&
    row.min_rad >= saved.min_rad - 0.005 &&
    row.max_rad <= saved.max_rad + 0.005;
  let status, text;
  if (confirmed && row.changed_since_confirmed)
    [status, text] = ['changed', 'The range grew after confirming. Confirm again.'];
  else if (confirmed) [status, text] = ['confirmed', 'Confirmed. Save to keep it.'];
  else if (saved && (untouched || sameAsSaved)) [status, text] = ['saved', `Saved ${range(saved)}`];
  else if (!row.problem)
    [status, text] = [
      'ready',
      saved ? 'Wider than the saved range. Confirm to replace it.' : 'Both ends held. Confirm when this joint is done.',
    ];
  else if (saved) [status, text] = ['saved', `Saved ${range(saved)} · new sweep: ${problem}`];
  else [status, text] = ['sweeping', problem];
  if (row.jumps) text += ` · ${row.jumps} sudden jump${row.jumps > 1 ? 's' : ''} ignored`;
  if (row.discarded && !row.samples) text += ' · Reading jumped across a reconnect, so the unsaved sweep was discarded';
  else if (row.discarded) text += ' · earlier sweep discarded after a reconnect jump';
  card.dataset.status = status;
  card.querySelector('.status').textContent = text;

  card.querySelector('.v-now').textContent = signed(row.current_rad);
  card.querySelector('.v-min').textContent = signed(row.min_rad);
  card.querySelector('.v-max').textContent = signed(row.max_rad);
  card.querySelector('.v-span').textContent =
    row.span_rad == null ? '—' : `${row.span_rad.toFixed(3)} (${(row.span_rad * DEG).toFixed(0)}°)`;

  const values = [row.current_rad, row.min_rad, row.max_rad, saved?.min_rad, saved?.max_rad].filter(Number.isFinite);
  const extent = Math.max(0.5, ...values.map(Math.abs)) * 1.1;
  const [held, savedBox, now] = ['.held', '.saved', '.now'].map((s) => card.querySelector(s));
  if (Number.isFinite(row.min_rad)) place(held, row.min_rad, row.max_rad, extent);
  else held.hidden = true;
  if (saved) place(savedBox, saved.min_rad, saved.max_rad, extent);
  else savedBox.hidden = true;
  if (Number.isFinite(row.current_rad)) place(now, row.current_rad, undefined, extent);
  else now.hidden = true;

  const confirm = card.querySelector('.confirm');
  const undo = status === 'confirmed' || status === 'changed';
  confirm.textContent = undo ? 'Unconfirm' : 'Confirm';
  confirm.disabled = undo ? false : !(live && !row.problem);
  card.querySelector('.reset').disabled = !(row.samples || confirmed);

  const direction = row.direction;
  const chip = card.querySelector('.chip');
  if (direction) {
    chip.textContent = `${direction.sign > 0 ? '+1' : '−1'} ${direction.verified ? '✓' : '?'}`;
    chip.className = `chip ${direction.verified ? 'ok' : 'unsure'}`;
    chip.title = direction.verified ? 'Direction confirmed by the operator' : 'Direction not yet confirmed';
    for (const button of card.querySelectorAll('.flip, .accept')) button.disabled = !live;
    const accept = card.querySelector('.accept');
    if (accept) accept.hidden = direction.verified;
  } else {
    chip.hidden = true;
  }
}

// Gripper zero (helm.gripper_zero): an in-page confirmation, then the robot zeroes and saves that gripper.
let gripperZeroPending = false,
  gripperZeroError = null; // A refusal shows until a newer result arrives.
function gripperZeroBlocked(state) {
  if (['starting', 'running'].includes(state?.teleop?.phase)) return 'Stop the teleop session first.';
  if (['starting', 'running'].includes(state?.tune?.phase)) return 'Finish or stop the servo sweep first.';
  if (state?.check?.running) return 'Wait for Minerva Check to finish.';
  if (state?.robot?.connection && !['tether', 'robot'].includes(state.robot.connection)) return 'Choose Tether first.';
  return '';
}
function renderGripperZero(state) {
  const zero = state?.gripper_zero,
    busy = !!zero?.running || gripperZeroPending,
    blocked = gripperZeroBlocked(state);
  for (const block of document.querySelectorAll('.gripper-zero')) {
    const row = (state?.limits?.rows || []).find((r) => r.name === block.dataset.motor);
    block.querySelector('.gripper-reading').textContent = Number.isFinite(row?.current_rad)
      ? `reads ${row.current_rad.toFixed(3)} rad now · closed should read 0`
      : 'no live reading';
    const ask = block.querySelector('.gripper-zero-ask');
    ask.disabled = busy || !!blocked;
    ask.title = blocked;
    block.querySelector('.gripper-zero-yes').disabled = busy || !!blocked;
    if (busy || blocked) block.querySelector('.gripper-zero-confirm').hidden = true;
  }
  const node = $('gripper-zero-feedback'),
    last = zero?.last;
  if (busy) return;
  if (blocked) {
    node.textContent = blocked;
    node.classList.remove('bad');
    return;
  }
  if (gripperZeroError && !(last?.finished_at > gripperZeroError.at)) {
    node.textContent = gripperZeroError.message;
    node.classList.add('bad');
    return;
  }
  if (!last) return;
  const name = last.motor === 'left_gripper' ? 'Left gripper' : 'Right gripper';
  const value = (v) => (Number.isFinite(v) ? `${v.toFixed(4)} rad` : '—');
  node.classList.toggle('bad', !last.success);
  node.textContent = last.success
    ? `${name} zeroed: read ${value(last.before_rad)} before, ${value(last.after_save_rad ?? last.after_zero_rad)} after` +
      `${last.save_response_missing ? ' (the drive gave no reply to the save)' : ''}. Saved on the drive; power-cycle ` +
      'the arm, then check it still reads 0 when closed.'
    : `${name} not zeroed: ${last.error || 'the robot reported a failure'}`;
}
for (const block of document.querySelectorAll('.gripper-zero')) {
  const confirm = block.querySelector('.gripper-zero-confirm');
  block.querySelector('.gripper-zero-ask').onclick = () => {
    confirm.hidden = false;
  };
  block.querySelector('.gripper-zero-no').onclick = () => {
    confirm.hidden = true;
  };
  block.querySelector('.gripper-zero-yes').onclick = async () => {
    if (gripperZeroPending) return;
    gripperZeroPending = true;
    gripperZeroError = null;
    confirm.hidden = true;
    const node = $('gripper-zero-feedback');
    node.classList.remove('bad');
    node.textContent =
      `Zeroing the ${block.dataset.label}: the live view pauses, every drive is checked, then this one is ` +
      'zeroed and saved. Keep the jaws closed and still…';
    renderGripperZero(last);
    try {
      render(await request('/api/helm/grippers/zero', { motor: block.dataset.motor, confirm: true }, 90000));
    } catch (error) {
      gripperZeroError = { message: `Not zeroed: ${error.message}`, at: Date.now() / 1000 };
    } finally {
      gripperZeroPending = false;
      renderGripperZero(last);
    }
  };
}

// Joint zero (helm.joint_zero, Limits tab): choose arm joints and zero them at the zero pose, then Verify after the
// motors' power cycle, which records the arms' new reference; Helm then restarts to load it.
let jointZeroPending = null,
  jointZeroError = null; // A refusal shows until the next action.
const jointZeroChosen = new Set();
function renderJointZero(state) {
  const zero = state?.joint_zero,
    section = $('joint-zero');
  section.hidden = !zero;
  if (!zero) return;
  const blocked = jointZeroBlocked(state),
    busy = !!jointZeroPending || !!zero.running;
  const status = $('jz-status');
  status.textContent = jointZeroStatus(zero);
  status.classList.toggle('bad', !!zero.pending?.length);
  $('jz-pending').replaceChildren(
    ...pendingLines(zero).map((text) => {
      const item = document.createElement('li');
      item.textContent = text;
      return item;
    }),
  );
  $('jz-verify').hidden = !zero.pending?.length || !!zero.applied;
  $('jz-verify-go').disabled = busy || !!blocked || !$('jz-cycled').checked;
  $('jz-choose').disabled = busy || !!blocked;
  $('jz-blocked').textContent = busy ? '' : blocked;
  const choices = zeroChoices(state.limits?.rows),
    container = $('jz-joints');
  if (container.childElementCount !== choices.length) {
    container.replaceChildren(
      ...choices.map((choice) => {
        const label = document.createElement('label'),
          box = document.createElement('input');
        const reading = document.createElement('span');
        box.type = 'checkbox';
        box.dataset.motor = choice.motor;
        box.onchange = () => {
          if (box.checked) jointZeroChosen.add(choice.motor);
          else jointZeroChosen.delete(choice.motor);
          if (last) renderJointZero(last);
        };
        reading.className = 'jz-reading';
        label.append(box, document.createTextNode(choice.label), reading);
        return label;
      }),
    );
  }
  choices.forEach((choice, index) => {
    const label = container.children[index],
      box = label.querySelector('input');
    box.checked = jointZeroChosen.has(choice.motor);
    box.disabled = busy;
    label.querySelector('.jz-reading').textContent = choice.text;
  });
  const zeroButton = $('jz-zero'),
    count = jointZeroChosen.size;
  zeroButton.disabled = busy || !!blocked || !count;
  zeroButton.textContent = count ? `Zero ${count} joint${count === 1 ? '' : 's'} now` : 'Zero the chosen joints now';
  const node = $('jz-feedback'),
    result = jointZeroError || jointZeroResult(zero);
  node.textContent =
    jointZeroPending === 'zero'
      ? 'Zeroing: the live view pauses, every drive is checked, then the chosen ones are zeroed and saved. Keep the arm ' +
        'still…'
      : jointZeroPending === 'verify'
        ? 'Reading every drive, motors disabled…'
        : result?.text || zero.error || '';
  node.classList.toggle('bad', !jointZeroPending && (!!result?.bad || (!result && !!zero.error)));
}
async function jointZeroAction(action, payload) {
  if (jointZeroPending) return;
  jointZeroPending = action;
  jointZeroError = null;
  if (last) renderJointZero(last);
  try {
    render(await request(`/api/helm/joint-zero/${action}`, payload, 240000));
    if (action === 'zero') {
      jointZeroChosen.clear();
      $('jz-picker').hidden = true;
    } else {
      $('jz-cycled').checked = false;
    }
  } catch (error) {
    jointZeroError = { text: `${action === 'zero' ? 'Not zeroed' : 'Not verified'}: ${error.message}`, bad: true };
  } finally {
    jointZeroPending = null;
    if (last) renderJointZero(last);
  }
}
$('jz-choose').onclick = () => {
  $('jz-picker').hidden = false;
};
$('jz-cancel').onclick = () => {
  $('jz-picker').hidden = true;
  jointZeroChosen.clear();
  if (last) renderJointZero(last);
};
$('jz-cycled').onchange = () => {
  if (last) renderJointZero(last);
};
$('jz-zero').onclick = () => jointZeroAction('zero', { motors: [...jointZeroChosen], confirm: true });
$('jz-verify-go').onclick = () => jointZeroAction('verify', { confirm: true });

function render(state) {
  if (!state) return;
  const meta = responseMeta.get(state);
  if (meta && state !== last && !stateOrder.accept(state, meta.id)) return;
  const newlyReceived = state !== last;
  last = state;
  if (newlyReceived) pedalControls.update(state, meta?.startedAt);
  renderGripperZero(state);
  renderJointZero(state);
  if (!underTorque(state)) closeDisable(); // Nothing left to drop: the question no longer applies.
  token = state.action_token;
  const { feed, limits, robot, session } = state;
  $('robot-name').textContent = $('robot-name').title = `${robot.model} · ${robot.asset_id} · ${robot.address}`;
  // The connection is fixed while a teleop session, a sweep or a check uses it (the reader steps aside).
  const owner = state.live_view?.owner;
  const inUse = !!owner || ['running', 'starting'].includes(state.teleop?.phase) || !!state.check?.running;
  for (const button of document.querySelectorAll('#via button')) {
    const key = button.dataset.connection;
    const option = (robot.connections || []).find((c) => c.key === key);
    button.setAttribute('aria-pressed', String(key === robot.connection));
    button.disabled = !option || inUse;
    button.title = !option
      ? ''
      : key === 'tether'
        ? `USB Ethernet tether · ${option.address} · required for Minerva Check and live teleop`
        : `Minerva's Wi-Fi · ${option.address} · stopped reads and virtual teleop only`;
  }
  document.body.dataset.feed = feed.state;
  const live = feed.state === 'reading' && feed.fresh;
  $('feed-text').textContent =
    {
      reading: live ? `Live · frame ${feed.sequence} · ${Math.round(feed.age_seconds * 1000)} ms` : 'Live feed stale',
      connecting: 'Connecting…',
      reconnecting: 'Reconnecting…',
      waiting: 'Waiting for motors',
      fault: 'Connection failed',
    }[feed.state] || 'Not connected';
  if (owner && !state.link.running) $('feed-text').textContent = `Motors in use: ${owner}`;
  // The live view reads the arms whenever Minerva is online; Disconnect turns it off until Connect.
  const viewing = state.live_view ? state.live_view.enabled : state.link.running;
  const connect = $('connect');
  connect.textContent = viewing ? 'Disconnect' : 'Connect';
  connect.className = viewing ? 'danger' : 'primary';

  let banner = null,
    bad = false;
  if (['fault', 'connecting', 'reconnecting', 'waiting'].includes(feed.state))
    [banner, bad] = [feed.message, feed.state === 'fault'];
  else if (limits.saved_error) [banner, bad] = [`Saved limits were not loaded: ${limits.saved_error}`, true];
  else if (session.stale_lock_pid && !lockNoticeShown)
    banner = `Took over a calibration lock left by exited process ${session.stale_lock_pid}.`;
  else if (replacedFiles(state)) banner = replacedFiles(state);
  $('banner').hidden = !banner;
  $('banner').textContent = banner || '';
  $('banner').className = bad ? 'bad' : '';
  document.body.classList.toggle('has-banner', !!banner);

  const total = limits.rows.length;
  $('saved-summary').textContent = limits.saved_joints
    ? `Saved: ${limits.saved_joints}/${total} joints · ${new Date(limits.saved_at).toLocaleString()} · ${limits.path.split(/[\\/]/).pop()}`
    : `Nothing saved yet. Limits will be written to ${limits.path.split(/[\\/]/).pop()}.`;
  const save = $('save');
  save.disabled = !limits.pending;
  save.textContent = limits.pending ? `Save limits (${limits.pending})` : 'Save limits';

  const container = $('joints');
  if (!cards.size) {
    for (const [arm, title] of [
      ['left', 'LEFT ARM'],
      ['right', 'RIGHT ARM'],
      ['other', 'OTHER'],
    ]) {
      const group = limits.rows.filter((row) => row.arm === arm);
      if (!group.length) continue;
      const heading = document.createElement('div');
      heading.className = 'arm';
      heading.textContent = title;
      container.append(heading);
      for (const row of group) {
        const card = build(row);
        cards.set(row.name, card);
        container.append(card);
      }
    }
    container.append($('head-setup')); // The head's section stays after the arms.
  }
  for (const row of limits.rows) update(cards.get(row.name), row, live);
  renderLeaders(state.leaders);
  renderTeleop(state.teleop);
  replayView?.setTeleop(state.teleop, state.mode);
  renderGripFeedback(state.teleop);
  renderSteady(state.teleop);
  renderHead(state);
  renderHeadset(state);
  renderHeadSetup(state);
  renderCalibration(state);
  renderTwin(state);
  renderMaps(state);
  renderRecording(state);
  renderUps(state.ups);
  renderPower(state);
  renderAccess(state);
  renderTune(state.tune, state);
  renderCheck(state.check);
  settingsPanel.updateContext(state);
  renderGlobalControls(state);
  renderMode(state);
  renderTask(state);
  updateCameraView();
  publishTelemetry(state);
  renderPedals();
}

// Helm on Minerva (helm --on-robot): the GELLO bridge from the operator PC, and which device is in control. Only the
// device in control changes anything; any logged-in device can still Disable or Shut down. They take the place of the
// Via choice and the mode pill (on Minerva, Helm reaches the robot one way and always in robot mode), so the header
// still fits 1280 px; the details are in their tooltips.
let claimArmed = 0;
function renderAccess(state) {
  const onRobot = state.robot?.connection === 'robot';
  $('via').hidden = $('mode-pill').hidden = onRobot;
  const bridge = bridgeView(state.bridge),
    bridgePill = $('bridge-pill');
  bridgePill.hidden = bridge.hidden;
  if (!bridge.hidden) {
    bridgePill.textContent = bridge.text;
    bridgePill.dataset.tone = bridge.tone;
    bridgePill.title = bridge.title;
  }
  renderNetwork(state.network);
  renderPairing(state.pairing);
  const access = state.access || {},
    pill = $('access-pill'),
    claim = $('access-claim');
  pill.hidden = !access.enabled || !access.in_control;
  claim.hidden = !access.enabled || access.in_control;
  if (!access.enabled) return;
  pill.textContent = 'In control';
  pill.dataset.tone = 'good';
  pill.title = `This device (${access.device}) is in control of Helm`;
  claim.title =
    `View only: ${access.holder ? `${access.holder.device} has control` : 'no device has control'}. ` +
    'Any device can still Disable or Shut down.';
  if (performance.now() > claimArmed) claim.textContent = 'View only · Take control';
  document.body.dataset.viewOnly = String(!access.in_control);
}
// A release that replaced files the operator had saved on Minerva (helm.operator_files): the banner says where the
// saved copies are kept.
function replacedFiles(state) {
  return (state.operator_files?.notices || [])
    .filter((notice) => notice.kind === 'replaced')
    .map((notice) => notice.message)
    .join(' ');
}
$('access-claim').onclick = () => {
  const holder = last?.access?.holder;
  if (holder && performance.now() > claimArmed) {
    // Asked in the page: embedded browsers suppress confirm().
    claimArmed = performance.now() + 4000;
    $('access-claim').textContent = `Take control from ${holder.device}?`;
    return;
  }
  claimArmed = 0;
  act('/api/helm/control/claim', {}, 'This device is in control.');
};

const workspaceCtx = {
  $,
  DEG,
  act,
  build,
  pauseStill,
  poll: (...args) => poll(...args),
  range,
  render: (...args) => render(...args),
  request,
  say,
  showTab: (...args) => showTab(...args),
  signed,
  teleopView: (...args) => teleopView(...args),
  update,
  get last() {
    return last;
  },
  get busy() {
    return busy;
  },
  set busy(value) {
    busy = value;
  },
  get settingsPanel() {
    return settingsPanel;
  },
};

const {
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
} = createSetupViews(workspaceCtx);
const { renderCheck, renderLeaders, renderTune, tuneKey } = createTuneCheckViews(workspaceCtx);
const { renderManual } = createManualTuning(workspaceCtx);

// Mode is fixed at launch. The server enforces the same separation for every action.
function renderMode(state) {
  const simulation = state.mode === 'simulation';
  document.body.dataset.mode = simulation ? 'simulation' : 'robot';
  $('mode-pill').textContent = simulation ? 'Simulation only' : 'Robot mode';
  if (simulation) {
    $('feed-text').textContent = 'Physical robot disconnected';
    $('robot-name').textContent = $('robot-name').title = `${state.robot.model} · simulation on this PC`;
    if (['check', 'limits', 'tune'].includes(document.body.dataset.tab)) showTab('teleop');
  }
}

const modelViewerSource = $('model-view').getAttribute('src');
let modelViewerPaused = false;

function taskOwnsViewer(state) {
  return (
    state?.mode === 'simulation' &&
    state.teleop?.task_configured === true &&
    ['starting', 'running'].includes(state.teleop?.phase)
  );
}

function renderTaskViewer(state, cameras = false) {
  const taskWindow = taskOwnsViewer(state),
    paused = taskWindow || cameras;
  if (paused !== modelViewerPaused) {
    // Unload the duplicate WebGL document; hiding it leaves its animation loop running.
    $('model-view').src = paused ? 'about:blank' : modelViewerSource;
    modelViewerPaused = paused;
  }
  $('model-view').hidden = paused;
  $('task-window-note').hidden = !taskWindow;
  simOverview.update(state, taskWindow); // Streamed and asked for only while the task scene runs in simulation.
  $('model-heading').textContent = taskWindow ? 'TASK SCENE' : paused ? 'LIVE TELEMETRY' : 'MODEL & TELEMETRY';
}

function renderTask(state) {
  renderTaskName(state);
  const t = state.teleop,
    task = t?.task || {},
    configured = !!t?.task_configured;
  const running = ['starting', 'running'].includes(t?.phase),
    simulation = state.mode === 'simulation';
  const recording = task.recording || {},
    active = recording.active === true || recording.state === 'recording';
  const view = taskView(state);
  $('task-capability').textContent = simulation
    ? `${task.display_visual || 'Camera appearance is not reported yet.'} Dynamic object contacts with posed fingers; simulated arm response is not a validated coupled physics model. No synthetic grasp attachment.`
    : teleopView(t).mode === 'policy'
      ? "Records a policy rollout: the policy's stretches and your corrections in one episode, each frame labelled with who drove it. The export keeps each stretch and leaves out the holds and alignments between them."
      : 'Every session on Live both arms can record, with no setup, while the arms hold or follow. An episode that fails is kept as a partial file, and the next one starts in the same session.';
  $('task-setup').hidden = !view.setup.shown; // The simulator's task scene; the robot needs no setup.
  $('task-setup').disabled = !view.setup.enabled;
  $('task-setup').textContent = configured ? 'Task scene chosen' : 'Set up task';
  $('task-reset').hidden = !simulation;
  $('task-reset').disabled =
    !!t?.recording_fault || !task.available || !running || active || !['DISABLED', 'IDLE'].includes(t?.state);
  const button = $('task-record');
  button.disabled = !view.record.enabled;
  button.title = view.record.reason || (active ? 'Save this episode' : 'Start recording an episode');
  button.dataset.action = view.record.action;
  button.querySelector('span').textContent = view.record.label;
  $('task-last').hidden = !view.last;
  $('task-last').textContent = view.last || '';
  const progress = task.task || {};
  $('task-state').textContent =
    simulation && running && !active && !view.failure && view.record.enabled
      ? task.display_phase || progress.phase || progress.stage || view.status
      : view.status;
  $('task-cameras').hidden = simulation;
  $('task-cameras').textContent =
    task.camera_summary || 'Camera preflight starts with the bimanual session; all configured streams are required.';
  const summary = recording.state || (active ? 'recording' : running ? 'idle' : 'not started');
  $('task-recording').textContent =
    `Recording: ${summary}` +
    (Number.isFinite(recording.frames) ? ` · ${recording.frames} frames` : '') +
    (recording.path || recording.directory ? ` · ${recording.path || recording.directory}` : '') +
    (simulation
      ? task.cameras?.ready
        ? ' · simulated cameras rendered'
        : ''
      : task.cameras
        ? ` · cameras: ${Object.entries(task.cameras)
            .map(([name, c]) => `${name} ${c.error || (c.fresh || task.record_ready ? 'fresh' : 'waiting')}`)
            .join(', ')}`
        : '');
  // What the status line above does not say: the session's own log failing, or the capture.
  const error = t?.recording_fault || (task.failed && task.error) || '';
  $('task-error').hidden = !error;
  $('task-error').textContent = error;
}
for (const [id, action] of [
  ['task-setup', 'setup'],
  ['task-reset', 'reset'],
]) {
  $(id).onclick = () =>
    act('/api/helm/task', { action }, action === 'setup' ? 'Task scene chosen; start the session when ready.' : null);
}
let recordAskedAt = -Infinity;
$('task-record').onclick = () => {
  const { action } = $('task-record').dataset;
  // The button turns into Finish once the episode runs: a double click must not end what it just started.
  if (action === 'stop_record' && performance.now() - recordAskedAt < 1500) return;
  if (action === 'start_record') recordAskedAt = performance.now();
  act('/api/helm/task', { action });
};

// The Task box: the task each episode records, in the operator's words (task_view.js taskNameView). A poll never
// overwrites what is being typed: the box follows Helm only while it holds what Helm last put there, unfocused.
let taskNameSynced = null;
function renderTaskName(state) {
  const box = $('task-name-text');
  if (taskNameSynced === null || (box.value === taskNameSynced && document.activeElement !== box)) {
    const { inUse } = taskNameView(state, null);
    box.value = taskNameSynced = inUse;
  }
  const view = taskNameView(state, box.value);
  $('task-name').classList.toggle('missing', view.missing);
  $('task-name-use').disabled = !view.use.enabled;
  $('task-name-note').textContent = view.note;
  const list = $('task-name-earlier'),
    key = JSON.stringify(view.earlier);
  if (list.dataset.key !== key) {
    list.replaceChildren(
      ...view.earlier.map((text) => Object.assign(document.createElement('option'), { value: text })),
    );
    list.dataset.key = key;
  }
}
$('task-name').onsubmit = (event) => {
  event.preventDefault();
  const box = $('task-name-text'),
    task = tidyTask(box.value);
  act('/api/helm/task/name', { task }, () => {
    box.value = taskNameSynced = task;
    if (last) renderTaskName(last);
    return task ? `Each new episode records “${task}”.` : 'New episodes record no task.';
  });
};
$('task-name-text').oninput = () => last && renderTaskName(last);
$('task-name-text').onkeydown = (event) => {
  if (event.key !== 'Escape' || taskNameSynced === null) return;
  $('task-name-text').value = taskNameSynced; // Back to the task in use.
  if (last) renderTaskName(last);
};
$('task-name-text').onblur = () => last && renderTaskName(last);

// ---- Teleop workspace -------------------------------------------------------
const tcards = new Map();
const ENGAGED = ['ENGAGING', 'TELEOP'];
let teleopPhase = null;
const fixed = (q) => (q == null || !Number.isFinite(q) ? '—' : signed(q, 2));

function buildTeleop(joint) {
  const card = document.createElement('div');
  card.className = 'tjoint';
  card.innerHTML = `<div class="joint-top"><div><span class="joint-name"></span><span class="motor"></span><span class="gains"></span></div>
      <span class="direction"><span class="chip" title="Leader-to-robot direction"></span>
        <button class="flip" title="The robot moves opposite to the leader: reverse this route">Flip</button>
        <button class="accept" title="The robot moves with the leader">Looks right</button></span></div>
    <div class="tbar" aria-hidden="true"><span class="usable"></span><span class="mark leader" hidden></span>
      <span class="mark command" hidden></span><span class="mark measured" hidden></span></div>
    <div class="tnumbers"><span class="l">leader<b class="v-leader"></b></span><span>command<b class="v-command"></b></span>
      <span class="m">robot<b class="v-measured"></b></span></div>`;
  card.querySelector('.joint-name').textContent = joint.label;
  const route = joint.route;
  card.querySelector('.motor').textContent =
    `${joint.motor} ← ${route.leader} leader ch ${route.channel}${route.trigger ? ' (trigger)' : ''}`;
  card.querySelector('.flip').onclick = () =>
    act(
      '/api/helm/teleop/route',
      { action: 'flip', motor: joint.motor },
      `Reversed the ${joint.label} route. Watch the virtual arm and confirm.`,
    );
  card.querySelector('.accept').onclick = () =>
    act('/api/helm/teleop/route', { action: 'accept', motor: joint.motor }, `${joint.label} route confirmed.`);
  return card;
}

function updateTeleop(card, joint, editable) {
  const [lo, hi] = joint.operational;
  const at = (q) => `${Math.max(0, Math.min(100, ((q - lo) / (hi - lo)) * 100))}%`;
  const usable = card.querySelector('.usable');
  usable.style.left = at(joint.usable[0]);
  usable.style.width = `calc(${at(joint.usable[1])} - ${at(joint.usable[0])})`;
  for (const name of ['leader', 'command', 'measured']) {
    const mark = card.querySelector(`.mark.${name}`);
    mark.hidden = !Number.isFinite(joint[name]);
    if (!mark.hidden) mark.style.left = at(joint[name]);
    card.querySelector(`.v-${name}`).textContent = fixed(joint[name]);
  }
  const route = joint.route;
  card.querySelector('.gains').textContent =
    route.scale == null
      ? ''
      : `scale ×${route.scale.toFixed(2)} · ` +
        (route.reach > 0.995 ? 'full robot range' : `reaches ${Math.round(route.reach * 100)}% of the robot range`) +
        (route.overtravel > 0.05
          ? ` · stops at its limit ${route.overtravel.toFixed(2)} rad before the leader's end`
          : '');
  const chip = card.querySelector('.chip');
  chip.textContent = `${route.sign > 0 ? '+1' : '−1'} ${route.verified ? '✓' : '?'}`;
  chip.className = `chip ${route.verified ? 'ok' : 'unsure'}`;
  chip.title =
    (route.trigger
      ? '+1: the trigger angle increasing opens the gripper'
      : '+1: the leader and robot joint angles increase together') +
    (route.verified ? ' · verified' : ' · not verified yet');
  card.querySelector('.flip').disabled = !editable;
  const accept = card.querySelector('.accept');
  accept.disabled = !editable;
  accept.hidden = route.verified;
}

// The receiver's control law (guarded_config names it): its label in the status row and what it does.
const CONTROL_LAWS = {
  'direct-position-only': ['Position only', 'No velocity is sent: Kd damps and also drags against motion.'],
  'direct-velocity-feedforward': [
    'Velocity feed-forward',
    "Each joint's command speed is fed forward, so Kd damps about it instead of dragging. None is fed toward " +
      'an end inside its braking zone.',
  ],
  'direct-feedforward': [
    'Ramped feed-forward',
    'Each command ramps over the loop period with its velocity and friction fed forward.',
  ],
  'interpolated-feedforward': [
    'Interpolated feed-forward',
    'The receiver ramps each command over the loop period with its velocity and measured friction fed forward.',
  ],
};

function renderTeleop(t) {
  const tab = document.querySelector('.tab[data-tab=teleop]');
  tab.disabled = !t;
  tab.title = t ? '' : 'Start Helm with a teleop profile (scripts/helm.ps1 does this)';
  if (!t) {
    renderManual(null);
    if (document.body.dataset.tab === 'teleop') showTab('limits');
    return;
  }
  const running = t.phase === 'running',
    starting = t.phase === 'starting';
  // The Start note is only true while starting; the panel message takes over.
  if (teleopPhase === 'starting' && !starting) $('teleop-status').textContent = '';
  teleopPhase = t.phase;
  document.body.dataset.teleopState = t.state || t.phase;
  $('t-state').textContent =
    running && t.state ? t.state : { starting: 'Starting…', stopped: 'Stopped', fault: 'Fault' }[t.phase] || t.phase;
  const choice = t.receiver_choice || { mode: 'virtual' };
  const live = choice.mode === 'live';
  const tether = ['tether', 'robot'].includes(last?.robot?.connection); // Wired: the tether, or Helm on Minerva.
  $('t-receiver').textContent =
    running && t.receiver
      ? t.receiver + (t.live ? (t.live.motors_enabled ? ' · motors on' : ' · motors off') : '')
      : '—';
  $('t-cycle').textContent =
    running && t.cycle_ms ? `${t.cycle_ms.p50.toFixed(1)} / ${t.cycle_ms.p99.toFixed(1)} ms` : '—';
  const c = t.collision || {};
  const direct = c.mode === 'disabled';
  const collision = $('t-collision');
  const enforced = c.mode === 'motion';
  // Two-arm bound: the margin left between the arms' stopping boxes, or why they hold.
  const detail =
    c.clear == null
      ? '—'
      : enforced && c.holding
        ? `holding · ${c.holding}`
        : enforced
          ? c.clearance_m != null && c.clearance_m < 0.025
            ? `${Math.round(c.clearance_m * 1000)} mm margin`
            : 'clear'
          : !c.clear
            ? `contact: ${(c.shapes || []).join(' · ')}`
            : c.distance_m != null
              ? `${Math.round(c.distance_m * 1000)} mm to keep-out`
              : 'clear';
  collision.textContent = direct
    ? 'Disabled'
    : running
      ? `${c.mode === 'advisory' ? 'advisory · ' : enforced ? 'two-arm · ' : ''}${detail}`
      : c.mode || '—';
  collision.className = enforced
    ? c.holding
      ? 'near'
      : ''
    : c.clear === false
      ? 'bad'
      : c.distance_m != null
        ? 'near'
        : '';
  collision.title = direct
    ? 'No collision detection. Joint, speed, freshness and receiver limits still apply.'
    : enforced
      ? "Enforced: every move is certified clear of the other arm, with each joint's tracking bound and stop; " +
        'a move that could bring the arms together is slowed, else held. The body is not checked.'
      : c.mode !== 'advisory'
        ? ''
        : live
          ? 'Advisory: the target pose is checked every cycle, but nothing stops the arm on a contact.'
          : 'Advisory: the target pose is checked every cycle but the virtual receiver is not blocked.';
  // A running session's law as its receiver reports it; otherwise the law the next session starts with.
  const [lawLabel, lawTitle] = CONTROL_LAWS[t.control_law] || [],
    control = $('t-control');
  const ignored =
    !t.control_law_next &&
    running &&
    t.tuning?.enabled &&
    (t.control_law === 'direct-velocity-feedforward') !== (t.tuning.velocity_feedforward === true);
  control.textContent = lawLabel || '—';
  if (lawLabel && t.control_law_next)
    control.append(Object.assign(document.createElement('small'), { textContent: 'next session' }));
  control.className = ignored ? 'bad' : '';
  control.title = !lawLabel
    ? ''
    : (ignored ? "This session's receiver is not running Motor tuning's velocity " + 'feed-forward setting. ' : '') +
      lawTitle +
      (t.control_law_next && t.tuning?.enabled ? ' Switch it in Motor tuning, between sessions.' : '');
  $('t-message').textContent = t.message || '';
  // Live replay or policy mode: an episode or a policy drives the arms in place of the leaders; nothing is recorded.
  // Otherwise Teleop's mode chooses the cards: Direct records episodes, Calibrate takes stills, Policy starts one.
  const { replaying, policyMode, headOnly, mode, cards: shown } = teleopView(t);
  const policyChosen = mode === 'policy' && !headOnly && !replaying;
  const calibrating = mode === 'calibrate' && !replaying;
  const headsetDrives = shown.headset,
    agentDrives = shown.agent,
    by = headsetDrives ? 'the headset' : agentDrives ? 'the agent' : 'the leaders';
  $('t-title').textContent = replaying
    ? 'Replay an episode on the arms'
    : policyChosen
      ? 'Run a policy on the arms'
      : headOnly
        ? 'Steer the head with the headset'
        : calibrating
          ? `Calibrate the cameras with ${by}`
          : `Drive the arms with ${by}`;
  $('t-lead').textContent = replaying
    ? "Idle (I), then Enable (E) to hold, then Engage (T): the arms align to the episode's frame at the alignment " +
      'speed, then follow its recorded commands. T again pauses; Shutdown (X) returns slowly to the reference; ' +
      'Disable (H) removes torque.'
    : policyChosen
      ? "Idle (I), then Enable (E) to hold, then Engage (T): the arms align to the policy's first action at the " +
        'alignment speed, then the policy drives them. T again pauses; Shutdown (X) returns slowly to the reference; ' +
        'Disable (H) removes torque.'
      : headOnly
        ? 'Idle (I), then Enable (E) to hold the head, then Engage (T) to align it to the headset and follow it. T again ' +
          'holds; Return (X) takes it to its zero; Disable (H) removes its torque. The arms are left as they are.' +
          (calibrating
            ? ' Pause (pedal B or T) where its camera sees the tags: a second later Helm takes a still.'
            : '')
        : agentDrives
          ? 'Start the session, then Idle (I) and Enable (E) to hold: the agent then engages and drives the arms in ' +
            'small checked steps. T holds; Shutdown (X) returns slowly to the reference; Disable (H) removes torque; ' +
            'the foot switch stays in reach.'
          : headsetDrives
            ? 'Idle (I), then Enable (E) to hold, then Engage (T): an arm hanging at the reference rises to its ready pose ' +
              '(forearm forward, gripper level, about 30 cm ahead) at the alignment speed, any other stays where it is, ' +
              'and the grippers go to the triggers; then a held grip drags its arm. T or B/Y holds; Shutdown (X) returns ' +
              'slowly to the reference; Disable (H) removes torque.' +
              (calibrating
                ? " Bring a camera over the table's tags and pause (B/Y, pedal B or T): a second later Helm takes " +
                  'a still of the camera chosen below.'
                : '')
            : calibrating
              ? "Idle (I), then Enable (E) to hold, then Engage (T) to follow the leaders. Bring a camera over the table's tags " +
                'and pause (pedal B or T): a second later Helm takes a still of the camera chosen below. Resume for the next ' +
                'pose; Shutdown (X) returns slowly to the reference; Disable (H) removes torque. Nothing is recorded.'
              : 'Idle (I), then Enable (E) to hold, then Engage (T) to align with the leaders and follow them. T again holds; ' +
                'Shutdown (X) returns slowly to the reference; Disable (H) removes torque.';
  document.querySelector('.task-workflow').hidden = !shown.task;
  // No leaders: no triggers to push.
  document.querySelector('.grip-feedback').hidden = !shown.grip;
  replayCard?.render(replaying ? t.replay : null, {
    state: t.state,
    label: replaying ? replayView?.labelFor(t.replay.episode) : null,
  });
  renderPolicy(t, policyMode, running || starting);
  renderHeadsetArms(t, headsetDrives);
  renderAgent(t, agentDrives);
  // Return to zero: on the robot, between sessions (helm/arm_return.py; the sweep's loop runs it). One button for
  // both arms; while it runs the button is off and the line beside it says which arm is in hand.
  const returning = last?.arm_return?.run;
  const returnRunning = returning?.phase === 'running';
  $('t-return').hidden =
    !last?.arm_return || running || starting || (!returnRunning && !!last?.tune?.phase?.match(/running|starting/));
  $('t-return-all').disabled = returnRunning;
  $('t-return-status').textContent = returning?.message || '';
  $('t-return-status').dataset.tone = returning?.phase === 'failed' ? 'bad' : returning?.phase === 'done' ? 'good' : '';
  renderTeleopMode(t, mode);
  const where = t.target === 'jetson' ? "ON MINERVA'S JETSON" : 'ON THIS PC';
  const eyebrow = $('t-eyebrow');
  const kind =
    (replaying ? 'REPLAY' : policyChosen ? 'POLICY' : calibrating ? 'CALIBRATE' : 'TELEOP') +
    (headsetDrives ? ' · HEADSET' : agentDrives ? ' · AGENT' : '');
  eyebrow.textContent = live
    ? `${kind} · LIVE ${choice.arm === 'both' ? 'BOTH ARMS' : choice.arm === 'head' ? 'HEAD' : choice.arm.toUpperCase() + ' ARM'} ${where} · MOTORS MOVE · ${choice.arm === 'head' ? 'DISABLE (H) STOPS IT' : 'FOOT SWITCH IN REACH'}`
    : `${kind} · ${last?.mode === 'simulation' ? 'SIMULATED MINERVA' : 'VIRTUAL RECEIVER'}${choice.collision === 'motion' ? ' · TWO-ARM BOUND' : ''} ${where} · NO MOTORS MOVE`;
  eyebrow.className = `eyebrow ${live ? 'live' : 'warn'}`;
  for (const button of document.querySelectorAll('#t-target button')) {
    button.setAttribute('aria-pressed', String(button.dataset.target === t.target));
    button.disabled =
      running ||
      starting ||
      (live && button.dataset.target !== 'jetson') ||
      (last?.mode === 'simulation' && button.dataset.target !== 'pc');
    button.hidden =
      (last?.mode === 'simulation' && button.dataset.target !== 'pc') ||
      (last?.robot?.connection === 'robot' && button.dataset.target === 'pc'); // Helm on Minerva: never in Helm.
  }
  $('t-target').setAttribute(
    'data-single',
    String([...document.querySelectorAll('#t-target button')].filter((b) => !b.hidden).length < 2),
  );
  for (const button of document.querySelectorAll('#t-receiver-choice button')) {
    const liveButton = button.dataset.receiver === 'live';
    const choiceKey = liveButton ? button.dataset.arm : 'virtual';
    button.hidden =
      (last?.mode === 'simulation' && liveButton) ||
      (direct && !!button.dataset.collision) ||
      (Array.isArray(t.receiver_choices) && !t.receiver_choices.includes(choiceKey));
    if (!button.dataset.collision)
      button.title =
        liveButton && button.dataset.arm === 'head'
          ? "The head's servos alone, steered by the headset; the arms are left as they are. Loop on Minerva's Jetson only."
          : liveButton
            ? `${button.dataset.arm === 'both' ? 'Both arms' : `The ${button.dataset.arm} arm`}; ${direct ? 'no collision detection' : button.dataset.arm === 'both' ? 'two-arm collision bound enforced' : 'collision checks advisory'}. Loop on Minerva's Jetson only.`
            : `Virtual receiver; ${direct ? 'no collision detection' : 'collision checks advisory'}. No motors move.`;
    button.setAttribute(
      'aria-pressed',
      String(
        liveButton
          ? live && choice.arm === button.dataset.arm
          : !live && (choice.collision || null) === (button.dataset.collision || null),
      ),
    );
    button.disabled =
      running ||
      starting ||
      button.hidden ||
      (liveButton &&
        (t.target !== 'jetson' ||
          !t.live_available ||
          !tether ||
          (t.trial && button.dataset.arm !== (t.trial.motor.startsWith('left_') ? 'left' : 'right'))));
  }
  // Say why live is unavailable, instead of leaving the operator to guess at greyed-out buttons.
  const note =
    last?.mode === 'simulation'
      ? 'Simulation only · physical robot operations are unavailable in this process.'
      : running || starting
        ? ''
        : !t.live_available
          ? 'Live teleop needs a live block in the teleop profile.'
          : !tether
            ? 'Live teleop runs over the wired tether: choose Via Tether at the top.'
            : t.target !== 'jetson'
              ? "Live teleop runs its loop on Minerva's Jetson."
              : '';
  $('t-choice-note').textContent = note;
  $('t-choice-note').hidden = !note;
  if (
    pendingConfirm &&
    (pendingConfirm.kind === 'start'
      ? running || starting || !live || choice.arm !== pendingConfirm.arm
      : pendingConfirm.kind === 'stop'
        ? !running && !starting
        : false)
  )
    closeConfirm();
  const session = $('teleop-session');
  // Policy mode starts a policy session: the policy chosen in its card drives the arms.
  const policyStart = policyChosen && !running && !starting,
    unchosen = policyStart && !$('t-policy-choice').value;
  session.textContent =
    running || starting
      ? 'Stop session'
      : policyStart
        ? live
          ? 'Start LIVE policy session'
          : 'Start policy session'
        : live
          ? 'Start LIVE session'
          : 'Start session';
  session.className = running || starting || live ? 'danger' : 'primary';
  session.disabled = starting || unchosen;
  session.title = unchosen ? 'Choose a policy first' : '';
  // After a fault the receiver holds the arms where it stopped them: Return (X) lowers them once the operator has
  // cleared their path, H disables them (helm/teleop.py). The keys reach Helm in a fault, so the buttons do too.
  for (const button of document.querySelectorAll('.lifecycle button'))
    button.disabled =
      !running ||
      (!!t.fault && !['H', 'X'].includes(button.dataset.key)) ||
      (!!t.recording_fault && !['H', 'X'].includes(button.dataset.key));
  if (replaying || policyMode || (running && t.headset)) $('t-zero').disabled = true; // No leaders to zero.
  $('t-engage').innerHTML = ENGAGED.includes(t.state) ? 'Hold <kbd>T</kbd>' : 'Engage <kbd>T</kbd>';
  renderManual(t);
  $('t-tuning-summary').textContent = t.tuning?.enabled
    ? `${t.tuning.rows.filter((row) => row.follow).length} joints following · revision ${t.tuning.revision} · edit in Hold, Apply, then Engage.`
    : 'Inspect session speeds and receiver limits in Settings.';

  const container = $('teleop-joints');
  if (!t.joints.length) {
    if (tcards.size) {
      container.replaceChildren();
      tcards.clear();
    }
    return;
  }
  if (!tcards.size) {
    for (const [arm, title] of [
      ['left', 'LEFT ARM'],
      ['right', 'RIGHT ARM'],
    ]) {
      if (!t.joints.some((j) => j.motor.startsWith(arm))) continue; // A live session drives one arm.
      const heading = document.createElement('div');
      heading.className = 'arm';
      heading.textContent = title;
      container.append(heading);
      for (const joint of t.joints.filter((j) => j.motor.startsWith(arm))) {
        const card = buildTeleop(joint);
        tcards.set(joint.motor, card);
        container.append(card);
      }
    }
  }
  const editable = running && !ENGAGED.includes(t.state);
  for (const joint of t.joints) {
    const card = tcards.get(joint.motor);
    if (card) updateTeleop(card, joint, editable);
  }
}

// What Teleop shows: the chosen mode (teleop_mode.js), unless a replay or a policy session runs.
function teleopView(t) {
  const active = ['running', 'starting'].includes(t?.phase),
    choice = t?.receiver_choice || { mode: 'virtual' };
  const replaying = !!t?.replay && active,
    policyMode = !!t?.policy && active;
  const headOnly = choice.mode === 'live' && choice.arm === 'head'; // The head alone (helm/head_only.py).
  const mode = sessionMode(teleopMode, { policyMode }),
    input = sessionInput(teleopInput, t);
  return {
    replaying,
    policyMode,
    headOnly,
    mode,
    input,
    cards: modeCards(mode, { replaying, policyMode, headOnly, input }),
  };
}
function renderTeleopMode(t, mode) {
  for (const button of document.querySelectorAll('#t-mode button')) {
    const { allowed, reason } = modeChoice(button.dataset.mode, t, teleopMode);
    button.dataset.title ??= button.title;
    button.title = reason || button.dataset.title;
    button.setAttribute('aria-pressed', String(button.dataset.mode === mode));
    button.disabled = !allowed;
  }
  const { headOnly, input } = teleopView(t);
  for (const button of document.querySelectorAll('#t-input button')) {
    const { allowed, reason } = inputChoice(button.dataset.input, t, mode, { headOnly });
    button.dataset.title ??= button.title;
    button.title = reason || button.dataset.title;
    button.setAttribute('aria-pressed', String(button.dataset.input === input));
    button.disabled = !allowed;
  }
}
// The Agent input's card: which agent is connected to Helm's MCP endpoint, and the move it asked for.
function renderAgent(t, shown) {
  $('t-agent').hidden = !shown;
  if (!shown) return;
  const view = agentView(t, last?.agent);
  for (const [id, row] of [
    ['t-agent-link', view.link],
    ['t-agent-move', view.move],
  ]) {
    const element = $(id);
    element.querySelector('b').textContent = row.state;
    element.querySelector('small').textContent = row.detail;
    element.dataset.tone = row.tone;
  }
  $('t-agent-status').textContent = view.status;
  $('t-agent-grant-row').hidden = $('t-agent-grant-note').hidden = !view.grant.shown;
  $('t-agent-grant').checked = view.grant.checked;
  $('t-agent-grant-note').textContent = view.grant.note;
}
// Return to zero (helm/arm_return.py): both arms from where they rest back to their zero pose, slowly, the left and
// then the right, then disabled. One button and one confirmation: Helm connects and reads the arms itself.
$('t-return-all').onclick = () => {
  askConfirm(
    'return',
    'both',
    'Return both arms to zero?',
    [
      'Helm reads both arms, then returns the left arm and then the right to their zero pose, slowly, and disables them.',
      'Each arm moves as a whole along one line. An arm already at zero does not move.',
      'Nothing moves from a reading that is stale or outside its swept range: Helm stops and says which joint.',
      "The foot switch (e-stop) is in your hand throughout, and both arms' paths down are clear.",
    ],
    'Return to zero',
    () => act('/api/helm/arms/return-all', { confirm: true }, 'Returning both arms to zero: reading them first.'),
  );
};

// The operator's grant (helm/agent.py AgentGrant): the agent starts Live both-arm sessions and enables the motors
// itself. Switching it on asks for the live confirmation once; switching it off takes it back at once.
$('t-agent-grant').onchange = (event) => {
  const box = event.target;
  if (!box.checked) {
    act('/api/helm/agent/grant', { enabled: false }, 'The agent may no longer start sessions or enable the motors.');
    return;
  }
  box.checked = false; // Until confirmed.
  askConfirm(
    'grant',
    'both',
    'Let the agent start live sessions and enable the motors?',
    [
      'The agent may start a Live session on both arms, and power the motors (Idle, then Enable), with no one pressing a key.',
      'Keep the foot switch in reach of someone watching Minerva whenever this is on.',
      'Each session it starts checks first that both arms hang still in their reference pose.',
      'Its moves are checked against the joint ranges, its speed (at most 0.4 rad/s) and the arms, mast and head, ' +
        'but not the table or anything else around her.',
      'A session it starts is stopped, the arms lowered first, if the agent goes quiet for 5 minutes.',
      'It never presses Disable (H). It stays on until you switch it off, across restarts.',
    ],
    'Let the agent start and enable',
    () => act('/api/helm/agent/grant', { enabled: true }, 'The agent may start sessions and enable the motors.'),
  );
};

// The Headset input's card: each arm's grip and how its IK follows the hand (the worker's latest answer).
function renderHeadsetArms(t, shown) {
  $('t-headset').hidden = !shown;
  if (!shown) return;
  const view = ['running', 'starting'].includes(t.phase) ? t.headset : null;
  for (const arm of ['left', 'right']) {
    const row = $(`t-headset-${arm}`),
      driven = !view || view.loading || !!view.arms?.[arm];
    const { state, detail, tone } =
      !view || view.loading
        ? { state: '—', detail: '', tone: '' }
        : driven
          ? headsetArm(view.arms[arm], {
              raising: (view.raised || []).includes(arm),
              stage: t.state === 'TELEOP' ? 'following' : t.state === 'ENGAGING' ? 'aligning' : 'held',
            })
          : { state: 'Not in this session', detail: '', tone: '' };
    row.querySelector('b').textContent = state;
    row.querySelector('small').textContent = detail;
    row.dataset.tone = tone;
  }
  $('t-headset-status').textContent = !view
    ? 'Start session, then enter VR on the Quest.'
    : view.loading
      ? "Starting the headset's grab and drag."
      : view.error
        ? `Headset: ${view.error}`
        : view.compute_ms == null
          ? 'No answer from the headset yet: enter VR on the Quest.'
          : `IK ${view.compute_ms.toFixed(1)} ms · answer ${Math.round((view.answer_age_s ?? 0) * 1000)} ms old` +
            (view.stale_cycles ? ` · ${view.stale_cycles} late` : '');
}

async function sendKey(key) {
  if (key === 'T' && last?.teleop?.state === 'HOLD' && stillBusy()) {
    // The arms hold until the still is saved.
    say(STILL_PENDING, 'bad');
    return;
  }
  if (key === 'T') pauseStill.keyPause(last?.teleop, performance.now()); // Calibrate: T while following pauses.
  // Never dropped behind another pending action: H and X must always get through.
  try {
    render(await request('/api/helm/teleop/key', { key }));
  } catch (error) {
    say(error.message, 'bad');
  }
}

function onKey(event) {
  pedalControls.keydown(event);
  if (event.ctrlKey || event.metaKey || event.altKey || event.repeat) return;
  const stopKey = ['H', 'X'].includes(event.key.toUpperCase());
  const numericInput =
    event.target?.tagName === 'INPUT' &&
    ['number', 'checkbox'].includes(event.target.type) &&
    event.target.closest('#panel-settings');
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(event.target?.tagName) && !(numericInput && stopKey)) return;
  // X and H reach a running sweep from the Check tab too, where Minerva Check's live sweep is started.
  const sweeping = ['running', 'starting'].includes(last?.tune?.phase);
  if (document.body.dataset.tab === 'tune' || (sweeping && (stopKey || document.body.dataset.tab === 'check'))) {
    const key = event.key.length === 1 ? event.key.toUpperCase() : '';
    if (key === 'H') {
      event.preventDefault();
      requestDisable();
    } else if (key === 'X') {
      event.preventDefault();
      closeDisable();
      tuneKey(key);
    }
    return;
  }
  if (!['teleop', 'settings'].includes(document.body.dataset.tab) && !stopKey) return;
  if (!['running', 'starting'].includes(last?.teleop?.phase)) return;
  const key = event.key.length === 1 ? event.key.toUpperCase() : '';
  if (key === 'H') {
    event.preventDefault();
    requestDisable();
  } else if ('IETX'.includes(key) && key) {
    event.preventDefault();
    closeDisable();
    sendKey(key);
  } else if (key === 'O' && last?.teleop?.policy?.takeover) {
    // Take over from the policy, or hand back.
    event.preventDefault();
    sendKey(key);
  } else if (key === 'P' && !$('calibration').hidden) {
    // Calibrate shows the card.
    event.preventDefault();
    captureStill();
  } else if (key === 'Z') {
    event.preventDefault();
    setZero();
  }
}
document.addEventListener('keydown', onKey);
document.addEventListener('keyup', (event) => pedalControls.keyup(event));
// The 3D view is same-origin: keys pressed while it has focus still count.
$('model-view').addEventListener('load', () => {
  try {
    const doc = $('model-view').contentWindow.document;
    doc.addEventListener('keydown', onKey);
    doc.addEventListener('keyup', (event) => pedalControls.keyup(event));
  } catch {
    /* not ready */
  }
});
for (const button of document.querySelectorAll('.lifecycle button[data-key]')) {
  button.onclick = () => (button.dataset.key === 'H' ? requestDisable() : sendKey(button.dataset.key));
}
// Disable takes the torque off at once and the arms drop. While they hold under torque (a session past Idle, or a
// sweep) it asks first: H again or the dialog's button disables, Esc cancels, and T or X still hold or shut down.
function underTorque(state) {
  if (['running', 'starting'].includes(state?.tune?.phase)) return true;
  const lifecycle = state?.teleop?.state;
  return (
    ['running', 'starting'].includes(state?.teleop?.phase) && !!lifecycle && !['DISABLED', 'IDLE'].includes(lifecycle)
  );
}
function closeDisable() {
  if ($('disable-confirm').open) $('disable-confirm').close();
}
function disableNow() {
  closeDisable();
  return ['running', 'starting'].includes(last?.tune?.phase) ? tuneKey('H') : sendKey('H');
}
function requestDisable() {
  if ($('disable-confirm').open || !underTorque(last)) return disableNow();
  $('disable-confirm').showModal();
  $('disable-cancel').focus();
}
$('disable-go').onclick = disableNow;
$('disable-cancel').onclick = closeDisable;
async function setZero() {
  // Like H and X, never dropped behind another pending action.
  try {
    render(await request('/api/helm/teleop/zero', {}));
    say('Leader zero set and saved.', 'good');
  } catch (error) {
    say(error.message, 'bad');
  }
}
$('t-zero').onclick = setZero;
for (const button of document.querySelectorAll('#t-target button')) {
  button.onclick = () =>
    act('/api/helm/teleop/target', { target: button.dataset.target }, `The loop will run on ${button.textContent}.`);
}
for (const button of document.querySelectorAll('#via button')) {
  button.onclick = () =>
    act(
      '/api/helm/connection',
      { connection: button.dataset.connection },
      button.dataset.connection === 'tether'
        ? 'Helm reaches Minerva over the USB Ethernet tether.'
        : 'Helm reaches Minerva over Wi-Fi: stopped reads and virtual teleop only.',
    );
}
for (const button of document.querySelectorAll('#t-receiver-choice button')) {
  const arm = button.dataset.arm,
    collision = button.dataset.collision;
  button.onclick = () =>
    act(
      '/api/helm/teleop/receiver',
      arm ? { mode: 'live', arm } : collision ? { mode: 'virtual', collision } : { mode: 'virtual' },
      arm === 'both'
        ? 'Live on both arms: their motors are powered once the session reaches Idle.'
        : arm === 'head'
          ? 'Live on the head alone: its servos are powered once the session reaches Idle; the arms are left as they are.'
          : arm
            ? `Live on the ${arm} arm: its motors are powered once the session reaches Idle.`
            : collision
              ? 'Virtual receiver with the two-arm bound enforced: no motors move.'
              : 'Virtual receiver: no motors move.',
    );
}
// Asked in the page, not with window.confirm: embedded browsers (such as an IDE or
// assistant preview pane) suppress native dialogs, and confirm() then returns false.
// A live confirmation opens where the operator is: in Replay's ON THE ARMS box on Replay (its Play LIVE and Stop
// session), else in Teleop. Opened in Teleop's box while Replay showed, it was out of sight and Play LIVE seemed to do
// nothing (2026-12-20).
function askConfirm(kind, arm, title, items, action, onConfirm) {
  closeConfirm();
  const box = document.body.dataset.tab === 'replay' ? 'r' : 't';
  pendingConfirm = { kind, arm };
  $(`${box}-confirm-title`).textContent = title;
  $(`${box}-confirm-list`).replaceChildren(
    ...items.map((text) => Object.assign(document.createElement('li'), { textContent: text })),
  );
  const go = $(`${box}-confirm-go`);
  go.textContent = action;
  go.onclick = () => {
    closeConfirm();
    onConfirm();
  };
  $(`${box}-confirm`).hidden = false;
  $(`${box}-confirm`).scrollIntoView?.({ block: 'nearest' });
  $(`${box}-confirm-cancel`).focus();
}
function closeConfirm() {
  pendingConfirm = null;
  $('t-confirm').hidden = true;
  $('r-confirm').hidden = true;
}
$('t-confirm-cancel').onclick = closeConfirm;
$('r-confirm-cancel').onclick = closeConfirm;
$('teleop-session').onclick = () => {
  pedalControls.setTest(false);
  const t = last?.teleop;
  if (['running', 'starting'].includes(t?.phase)) {
    const stop = () => act('/api/helm/teleop/stop', {}, 'Teleop stopped.');
    const powered = t.live && ['HOLD', 'ENGAGING', 'TELEOP', 'SHUTDOWN'].includes(t.state);
    if (!powered) {
      closeConfirm();
      stop();
      return;
    }
    const head = t.live.arm === 'head';
    const arms = t.live.arm === 'both' ? 'Both arms are' : head ? 'The head is' : `The ${t.live.arm} arm is`;
    askConfirm(
      'stop',
      t.live.arm,
      `${arms} powered (${t.state}). Stop the session?`,
      head
        ? [
            'Returned to its zero first (as Return X does), then disabled.',
            'Disable (H) instead removes its torque at once: the head goes limp where it is.',
          ]
        : [
            'Lowered slowly to the reference first (as Shutdown X does), then disabled.',
            'Disable (H) instead removes torque at once: the arms go limp where they are.',
          ],
      'Stop',
      stop,
    );
    return;
  }
  if (teleopView(t).mode === 'policy') {
    startPolicy($('t-policy-choice').value);
    return;
  }
  const choice = t?.receiver_choice || { mode: 'virtual' };
  const headsetDrives = teleopView(t).cards.headset,
    agentDrives = teleopView(t).cards.agent,
    input = headsetDrives ? { headset: true } : agentDrives ? { agent: true } : {};
  if (choice.mode !== 'live') {
    act(
      '/api/helm/teleop/start',
      input,
      headsetDrives
        ? "Starting: loading the collision model and the headset's grab and drag."
        : agentDrives
          ? "Starting: loading the collision model and the agent's input."
          : 'Starting: loading the collision model and opening the leaders.',
    );
    return;
  }
  const arm = choice.arm,
    other = arm === 'left' ? 'right' : 'left';
  const direct = t?.collision?.mode === 'disabled';
  // The Headset input: the controllers drive the arms in the leaders' place.
  const headsetLine =
    'The headset drives the arms. Engage (T) raises each hanging arm to its ready pose at the ' +
    'alignment speed: the forearm swings forward, then up, and the gripper ends level about 28 cm ahead and 24 cm ' +
    'higher. Keep the space in front of the hands clear. Then a held grip drags its arm as the hand moves, at 1:1; ' +
    'letting go holds it. B or Y holds.';
  // The Agent input: an AI agent drives the arms through Helm's MCP endpoint once the motors are enabled.
  const agentLine =
    'An AI agent drives the arms after you Enable (E): it engages, moves in small steps each checked against the ' +
    'joint ranges, its speed (at most 0.4 rad/s) and the arms, mast and head, but not the table or objects. Stay at ' +
    'the robot: Hold (T), Return (X), Disable (H) and the foot switch stay yours.';
  if (arm === 'head') {
    askConfirm(
      'start',
      arm,
      'Start LIVE on the head?',
      [
        "The head's servos are powered when you press Idle (I); Enable (E) holds it where it rests, Engage (T) " +
          'raises it slowly toward the headset and follows it.',
        'Return (X) takes it back to straight ahead, then down to where it rested, before its torque goes.',
        "Nothing is in the head's way and its cables are clear through its whole range.",
        "Disable (H) removes its torque at once: the foot switch does not cut the head's power.",
        'The arms are left as they are: this session powers none of their motors.',
      ],
      'Start LIVE on the head',
      () =>
        act(
          '/api/helm/teleop/start',
          { confirm: true },
          'Starting LIVE on the head: its receiver, the servos limp until Idle.',
        ),
    );
    return;
  }
  if (arm === 'both') {
    askConfirm(
      'start',
      arm,
      'Start LIVE teleop on both arms?',
      [
        "Both arms' motors are powered when you press Idle (I).",
        'The foot switch (e-stop) is in reach.',
        'Both arms hang straight down in their reference pose, grippers closed, untouched until Idle.',
        direct
          ? 'Collision detection is disabled. Nothing checks the arms against each other or the body.'
          : 'Collision checks of one arm against the other are enforced: a move that could bring them together is ' +
            'slowed, else held. The hands stop about 30 cm apart. Nothing checks the arms against the body.',
        ...(headsetDrives ? [headsetLine] : []),
        ...(agentDrives ? [agentLine] : []),
      ],
      'Start LIVE on both arms',
      () =>
        act(
          '/api/helm/teleop/start',
          { confirm: true, ...input },
          'Starting LIVE on both arms: checking that they are still and in their reference pose, then the receiver.',
        ),
    );
    return;
  }
  askConfirm(
    'start',
    arm,
    `Start LIVE teleop on the ${arm} arm?`,
    [
      'Its motors are powered when you press Idle (I).',
      'The foot switch (e-stop) is in reach.',
      `The ${arm} arm hangs straight down in its reference pose, gripper closed, untouched until Idle.`,
      `The ${other} arm stays disabled.`,
      direct
        ? 'Collision detection is disabled. Nothing checks the arm against the body or the other arm.'
        : 'Collision checks are advisory: nothing stops the arm from reaching the body or the other arm.',
      ...(headsetDrives ? [headsetLine] : []),
      ...(agentDrives ? [agentLine] : []),
    ],
    `Start LIVE on the ${arm} arm`,
    () =>
      act(
        '/api/helm/teleop/start',
        { confirm: true, ...input },
        `Starting LIVE on the ${arm} arm: checking that it is still and in its reference pose, then the receiver.`,
      ),
  );
};

// Play on Minerva (Replay's ON THE ARMS): a session whose replay starts on one press. Helm powers the arms (Idle),
// holds them (Enable) and engages them (Engage), each once the one before has held, as the operator's own presses would;
// then Replay's controls play, pause, seek, change the speed and the episode. It stays on Replay.
function startReplay(episode, speed, label, { loop = 'off', playlist = [] } = {}) {
  const t = last?.teleop;
  if (!t || ['running', 'starting'].includes(t.phase)) return;
  pedalControls.setTest(false);
  const replay = { episode, speed, play: true, loop, ...(loop === 'list' ? { playlist } : {}) };
  const choice = t.receiver_choice || { mode: 'virtual' };
  if (choice.mode !== 'live') {
    act('/api/helm/teleop/start', { replay }, `Playing ${label} at ${speed}×: no motors move.`);
    return;
  }
  if (choice.arm === 'head') {
    say('A replay drives the arms: choose Left, Right or Both in Teleop first.', 'bad');
    return;
  }
  const arm = choice.arm,
    arms = arm === 'both' ? 'both arms' : `the ${arm} arm`;
  const direct = t.collision?.mode === 'disabled';
  askConfirm(
    'start',
    arm,
    `Play ${label} LIVE on ${arms} at ${speed}×?`,
    [
      `${arm === 'both' ? 'Both arms hang' : `The ${arm} arm hangs`} straight down in the reference pose, untouched.`,
      'The foot switch (e-stop) is in reach.',
      `On this one press Helm powers ${arms}, holds ${arm === 'both' ? 'them' : 'it'}, then moves ` +
        `${arm === 'both' ? 'them' : 'it'} to the episode's first frame at the alignment speed and plays it, ` +
        'grippers included. Set the workspace up as it was recorded and stand clear.',
      'Pause holds the frame; dragging the timeline or playing another episode moves the arms there at the ' +
        'alignment speed. Return (X) lowers them; Disable (H) cuts their torque.' +
        (loop !== 'off' ? ' It loops until you pause, hold or stop it.' : ''),
      direct
        ? 'Collision detection is disabled. Nothing checks the arms against each other or the body.'
        : arm === 'both'
          ? 'The two-arm collision bound is enforced as in teleop. Nothing checks the arms against the body.'
          : 'Collision checks are advisory: nothing stops the arm from reaching the body or the other arm.',
    ],
    `Play LIVE on ${arms}`,
    () =>
      act(
        '/api/helm/teleop/start',
        { confirm: true, replay },
        `Starting ${label} LIVE on ${arms}: checking that ${arm === 'both' ? 'they are' : 'it is'} still and in the reference pose, then the receiver.`,
      ),
  );
}

// Policy mode (Teleop's box): a policy drives the arms in a teleop session, started as Start session starts one,
// with the live confirmation; the choices are hold_still and the policies exported to Minerva (~/minerva/policies).
async function refreshPolicies(explicit = false) {
  policyListedAt = performance.now();
  try {
    policyListing = await request('/api/helm/policies');
    $('t-policy-status').textContent =
      policyListing.error ||
      policyListing.busy ||
      (explicit ? `${policyListing.policies.length} policies on Minerva.` : '');
  } catch (error) {
    policyListing = null;
    $('t-policy-status').textContent = `hold_still only: ${error.message}`;
  }
  const select = $('t-policy-choice'),
    chosen = select.value;
  select.replaceChildren(
    ...policyOptions(policyListing).map((option) => {
      const el = Object.assign(document.createElement('option'), {
        value: option.value,
        textContent: option.label,
        disabled: option.disabled,
        title: option.title || '',
      });
      if (option.task) el.dataset.task = option.task;
      return el;
    }),
  );
  if ([...select.options].some((option) => option.value === chosen && !option.disabled)) select.value = chosen;
  syncPolicyTaskPlaceholder();
}

function syncPolicyTaskPlaceholder() {
  const select = $('t-policy-choice'),
    selected = select.selectedOptions?.[0],
    defaultTask = selected?.dataset?.task || '';
  $('t-policy-task').placeholder = defaultTask
    ? `Default task: ${defaultTask}`
    : "Task instruction (uses the policy's default when blank)";
}

function renderPolicy(t, policyMode, active) {
  // Policy mode's card: the choice before a session; Start session starts it.
  $('t-policy-start').hidden = active || !teleopView(t).cards.policyStart;
  $('t-policy').hidden = !policyMode;
  if (!policyMode) return;
  const policy = t.policy,
    label = switchLabel(t.state, policy),
    rec = t.task?.recording || {},
    recActive = rec.active === true || ['starting', 'recording', 'stopping', 'finishing'].includes(rec.state),
    canSwitch =
      canSwitchPolicyTask(t.state, policy, recActive) && t.phase === 'running' && !t.fault && !t.recording_fault;
  $('t-policy-title').textContent = policy.policy || policyLabel(policy.spec);
  $('t-policy-stats').textContent = policyStats(policy);
  // Policy corrections: who drives, and O as a button (pedal B does it while the arms follow).
  $('t-policy-takeover').hidden = !policy.takeover;
  $('t-policy-driver').textContent = driverText(policy);
  $('t-policy-switch').hidden = !label;
  $('t-policy-switch').disabled = t.phase !== 'running' || !!t.fault || !!t.recording_fault;
  if (label) $('t-policy-switch').textContent = label;
  const liveTask = $('t-policy-live-task');
  liveTask.disabled = !canSwitch;
  if (document.activeElement !== liveTask) liveTask.value = policy.task || '';
  $('t-policy-task-apply').disabled = !canSwitch;
  $('t-policy-note').textContent = policyNote(t.state, policy);
  $('t-policy-error').hidden = !policy.error;
  $('t-policy-error').textContent = policy.error || '';
}

function startPolicy(spec) {
  const t = last?.teleop;
  if (!t || !spec || ['running', 'starting'].includes(t.phase)) return;
  pedalControls.setTest(false);
  const label = policyLabel(spec),
    task = ($('t-policy-task').value || '').trim(),
    policy = { policy: spec, takeover: true, ...(task ? { task } : {}) }; // Policy corrections: leaders connected.
  const choice = t.receiver_choice || { mode: 'virtual' };
  if (choice.mode !== 'live') {
    act('/api/helm/teleop/start', { policy }, `Starting the policy ${label}: no motors move.`);
    return;
  }
  if (choice.arm === 'head') {
    say('A policy drives the arms: choose Left, Right or Both first.', 'bad');
    return;
  }
  const arm = choice.arm,
    arms = arm === 'both' ? 'both arms' : `the ${arm} arm`;
  const direct = t.collision?.mode === 'disabled';
  askConfirm(
    'start',
    arm,
    `Run the policy ${label} LIVE on ${arms}?`,
    [
      `${arm === 'both' ? "Both arms'" : `The ${arm} arm's`} motors are powered when you press Idle (I).`,
      'The foot switch (e-stop) is in reach.',
      `${arm === 'both' ? 'Both arms hang' : `The ${arm} arm hangs`} straight down in the reference pose, untouched until Idle.`,
      spec === HOLD_STILL
        ? 'hold_still plans the reference pose: Engage aligns the arms to it and they hold there.'
        : "Enable (E) shows the policy's first action; Engage (T) moves the arms to it at the alignment speed, then the " +
          'policy drives the arms and grippers from the live cameras, anywhere its training went. Clear the workspace ' +
          'but for the task objects and stand clear.',
      'Hold (T) pauses; Shutdown (X) lowers the arms; Disable (H) removes torque at once. If the policy stops ' +
        'answering, the arms hold.',
      'Your leaders stay connected: Take over (pedal B or O) holds the arms, then Resume aligns them to the leaders at ' +
        'the alignment speed, so line the leaders up with the arms first.',
      direct
        ? 'Collision detection is disabled. Nothing checks the arms against each other or the body.'
        : arm === 'both'
          ? 'The two-arm collision bound is enforced as in teleop. Nothing checks the arms against the body.'
          : 'Collision checks are advisory: nothing stops the arm from reaching the body or the other arm.',
    ],
    `Run LIVE on ${arms}`,
    () =>
      act(
        '/api/helm/teleop/start',
        { confirm: true, policy },
        `Starting the policy ${label} LIVE on ${arms}: checking that ${arm === 'both' ? 'they are' : 'it is'} still and in the reference pose, then the receiver.`,
      ),
  );
}
$('t-policy-refresh').onclick = () => refreshPolicies(true);
$('t-policy-switch').onclick = () => sendKey('O');
$('t-policy-task-apply').onclick = () => {
  const task = ($('t-policy-live-task').value || '').trim();
  if (!task) {
    say('Enter a non-empty task instruction first.', 'bad');
    return;
  }
  act('/api/helm/teleop/policy_task', { task }, `Switched policy task to: ${task}`);
};
$('t-policy-live-task').addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !$('t-policy-task-apply').disabled) {
    event.preventDefault();
    $('t-policy-task-apply').click();
  }
});
$('t-policy-choice').onchange = () => {
  syncPolicyTaskPlaceholder();
  if (last) renderTeleop(last.teleop);
}; // Start session needs a choice.
for (const button of document.querySelectorAll('#t-mode button')) {
  button.onclick = () => {
    teleopMode = knownMode(button.dataset.mode);
    try {
      localStorage.setItem('helm-teleop-mode', teleopMode);
    } catch {
      /* storage unavailable */
    }
    if (teleopMode === 'policy' && !policyListing) refreshPolicies();
    if (last) render(last);
  };
}
for (const button of document.querySelectorAll('#t-input button')) {
  button.onclick = () => {
    teleopInput = knownInput(button.dataset.input);
    try {
      localStorage.setItem('helm-teleop-input', teleopInput);
    } catch {
      /* storage unavailable */
    }
    if (last) render(last);
  };
}

function showTab(name) {
  const chosen = document.querySelector(`.tab[data-tab=${name}]`);
  if (!chosen || chosen.disabled) name = 'check';
  // A live confirmation belongs to the tab it was asked on: leaving it answers no, rather than leave it open unseen.
  if (pendingConfirm && document.body.dataset.tab !== name) closeConfirm();
  document.body.dataset.tab = name;
  for (const tab of document.querySelectorAll('.tab[data-tab]')) {
    if (tab.dataset.tab === name) tab.setAttribute('aria-current', 'page');
    else tab.removeAttribute('aria-current');
  }
  for (const panel of ['check', 'limits', 'leaders', 'teleop', 'replay', 'tune', 'settings'])
    $(`panel-${panel}`).hidden = name !== panel;
  $('replay-stage').hidden = name !== 'replay';
  replayView?.setActive(name === 'replay');
  if (name === 'teleop' && performance.now() - policyListedAt > 30000) refreshPolicies();
  if (name === 'settings' && typeof settingsPanel !== 'undefined') settingsPanel.refresh();
  try {
    localStorage.setItem('helm-tab', name);
  } catch {
    /* storage unavailable */
  }
  updateCameraView();
  renderPedals();
}
// Settings -> Pedals is on screen: the only place the pedal test runs.
function pedalTestShown() {
  return document.body.dataset.tab === 'settings' && !$('settings-pedals').hidden;
}
function renderPedals() {
  const view = presentation(pedalControls.state, pedalControls.fresh());
  document.body.dataset.touchPhase = view.tone;
  document.body.dataset.sessionActive = String(['starting', 'running'].includes(pedalControls.state?.teleop?.phase));
  $('pedal-phase').dataset.tone = view.tone;
  // The older detail row must expire with the prominent phase bar, too.
  if (view.label === 'State unavailable') {
    document.body.dataset.teleopState = 'STALE';
    $('t-state').textContent = 'State unavailable';
  } else if (view.tone === 'fault') {
    document.body.dataset.teleopState = 'FAULT';
    $('t-state').textContent = (pedalControls.state?.teleop?.state || 'Fault') + ' · fault';
  }
  if (
    ['starting', 'running'].includes(pedalControls.state?.teleop?.phase) &&
    !['starting', 'running'].includes(pedalControls.state?.tune?.phase)
  )
    $('global-session-state').textContent =
      (pedalControls.state?.teleop?.replay
        ? 'Replay · '
        : pedalControls.state?.teleop?.policy
          ? 'Policy · '
          : 'Teleop · ') + view.label;
  $('pedal-phase-label').textContent = view.label;
  $('pedal-phase-detail').textContent = view.detail;
  for (const node of document.querySelectorAll('[data-phase-stage]')) {
    const current = node.dataset.phaseStage === view.stage;
    node.dataset.current = String(current);
    if (current) node.setAttribute('aria-current', 'step');
    else node.removeAttribute('aria-current');
  }
  const pendingA = pedalControls.pending.get('a');
  $('pedal-recording').textContent = pendingA
    ? pendingA.action === 'stop_record'
      ? 'Requesting finish…'
      : 'Requesting recording…'
    : recordingLabel(pedalControls.state?.teleop?.task);
  for (const button of document.querySelectorAll('[data-pedal]')) {
    const offer = pedalControls.offer(button.dataset.pedal);
    button.disabled = !offer.enabled;
    button.dataset.action = offer.action || '';
    button.querySelector('span').textContent =
      offer.label || { a: 'Record', b: 'Pause / resume', c: 'Next stage' }[button.dataset.pedal];
    button.title =
      offer.reason ||
      offer.warning ||
      (button.dataset.pedal === 'b' ? 'Pause holds position; motors stay enabled.' : '');
    button.dataset.tested = String(pedalControls.testMode && pedalControls.testLast === button.dataset.pedal);
    button.querySelector('small').textContent = pedalControls.testMode
      ? String(pedalControls.testCounts[button.dataset.pedal])
      : '';
  }
  if (pedalControls.testMode && !pedalTestShown()) pedalControls.setTest(false); // Leaving the page ends the test.
  $('pedal-test').disabled = !pedalControls.canTest() || !pedalControls.fresh();
  $('pedal-test').textContent = pedalControls.testMode ? 'End pedal test' : 'Test pedals';
  $('pedal-test').setAttribute('aria-pressed', String(pedalControls.testMode));
  $('pedal-test-status').hidden = !pedalControls.testMode;
  $('pedal-test-status').textContent = pedalControls.testMode
    ? 'Test only · no commands sent. ' +
      (pedalControls.testLast ? 'Last: ' + pedalControls.testLast.toUpperCase() : 'Press A, B or C.')
    : '';
  $('pedal-test-counts').hidden = !pedalControls.testMode;
  for (const chip of document.querySelectorAll('[data-test-pedal]')) {
    chip.querySelector('b').textContent = String(pedalControls.testCounts[chip.dataset.testPedal]);
    chip.dataset.last = String(pedalControls.testMode && pedalControls.testLast === chip.dataset.testPedal);
  }
  $('pedal-test-note').textContent = pedalControls.canTest()
    ? 'The test sends nothing to Minerva. It works only while no session runs, and ends when you leave this page.'
    : 'Stop the session to test the pedals: during a session they act.';
  const refused = performance.now() < pedalNotice.until ? pedalNotice.text : '';
  const warning = refused || pedalControls.state?.teleop?.pedals?.actions?.c?.warning;
  $('pedal-warning').hidden = !warning;
  $('pedal-warning').textContent = warning || '';
  $('pedal-warning').className = refused ? 'bad' : 'warn';
}
// Why the last press did nothing, right under the pedals for a few seconds.
let pedalNotice = { text: '', until: -Infinity };
const pedalControls = new PedalControls({
  request,
  onState: render,
  onError: (message) => {
    pedalNotice = { text: message, until: performance.now() + 6000 };
    say(message, 'bad');
    renderPedals();
  },
  onChange: renderPedals,
  context: () => ({
    tab: document.body.dataset.tab,
    hidden: document.hidden,
    confirming: !!pendingConfirm || $('disable-confirm').open,
    pedalTest: pedalTestShown(),
    noRecording: teleopView(last?.teleop).mode === 'calibrate' ? NO_RECORDING : '',
    stillPending: stillBusy() ? STILL_PENDING : '',
  }),
});
for (const button of document.querySelectorAll('[data-pedal]'))
  button.onclick = () => pedalControls.press(button.dataset.pedal);
$('pedal-test').onclick = () => pedalControls.setTest(!pedalControls.testMode);
setInterval(renderPedals, 100);
document.addEventListener('visibilitychange', renderPedals);
const cameraView = new LiveCameraView({ onView: (showing) => renderTaskViewer(last, showing) });
function updateCameraView() {
  const tab = document.body.dataset.tab;
  const scope =
    tab === 'teleop' ? 'teleop' : tab === 'settings' && !$('settings-cameras').hidden ? 'settings-cameras' : '';
  cameraView.updateContext(last, scope);
}
const settingsPanel = new SettingsPanel({
  request,
  navigate: showTab,
  onDisplay: publishTelemetry,
  onCameraView: updateCameraView,
});
$('open-motor-settings').onclick = () => {
  showTab('settings');
  settingsPanel.show('motors');
};
$('open-display').onclick = () => {
  showTab('settings');
  settingsPanel.show('display');
};
// Replay poses the model from the episode at the playhead; every other tab shows the live joints.
let replayPose = null,
  replaySequence = 0,
  replayBadge = 'REPLAY',
  viewerHeld = false;
function publishTelemetry() {
  const frame = $('model-view').contentWindow;
  const replaying = document.body.dataset.tab === 'replay' && !!replayPose;
  const telemetry = replaying ? replayPose : last?.telemetry;
  if (frame && !modelViewerPaused) {
    frame.postMessage(
      { type: 'helm-viewer-overlay', version: 1, settings: settingsPanel.display, telemetry },
      location.origin,
    );
    // The pose itself: Replay holds the model at the playhead; leaving Replay releases it to the live guide.
    if (replaying)
      frame.postMessage(
        {
          type: 'helm-viewer-pose',
          badge: replayBadge,
          positions: Object.fromEntries(replayPose.rows.map((row) => [row.joint, row.position])),
        },
        location.origin,
      );
    else if (viewerHeld) frame.postMessage({ type: 'helm-viewer-pose', positions: null }, location.origin);
    viewerHeld = replaying;
  }
  const reading = (telemetry?.rows || []).filter((row) => Number.isFinite(row.position));
  $('model-source').textContent = replaying
    ? 'Episode replay · recorded joints at the playhead'
    : reading.length
      ? `${reading[0].source === 'simulated' ? 'Virtual feedback' : 'Measured feedback'} · ${telemetry.stale ? 'stale' : Number.isFinite(telemetry.age_seconds) ? Math.round(telemetry.age_seconds * 1000) + ' ms old' : 'age unavailable'}`
      : 'No joint readings · reference pose';
}
$('model-view').addEventListener('load', () => publishTelemetry());
window.addEventListener('message', (event) => {
  if (event.origin !== location.origin || event.source !== $('model-view').contentWindow) return;
  if (
    event.data?.type === 'helm-viewer-selection' &&
    event.data.version === 1 &&
    (event.data.motor === '' || (last?.limits?.rows || []).some((row) => row.name === event.data.motor))
  )
    settingsPanel.selectMotor(event.data.motor); // '' is no joint selected.
});
function renderGlobalControls(state) {
  const sweeping = ['running', 'starting'].includes(state.tune?.phase);
  const running = ['running', 'starting'].includes(state.teleop?.phase);
  const visible = sweeping || running;
  $('global-controls').hidden = !visible;
  document.body.classList.toggle('has-controls', visible);
  $('global-session-state').textContent = sweeping
    ? `Servo task · ${state.tune.phase}`
    : `${state.teleop?.replay ? 'Replay' : state.teleop?.policy ? 'Policy' : 'Teleop'} · ${state.teleop?.state || state.teleop?.phase || 'stopped'}`;
  $('global-hold').hidden = sweeping;
  $('global-hold').disabled =
    !running ||
    !!state.teleop?.fault ||
    !!state.teleop?.recording_fault ||
    !['HOLD', 'ENGAGING', 'TELEOP'].includes(state.teleop?.state);
  $('global-hold').innerHTML = ENGAGED.includes(state.teleop?.state) ? 'Hold <kbd>T</kbd>' : 'Engage <kbd>T</kbd>';
  $('global-shutdown').disabled = !sweeping && !running; // Return (X) lowers a held arm after a fault too.
  $('global-disable').disabled = !visible;
}
$('global-hold').onclick = () => sendKey('T');
$('global-disable').onclick = requestDisable;
$('global-shutdown').onclick = () =>
  ['running', 'starting'].includes(last?.tune?.phase) ? tuneKey('X') : sendKey('X');
document.addEventListener('keydown', (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === ',') {
    event.preventDefault();
    showTab('settings');
  }
});
replayView = new ReplayView({
  request,
  elements: {
    list: $('replay-list'),
    listStatus: $('replay-list-status'),
    refresh: $('replay-refresh'),
    details: $('replay-details'),
    title: $('replay-title'),
    status: $('replay-status'),
    cameras: $('replay-cameras'),
    play: $('replay-play'),
    back: $('replay-back'),
    forward: $('replay-forward'),
    scrub: $('replay-scrub'),
    time: $('replay-time'),
    speed: $('replay-speed'),
    timeline: $('replay-timeline'),
    filter: $('replay-filter'),
    review: $('replay-review'),
    verdict: $('replay-verdict'),
    note: $('replay-note'),
    keep: $('replay-keep'),
    discard: $('replay-discard'),
    clear: $('replay-clear'),
    reviewStatus: $('replay-review-status'),
    live: $('replay-live'),
    liveReceiver: $('replay-live-receiver'),
    liveStart: $('replay-live-start'),
    liveLoop: $('replay-live-loop'),
    liveNow: $('replay-live-now'),
    liveSession: $('replay-live-session'),
    liveReturn: $('replay-live-return'),
    liveDisable: $('replay-live-disable'),
    liveStop: $('replay-live-stop'),
    liveStatus: $('replay-live-status'),
    stage: $('replay-stage'),
  },
  onLive: startReplay,
  onKey: (key) => sendKey(key),
  onStop: () => $('teleop-session').onclick(),
});
replayView.subscribe((view) => {
  replayPose = replayTelemetry(view, last?.telemetry, ++replaySequence);
  replayBadge = `REPLAY · frame ${view.index + 1} of ${view.series?.t?.length || '?'} · recorded joints`;
  publishTelemetry();
});
replayCard = new LiveReplayCard({
  elements: {
    card: $('t-replay'),
    title: $('t-replay-title'),
    time: $('t-replay-time'),
    track: document.querySelector('.live-replay-track'),
    fill: $('t-replay-fill'),
    frames: $('t-replay-frames'),
    note: $('t-replay-note'),
  },
});
for (const tab of document.querySelectorAll('.tab[data-tab]')) tab.onclick = () => showTab(tab.dataset.tab);
try {
  showTab(localStorage.getItem('helm-tab') || 'check');
} catch {
  showTab('check');
}
// A link to one recording opens it in Replay, once: the address goes back to Helm's own.
function openLinkedReplay() {
  const episode = linkedEpisode(location.hash);
  if (!episode) return;
  history.replaceState(null, '', location.pathname + location.search);
  showTab('replay');
  replayView.load(episode);
}
addEventListener('hashchange', openLinkedReplay);
openLinkedReplay();

$('connect').onclick = () => {
  const viewing = last?.live_view ? last.live_view.enabled : last?.link?.running;
  act(
    viewing ? '/api/helm/disconnect' : '/api/helm/connect',
    {},
    viewing
      ? 'Disconnected. CAN links are down; the live view stays off until Connect.'
      : 'Connecting. Motors stay disabled.',
  );
};
$('save').onclick = () => act('/api/helm/limits/save', {}, () => `Saved to ${last.limits.path}.`);
$('c-run').onclick = () => act('/api/helm/check/run', {}, 'Minerva Check started. Motors stay disabled.');
$('l-connect').onclick = () => {
  const connected = ['reading', 'connecting'].includes(last?.leaders?.state);
  act(
    connected ? '/api/helm/leaders/disconnect' : '/api/helm/leaders/connect',
    {},
    connected ? 'Leaders disconnected.' : 'Connecting the leaders (read-only).',
  );
};
$('l-capture').onclick = () => act('/api/helm/leaders/reference', {}, 'Leader zero set and saved.');
$('l-save').onclick = () => act('/api/helm/leaders/save', {}, () => `Saved to ${last.leaders.path}.`);
setTimeout(() => {
  lockNoticeShown = true;
}, 15000);

async function poll() {
  let state = null;
  try {
    if (!busy) state = await request('/api/helm/state');
  } catch (error) {
    document.body.dataset.feed = 'fault';
    pedalControls.disconnect();
    $('feed-text').textContent = 'Helm server unreachable';
  }
  if (state) {
    try {
      render(state);
    } catch (error) {
      // Helm answered and this page could not draw it: say so, not that the server is gone (2026-12-15: a stale
      // element in the Tune tab threw on every poll, and the page said the server was unreachable).
      console.error('Helm page error', error);
      document.body.dataset.feed = 'fault';
      $('feed-text').textContent = `Helm page error: ${error.message}. Reload the page`;
    }
  }
  setTimeout(poll, 250);
}
poll();
