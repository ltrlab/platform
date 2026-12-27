import { createLimitsViews } from './helm_limits_views.js';
import { createHelmControls } from './helm_controls.js';
import { createSetupViews } from './helm_setup_views.js';
import { createTuneCheckViews } from './helm_tune_check.js';
import { createManualTuning } from './helm_manual_tuning.js';
import { createHelmRuntime } from './helm_runtime.js';
import { StateOrder } from './pedals.js';
import { taskView } from './task_view.js';
import { agentView } from './agent_view.js';
import {
  headsetArm,
  inputChoice,
  knownInput,
  knownMode,
  modeCards,
  modeChoice,
  PauseStill,
  sessionInput,
  sessionMode,
  STILL_PENDING,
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

const pageCtx = {
  $,
  DEG,
  cards,
  pauseStill,
  range,
  responseMeta,
  signed,
  stateOrder,
  get token() {
    return token;
  },
  set token(v) {
    token = v;
  },
  get last() {
    return last;
  },
  set last(v) {
    last = v;
  },
  get busy() {
    return busy;
  },
  set busy(v) {
    busy = v;
  },
  get lockNoticeShown() {
    return lockNoticeShown;
  },
  set lockNoticeShown(v) {
    lockNoticeShown = v;
  },
  get requestId() {
    return requestId;
  },
  set requestId(v) {
    requestId = v;
  },
  get pendingConfirm() {
    return pendingConfirm;
  },
  set pendingConfirm(v) {
    pendingConfirm = v;
  },
  get policyListing() {
    return policyListing;
  },
  set policyListing(v) {
    policyListing = v;
  },
  get policyListedAt() {
    return policyListedAt;
  },
  set policyListedAt(v) {
    policyListedAt = v;
  },
  get teleopMode() {
    return teleopMode;
  },
  set teleopMode(v) {
    teleopMode = v;
  },
  get teleopInput() {
    return teleopInput;
  },
  set teleopInput(v) {
    teleopInput = v;
  },
  get replayView() {
    return replayView;
  },
  set replayView(v) {
    replayView = v;
  },
  get replayCard() {
    return replayCard;
  },
  set replayCard(v) {
    replayCard = v;
  },
  get settingsPanel() {
    return settingsPanel;
  },
  set settingsPanel(v) {
    settingsPanel = v;
  },
  get pedalControls() {
    return pedalControls;
  },
  set pedalControls(v) {
    pedalControls = v;
  },
  get liveCameras() {
    return liveCameras;
  },
  set liveCameras(v) {
    liveCameras = v;
  },
  act: (...a) => act(...a),
  build: (...a) => build(...a),
  closeDisable: (...a) => closeDisable(...a),
  fixed: (...a) => fixed(...a),
  poll: (...a) => poll(...a),
  publishTelemetry: (...a) => publishTelemetry(...a),
  render: (...a) => render(...a),
  renderAccess: (...a) => renderAccess(...a),
  renderCalibration: (...a) => renderCalibration(...a),
  renderCheck: (...a) => renderCheck(...a),
  renderGlobalControls: (...a) => renderGlobalControls(...a),
  renderGripperZero: (...a) => renderGripperZero(...a),
  renderHead: (...a) => renderHead(...a),
  renderHeadSetup: (...a) => renderHeadSetup(...a),
  renderHeadset: (...a) => renderHeadset(...a),
  renderJointZero: (...a) => renderJointZero(...a),
  renderLeaders: (...a) => renderLeaders(...a),
  renderMaps: (...a) => renderMaps(...a),
  renderMode: (...a) => renderMode(...a),
  renderNetwork: (...a) => renderNetwork(...a),
  renderPairing: (...a) => renderPairing(...a),
  renderPedals: (...a) => renderPedals(...a),
  renderPower: (...a) => renderPower(...a),
  renderRecording: (...a) => renderRecording(...a),
  renderTask: (...a) => renderTask(...a),
  renderTaskViewer: (...a) => renderTaskViewer(...a),
  renderTeleop: (...a) => renderTeleop(...a),
  renderTune: (...a) => renderTune(...a),
  renderTwin: (...a) => renderTwin(...a),
  renderUps: (...a) => renderUps(...a),
  replacedFiles: (...a) => replacedFiles(...a),
  request: (...a) => request(...a),
  say: (...a) => say(...a),
  sendKey: (...a) => sendKey(...a),
  showTab: (...a) => showTab(...a),
  teleopView: (...a) => teleopView(...a),
  tuneKey: (...a) => tuneKey(...a),
  underTorque: (...a) => underTorque(...a),
  update: (...a) => update(...a),
  updateCameraView: (...a) => updateCameraView(...a),
};
const { act, poll, render, request, say } = createHelmRuntime(pageCtx);
const {
  ARM_API,
  build,
  buildTeleop,
  gripperZeroBlocked,
  place,
  renderAccess,
  renderGripperZero,
  renderJointZero,
  renderTaskName,
  replacedFiles,
  update,
  updateTeleop,
} = createLimitsViews(pageCtx);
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
} = createSetupViews(pageCtx);
const { renderCheck, renderLeaders, renderTune, tuneKey } = createTuneCheckViews(pageCtx);
const { renderManual } = createManualTuning(pageCtx);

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

// ---- Teleop workspace -------------------------------------------------------
const tcards = new Map();
const ENGAGED = ['ENGAGING', 'TELEOP'];
let teleopPhase = null;
const fixed = (q) => (q == null || !Number.isFinite(q) ? '—' : signed(q, 2));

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

const {
  askConfirm,
  closeConfirm,
  closeDisable,
  disableNow,
  pedalTestShown,
  publishTelemetry,
  refreshPolicies,
  renderPedals,
  renderPolicy,
  requestDisable,
  setZero,
  showTab,
  startPolicy,
  startReplay,
  syncPolicyTaskPlaceholder,
  underTorque,
  updateCameraView,
} = createHelmControls(pageCtx);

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
poll();
