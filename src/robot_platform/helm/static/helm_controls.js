// Helm disable/confirm dialogs, replay/policy start, tabs, pedals, cameras, and telemetry (extracted from helm.js).
import { LiveCameraView } from './camera_live.js';
import { PedalControls, presentation, recordingLabel } from './pedals.js';
import { LiveReplayCard, ReplayView, replayTelemetry } from './replay.js';
import { SettingsPanel } from './settings.js';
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
import { knownInput, knownMode, NO_RECORDING, STILL_PENDING } from './teleop_mode.js';

export function createHelmControls(ctx) {
  const { $, act, request, responseMeta, say, stateOrder, teleopView } = ctx;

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
    return ['running', 'starting'].includes(ctx.last?.tune?.phase) ? ctx.tuneKey('H') : ctx.sendKey('H');
  }
  function requestDisable() {
    if ($('disable-confirm').open || !underTorque(ctx.last)) return disableNow();
    $('disable-confirm').showModal();
    $('disable-cancel').focus();
  }
  $('disable-go').onclick = disableNow;
  $('disable-cancel').onclick = closeDisable;
  async function setZero() {
    // Like H and X, never dropped behind another pending action.
    try {
      ctx.render(await request('/api/helm/teleop/zero', {}));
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
    ctx.pendingConfirm = { kind, arm };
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
    ctx.pendingConfirm = null;
    $('t-confirm').hidden = true;
    $('r-confirm').hidden = true;
  }
  $('t-confirm-cancel').onclick = closeConfirm;
  $('r-confirm-cancel').onclick = closeConfirm;
  $('teleop-session').onclick = () => {
    ctx.pedalControls.setTest(false);
    const t = ctx.last?.teleop;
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
    const t = ctx.last?.teleop;
    if (!t || ['running', 'starting'].includes(t.phase)) return;
    ctx.pedalControls.setTest(false);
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
    ctx.policyListedAt = performance.now();
    try {
      ctx.policyListing = await request('/api/helm/policies');
      $('t-policy-status').textContent =
        ctx.policyListing.error ||
        ctx.policyListing.busy ||
        (explicit ? `${ctx.policyListing.policies.length} policies on Minerva.` : '');
    } catch (error) {
      ctx.policyListing = null;
      $('t-policy-status').textContent = `hold_still only: ${error.message}`;
    }
    const select = $('t-policy-choice'),
      chosen = select.value;
    select.replaceChildren(
      ...policyOptions(ctx.policyListing).map((option) => {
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
    const t = ctx.last?.teleop;
    if (!t || !spec || ['running', 'starting'].includes(t.phase)) return;
    ctx.pedalControls.setTest(false);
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
  $('t-policy-switch').onclick = () => ctx.sendKey('O');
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
    if (ctx.last) ctx.renderTeleop(ctx.last.teleop);
  }; // Start session needs a choice.
  for (const button of document.querySelectorAll('#t-mode button')) {
    button.onclick = () => {
      ctx.teleopMode = knownMode(button.dataset.mode);
      try {
        localStorage.setItem('helm-teleop-mode', ctx.teleopMode);
      } catch {
        /* storage unavailable */
      }
      if (ctx.teleopMode === 'policy' && !ctx.policyListing) refreshPolicies();
      if (ctx.last) ctx.render(ctx.last);
    };
  }
  for (const button of document.querySelectorAll('#t-input button')) {
    button.onclick = () => {
      ctx.teleopInput = knownInput(button.dataset.input);
      try {
        localStorage.setItem('helm-teleop-input', ctx.teleopInput);
      } catch {
        /* storage unavailable */
      }
      if (ctx.last) ctx.render(ctx.last);
    };
  }

  function showTab(name) {
    const chosen = document.querySelector(`.tab[data-tab=${name}]`);
    if (!chosen || chosen.disabled) name = 'check';
    // A live confirmation belongs to the tab it was asked on: leaving it answers no, rather than leave it open unseen.
    if (ctx.pendingConfirm && document.body.dataset.tab !== name) closeConfirm();
    document.body.dataset.tab = name;
    for (const tab of document.querySelectorAll('.tab[data-tab]')) {
      if (tab.dataset.tab === name) tab.setAttribute('aria-current', 'page');
      else tab.removeAttribute('aria-current');
    }
    for (const panel of ['check', 'limits', 'leaders', 'teleop', 'replay', 'tune', 'settings'])
      $(`panel-${panel}`).hidden = name !== panel;
    $('replay-stage').hidden = name !== 'replay';
    ctx.replayView?.setActive(name === 'replay');
    if (name === 'teleop' && performance.now() - ctx.policyListedAt > 30000) refreshPolicies();
    if (name === 'settings' && typeof ctx.settingsPanel !== 'undefined') ctx.settingsPanel.refresh();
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
    const view = presentation(ctx.pedalControls.state, ctx.pedalControls.fresh());
    document.body.dataset.touchPhase = view.tone;
    document.body.dataset.sessionActive = String(
      ['starting', 'running'].includes(ctx.pedalControls.state?.teleop?.phase),
    );
    $('pedal-phase').dataset.tone = view.tone;
    // The older detail row must expire with the prominent phase bar, too.
    if (view.label === 'State unavailable') {
      document.body.dataset.teleopState = 'STALE';
      $('t-state').textContent = 'State unavailable';
    } else if (view.tone === 'fault') {
      document.body.dataset.teleopState = 'FAULT';
      $('t-state').textContent = (ctx.pedalControls.state?.teleop?.state || 'Fault') + ' · fault';
    }
    if (
      ['starting', 'running'].includes(ctx.pedalControls.state?.teleop?.phase) &&
      !['starting', 'running'].includes(ctx.pedalControls.state?.tune?.phase)
    )
      $('global-session-state').textContent =
        (ctx.pedalControls.state?.teleop?.replay
          ? 'Replay · '
          : ctx.pedalControls.state?.teleop?.policy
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
    const pendingA = ctx.pedalControls.pending.get('a');
    $('pedal-recording').textContent = pendingA
      ? pendingA.action === 'stop_record'
        ? 'Requesting finish…'
        : 'Requesting recording…'
      : recordingLabel(ctx.pedalControls.state?.teleop?.task);
    for (const button of document.querySelectorAll('[data-pedal]')) {
      const offer = ctx.pedalControls.offer(button.dataset.pedal);
      button.disabled = !offer.enabled;
      button.dataset.action = offer.action || '';
      button.querySelector('span').textContent =
        offer.label || { a: 'Record', b: 'Pause / resume', c: 'Next stage' }[button.dataset.pedal];
      button.title =
        offer.reason ||
        offer.warning ||
        (button.dataset.pedal === 'b' ? 'Pause holds position; motors stay enabled.' : '');
      button.dataset.tested = String(ctx.pedalControls.testMode && ctx.pedalControls.testLast === button.dataset.pedal);
      button.querySelector('small').textContent = ctx.pedalControls.testMode
        ? String(ctx.pedalControls.testCounts[button.dataset.pedal])
        : '';
    }
    if (ctx.pedalControls.testMode && !pedalTestShown()) ctx.pedalControls.setTest(false); // Leaving the page ends the test.
    $('pedal-test').disabled = !ctx.pedalControls.canTest() || !ctx.pedalControls.fresh();
    $('pedal-test').textContent = ctx.pedalControls.testMode ? 'End pedal test' : 'Test pedals';
    $('pedal-test').setAttribute('aria-pressed', String(ctx.pedalControls.testMode));
    $('pedal-test-status').hidden = !ctx.pedalControls.testMode;
    $('pedal-test-status').textContent = ctx.pedalControls.testMode
      ? 'Test only · no commands sent. ' +
        (ctx.pedalControls.testLast ? 'Last: ' + ctx.pedalControls.testLast.toUpperCase() : 'Press A, B or C.')
      : '';
    $('pedal-test-counts').hidden = !ctx.pedalControls.testMode;
    for (const chip of document.querySelectorAll('[data-test-pedal]')) {
      chip.querySelector('b').textContent = String(ctx.pedalControls.testCounts[chip.dataset.testPedal]);
      chip.dataset.last = String(ctx.pedalControls.testMode && ctx.pedalControls.testLast === chip.dataset.testPedal);
    }
    $('pedal-test-note').textContent = ctx.pedalControls.canTest()
      ? 'The test sends nothing to Minerva. It works only while no session runs, and ends when you leave this page.'
      : 'Stop the session to test the pedals: during a session they act.';
    const refused = performance.now() < pedalNotice.until ? pedalNotice.text : '';
    const warning = refused || ctx.pedalControls.state?.teleop?.pedals?.actions?.c?.warning;
    $('pedal-warning').hidden = !warning;
    $('pedal-warning').textContent = warning || '';
    $('pedal-warning').className = refused ? 'bad' : 'warn';
  }
  // Why the last press did nothing, right under the pedals for a few seconds.
  let pedalNotice = { text: '', until: -Infinity };
  ctx.pedalControls = new PedalControls({
    request,
    onState: ctx.render,
    onError: (message) => {
      pedalNotice = { text: message, until: performance.now() + 6000 };
      say(message, 'bad');
      renderPedals();
    },
    onChange: renderPedals,
    context: () => ({
      tab: document.body.dataset.tab,
      hidden: document.hidden,
      confirming: !!ctx.pendingConfirm || $('disable-confirm').open,
      pedalTest: pedalTestShown(),
      noRecording: teleopView(ctx.last?.teleop).mode === 'calibrate' ? NO_RECORDING : '',
      stillPending: ctx.stillBusy() ? STILL_PENDING : '',
    }),
  });
  for (const button of document.querySelectorAll('[data-pedal]'))
    button.onclick = () => ctx.pedalControls.press(button.dataset.pedal);
  $('pedal-test').onclick = () => ctx.pedalControls.setTest(!ctx.pedalControls.testMode);
  setInterval(renderPedals, 100);
  document.addEventListener('visibilitychange', renderPedals);
  const cameraView = new LiveCameraView({ onView: (showing) => ctx.renderTaskViewer(ctx.last, showing) });
  function updateCameraView() {
    const tab = document.body.dataset.tab;
    const scope =
      tab === 'teleop' ? 'teleop' : tab === 'settings' && !$('settings-cameras').hidden ? 'settings-cameras' : '';
    cameraView.updateContext(ctx.last, scope);
  }
  ctx.settingsPanel = new SettingsPanel({
    request,
    navigate: showTab,
    onDisplay: publishTelemetry,
    onCameraView: updateCameraView,
  });
  $('open-motor-settings').onclick = () => {
    showTab('settings');
    ctx.settingsPanel.show('motors');
  };
  $('open-display').onclick = () => {
    showTab('settings');
    ctx.settingsPanel.show('display');
  };
  // Replay poses the model from the episode at the playhead; every other tab shows the live joints.
  function publishTelemetry() {
    const frame = $('model-view').contentWindow;
    const replaying = document.body.dataset.tab === 'replay' && !!ctx.replayPose;
    const telemetry = replaying ? ctx.replayPose : ctx.last?.telemetry;
    if (frame && !ctx.modelViewerPaused) {
      frame.postMessage(
        { type: 'helm-viewer-overlay', version: 1, settings: ctx.settingsPanel.display, telemetry },
        location.origin,
      );
      // The pose itself: Replay holds the model at the playhead; leaving Replay releases it to the live guide.
      if (replaying)
        frame.postMessage(
          {
            type: 'helm-viewer-pose',
            badge: ctx.replayBadge,
            positions: Object.fromEntries(ctx.replayPose.rows.map((row) => [row.joint, row.position])),
          },
          location.origin,
        );
      else if (ctx.viewerHeld) frame.postMessage({ type: 'helm-viewer-pose', positions: null }, location.origin);
      ctx.viewerHeld = replaying;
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
      (event.data.motor === '' || (ctx.last?.limits?.rows || []).some((row) => row.name === event.data.motor))
    )
      ctx.settingsPanel.selectMotor(event.data.motor); // '' is no joint selected.
  });

  ctx.replayView = new ReplayView({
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
    onKey: (key) => ctx.sendKey(key),
    onStop: () => $('teleop-session').onclick(),
  });
  ctx.replayView.subscribe((view) => {
    ctx.replayPose = replayTelemetry(view, ctx.last?.telemetry, ++ctx.replaySequence);
    ctx.replayBadge = `REPLAY · frame ${view.index + 1} of ${view.series?.t?.length || '?'} · recorded joints`;
    publishTelemetry();
  });
  ctx.replayCard = new LiveReplayCard({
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

  return {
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
  };
}
