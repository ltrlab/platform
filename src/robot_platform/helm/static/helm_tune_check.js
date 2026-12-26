// Helm Minerva Check, Leaders, and Servo Sweep / Tune workspaces (extracted from helm.js).

export function createTuneCheckViews(ctx) {
  const { $, DEG, act, range, render, request, say, showTab } = ctx;

  // ---- Minerva Check -------------------------------------------------------------
  const CHECK_ICON = { pass: '✓', warn: '!', fail: '✕', skip: '–', pending: '○', queued: '·', running: '…' };
  const VERDICT = { go: 'GO', no_go: 'NO GO', incomplete: 'INCOMPLETE', outdated: 'OUTDATED' };
  const crows = new Map();
  let checkLayout = '',
    checkRunning = null,
    checkWasRunning = false;

  function renderCheck(c) {
    const tab = document.querySelector('.tab[data-tab=check]');
    tab.disabled = !c;
    if (!c) {
      if (document.body.dataset.tab === 'check') showTab('limits');
      return;
    }
    const report = c.report;
    // The start note is only true while running; the verdict takes over.
    if (checkWasRunning && !c.running) $('check-status').textContent = '';
    checkWasRunning = c.running;
    const run = $('c-run');
    run.disabled = c.running;
    run.textContent = c.running ? 'Checking…' : 'Run check';

    const checks = report ? report.stages.flatMap((stage) => stage.checks) : [];
    const done = checks.filter((entry) => !['queued', 'running'].includes(entry.status)).length;
    const verdict = $('c-verdict');
    const [title, detail] = verdict.children;
    if (c.error) {
      verdict.dataset.verdict = 'no_go';
      [title.textContent, detail.textContent] = ['Check stopped', c.error];
    } else if (c.running || report?.state === 'running') {
      verdict.dataset.verdict = 'running';
      const current = checks.find((entry) => entry.status === 'running');
      title.textContent = `Checking… ${done}/${checks.length || '—'}`;
      detail.textContent = current ? current.title : 'Starting';
    } else if (report) {
      verdict.dataset.verdict = report.verdict;
      title.textContent = VERDICT[report.verdict] || report.verdict;
      const when = new Date(report.finished_at || report.started_at).toLocaleString();
      detail.textContent =
        `${report.summary.replace(/^(NO GO|GO|INCOMPLETE):?\s*/, '')} · ${when}` +
        (report.seconds ? ` · ${Math.round(report.seconds)} s` : '');
    } else {
      verdict.dataset.verdict = '';
      [title.textContent, detail.textContent] = ['Not run yet', 'Press Run check.'];
    }

    const container = $('check-stages');
    const layout = report ? report.stages.map((stage) => `${stage.id}:${stage.checks.map((e) => e.id)}`).join('|') : '';
    if (layout !== checkLayout) {
      container.replaceChildren();
      crows.clear();
      checkLayout = layout;
      for (const stage of report ? report.stages : []) {
        const heading = document.createElement('div');
        heading.className = 'arm';
        heading.textContent = stage.title.toUpperCase();
        container.append(heading);
        for (const entry of stage.checks) {
          const row = document.createElement('div');
          row.className = 'crow';
          row.innerHTML = `<span class="cicon" aria-hidden="true"></span><div class="ctext"><span class="ctitle"></span>
            <span class="cdetail"></span></div><span class="ctime"></span>`;
          row.querySelector('.ctitle').textContent = entry.title;
          crows.set(`${stage.id}/${entry.id}`, row);
          container.append(row);
        }
      }
    }
    // The live joint sweep: attended, from here, once the stopped checks pass (the server checks too).
    const tune = ctx.last?.tune;
    const sweeping = tune && ['running', 'starting'].includes(tune.phase);
    const stoppedFailed = report
      ? report.stages.some((stage) => stage.id !== 'sweep' && stage.checks.some((entry) => entry.status === 'fail'))
      : true;
    for (const stage of report ? report.stages : []) {
      for (const entry of stage.checks) {
        const row = crows.get(`${stage.id}/${entry.id}`);
        row.dataset.status = entry.status;
        row.querySelector('.cicon').textContent = CHECK_ICON[entry.status] || '?';
        const arm = stage.id === 'sweep' && /^sweep_(left|right)$/.test(entry.id) ? entry.id.slice(6) : null;
        const live = arm && sweeping && tune.mode === 'verify' && tune.receiver_choice?.arm === arm;
        row.querySelector('.cdetail').textContent =
          entry.status === 'running'
            ? 'Checking…'
            : live
              ? `${tune.progress?.task || 'Starting'} · ${tune.message || ''}`
              : entry.detail;
        if (arm) {
          let button = row.querySelector('button.live');
          if (!button) {
            button = document.createElement('button');
            button.className = 'live danger';
            button.onclick = () => askCheck(arm);
            row.append(button);
          }
          button.textContent = live ? 'Sweeping…' : `Sweep ${arm} arm`;
          button.disabled = c.running || sweeping || stoppedFailed || report?.state !== 'finished';
          button.title = stoppedFailed ? 'The stopped checks must pass first' : '';
        }
        row.querySelector('.ctime').textContent = entry.seconds == null ? '' : `${entry.seconds.toFixed(1)} s`;
        if (entry.status === 'running' && checkRunning !== row) {
          checkRunning = row;
          row.scrollIntoView({ block: 'nearest' }); // Follow the run, once per check.
        }
      }
    }
  }

  // ---- Leaders workspace -------------------------------------------------------
  const lcards = new Map();
  let leaderState = null;
  const degrees = (span) => `${span.toFixed(2)} rad · ${(span * DEG).toFixed(0)}°`;

  function buildLeader(row) {
    const card = document.createElement('div');
    card.className = 'joint';
    card.innerHTML = `<div class="joint-top"><div><span class="joint-name"></span><span class="motor"></span></div></div>
      <div class="bar" aria-hidden="true"><span class="seen" hidden></span><span class="saved" hidden></span><span class="held" hidden></span><span class="ref" hidden></span><span class="now" hidden></span></div>
      <div class="numbers"><span>position<b class="v-pos"></b></span><span>range<b class="v-span"></b></span><span>swept<b class="v-seen"></b></span><span>readings<b class="v-samples"></b></span></div>
      <div class="joint-foot"><span class="status" role="status"></span><button class="reset">Reset</button><button class="confirm primary">Confirm</button></div>`;
    const name = `${row.leader} ${row.label.toLowerCase()}`;
    card.querySelector('.joint-name').textContent = row.label;
    card.querySelector('.motor').textContent =
      `${row.leader} leader ch ${row.channel}` +
      (row.drives ? ` → ${row.drives_label} (${row.drives})` : ' · not routed to the robot');
    card.querySelector('.reset').onclick = () =>
      act('/api/helm/leaders/range', { action: 'reset', key: row.key }, `Cleared the sweep for the ${name}.`);
    card.querySelector('.confirm').onclick = () => {
      const undo = ['confirmed', 'changed'].includes(card.dataset.status);
      act(
        '/api/helm/leaders/range',
        { action: undo ? 'unconfirm' : 'confirm', key: row.key },
        undo ? `The ${name} is no longer confirmed.` : `The ${name} is confirmed. Save when you are done.`,
      );
    };
    return card;
  }

  function updateLeader(card, row, live) {
    const saved = row.saved;
    const swept = row.seen_low == null ? 0 : row.seen_high - row.seen_low;
    const untouched = !row.samples || swept < 0.02;
    const problem = untouched ? 'Not swept yet: move it to each end and hold there' : row.problem;
    const sameAsSaved = saved && row.low != null && row.low >= saved.low - 0.01 && row.high <= saved.high + 0.01;
    let status, text;
    if (row.confirmed && row.changed_since_confirmed)
      [status, text] = ['changed', 'The range grew after confirming. Confirm again.'];
    else if (row.confirmed) [status, text] = ['confirmed', 'Confirmed. Save to keep it.'];
    else if (saved && (untouched || sameAsSaved)) [status, text] = ['saved', `Saved: ${degrees(saved.span_rad)}`];
    else if (!row.problem)
      [status, text] = [
        'ready',
        saved ? 'Wider than the saved range. Confirm to replace it.' : 'Both ends held. Confirm when this one is done.',
      ];
    else if (saved) [status, text] = ['saved', `Saved: ${degrees(saved.span_rad)} · new sweep: ${problem}`];
    else [status, text] = ['sweeping', problem];
    if (row.jumps) text += ` · ${row.jumps} glitch reading${row.jumps > 1 ? 's' : ''} ignored`;
    if (row.discarded && !row.samples) text += ' · The reading jumped, so the unsaved sweep was discarded';
    else if (row.discarded) text += ' · an earlier sweep was discarded after a jump';
    card.dataset.status = status;
    card.querySelector('.status').textContent = text;

    card.querySelector('.v-pos').textContent = row.fraction == null ? '—' : `${Math.round(row.fraction * 100)}%`;
    card.querySelector('.v-span').textContent = row.span_rad == null ? '—' : degrees(row.span_rad);
    card.querySelector('.v-seen').textContent = row.seen_low == null ? '—' : `${swept.toFixed(2)} rad`;
    card.querySelector('.v-samples').textContent = row.samples || '—';

    const values = [row.current, row.seen_low, row.seen_high, saved?.low, saved?.high, row.reference].filter(
      Number.isFinite,
    );
    const [seen, held, savedBox, ref, now] = ['.seen', '.held', '.saved', '.ref', '.now'].map((s) =>
      card.querySelector(s),
    );
    if (values.length) {
      const lo = Math.min(...values),
        hi = Math.max(...values);
      const pad = Math.max(hi - lo, 0.2) * 0.08,
        a = lo - pad,
        b = hi + pad;
      const at = (q) => `${Math.max(0, Math.min(100, ((q - a) / (b - a)) * 100))}%`;
      const span = (element, from, to) => {
        element.hidden = false;
        element.style.left = at(from);
        element.style.width = `max(calc(${at(to)} - ${at(from)}), 3px)`;
      };
      if (row.seen_low != null) span(seen, row.seen_low, row.seen_high);
      else seen.hidden = true;
      if (row.low != null) span(held, row.low, row.high);
      else held.hidden = true;
      if (saved) span(savedBox, saved.low, saved.high);
      else savedBox.hidden = true;
      for (const [element, value] of [
        [now, row.current],
        [ref, row.reference],
      ]) {
        element.hidden = !Number.isFinite(value);
        if (!element.hidden) element.style.left = at(value);
      }
    } else {
      for (const element of [seen, held, savedBox, ref, now]) element.hidden = true;
    }

    const confirm = card.querySelector('.confirm');
    const undo = status === 'confirmed' || status === 'changed';
    confirm.textContent = undo ? 'Unconfirm' : 'Confirm';
    confirm.disabled = undo ? false : !(live && !row.problem);
    card.querySelector('.reset').disabled = !(row.samples || row.confirmed);
  }

  function renderLeaders(l) {
    const tab = document.querySelector('.tab[data-tab=leaders]');
    tab.disabled = !l;
    tab.title = l ? '' : 'Start Helm with a teleop profile (scripts/helm.ps1 does this)';
    if (!l) {
      if (document.body.dataset.tab === 'leaders') showTab('limits');
      return;
    }
    const live = l.state === 'reading' && l.fresh;
    const connected = ['reading', 'connecting'].includes(l.state);
    // The Connect note is only true while connecting; the pill and summary take over.
    if (leaderState === 'connecting' && l.state !== 'connecting') $('leaders-status').textContent = '';
    leaderState = l.state;
    $('l-pill').className = `pill ${live ? 'live' : l.state === 'fault' ? 'bad' : connected ? 'busy' : ''}`;
    $('l-text').textContent = live
      ? `Live · ${Math.round(l.age_seconds * 1000)} ms`
      : { reading: 'Leaders stale', connecting: 'Connecting…', fault: 'Leader fault' }[l.state] || 'Not connected';
    const button = $('l-connect');
    button.textContent = connected ? 'Disconnect leaders' : 'Connect leaders';
    button.className = connected ? 'danger' : 'primary';

    const summary = $('l-summary');
    const file = l.path.split(/[\\/]/).pop();
    summary.className = l.saved_error || l.state === 'fault' ? 'muted bad' : 'muted';
    summary.textContent =
      l.state === 'fault'
        ? l.message
        : l.saved_error
          ? `Saved ranges were not loaded: ${l.saved_error}`
          : l.saved_channels
            ? `Saved: ${l.saved_channels}/${l.total_channels} · ${new Date(l.saved_at).toLocaleString()} · ${file}`
            : `Nothing saved yet. Ranges will be written to ${file}.`;
    const zero = l.reference || {};
    if (zero.captured_at) summary.textContent += ` · Zero set ${new Date(zero.captured_at).toLocaleString()}.`;
    else if (!l.saved_error && l.state !== 'fault') summary.textContent += ' · No leader zero yet.';
    $('l-capture').disabled = !live;
    const save = $('l-save');
    save.disabled = !l.pending;
    save.textContent = l.pending ? `Save (${l.pending})` : 'Save';

    const container = $('leader-joints');
    if (!lcards.size) {
      for (const [leader, title] of Object.entries(l.titles)) {
        const heading = document.createElement('div');
        heading.className = 'arm';
        heading.textContent = title.toUpperCase();
        container.append(heading);
        for (const row of l.rows.filter((r) => r.leader === leader)) {
          const card = buildLeader(row);
          lcards.set(row.key, card);
          container.append(card);
        }
      }
    }
    for (const row of l.rows) updateLeader(lcards.get(row.key), row, live);
  }

  // -- Tune: the servo sweep ------------------------------------------------------------------

  let tuneJoints = null; // The joints chosen to sweep; null = every joint of the arm.
  let tuneSaving = new Set(); // Result cards checked for saving.
  let tuneConfirm = null;
  const ucards = new Map();
  const fmt = (value, digits = 2) => (value == null || !Number.isFinite(value) ? '—' : value.toFixed(digits));

  function tuneMotors(state, arm) {
    // The head's servos come with the sweep's state.
    if (arm === 'head') return state?.tune?.head?.motors || [];
    // Grippers are not swept (they squeeze what they hold): Minerva Check's live sweep opens and closes them.
    return (state?.limits?.rows || []).filter((row) => row.arm === arm && !row.name.endsWith('_gripper'));
  }

  function closeTuneConfirm() {
    tuneConfirm = null;
    $('u-confirm').hidden = true;
  }

  function askTune(title, items, action, onConfirm) {
    tuneConfirm = true;
    $('u-confirm-title').textContent = title;
    $('u-confirm-list').replaceChildren(
      ...items.map((text) => Object.assign(document.createElement('li'), { textContent: text })),
    );
    const go = $('u-confirm-go');
    go.textContent = action;
    go.onclick = () => {
      closeTuneConfirm();
      onConfirm();
    };
    $('u-confirm').hidden = false;
    $('u-confirm-cancel').focus();
  }
  $('u-confirm-cancel').onclick = closeTuneConfirm;

  async function tuneKey(key) {
    try {
      render(await request('/api/helm/tune/key', { key }));
      say(key === 'H' ? 'Disabled.' : 'Finishing: back to the reference, then disabled.', 'good');
    } catch (error) {
      say(error.message, 'bad');
    }
  }

  function tuneCard(motor, result) {
    const card = document.createElement('div');
    card.className = 'ucard';
    card.innerHTML = `<div class="ucard-top"><b></b><span class="state"></span></div>
      <div class="grid"></div><div class="measured"></div>
      <details><summary>How it was chosen</summary><ul class="notes"></ul></details>
      <label hidden><input type="checkbox" class="pick"> Save this joint</label>`;
    card.querySelector('.pick').onchange = (event) => {
      if (event.target.checked) tuneSaving.add(motor);
      else tuneSaving.delete(motor);
      $('u-save').disabled = !tuneSaving.size;
    };
    return card;
  }

  function updateTuneCard(card, motor, result, current) {
    card.dataset.state = result.status;
    card.querySelector('b').textContent = result.label || motor;
    const r = result.recommendation,
      v = result.verification,
      t = result.torque;
    card.querySelector('.state').textContent = current
      ? 'measuring now'
      : {
          pending: 'waiting',
          running: 'measuring',
          done: v?.passed ? 'done · verified' : 'done · not verified',
          stopped: 'stopped',
        }[result.status] || result.status;
    const now = result.current || {};
    const cells = [
      ['Stiffness', r ? `${fmt(r.hold_kp, 1)}` : '—', now.hold_kp],
      ['Damping', r ? `${fmt(r.hold_kd, 2)}` : '—', now.hold_kd],
      ['Speed', r?.max_velocity ? `${fmt(r.max_velocity)} rad/s` : '—', now.max_velocity],
      ['Braking', r?.stop_acceleration ? `${fmt(r.stop_acceleration, 0)} rad/s²` : '—', now.stop_acceleration],
      ['Tracking', r?.max_tracking_error ? `${fmt(r.max_tracking_error, 3)} rad` : '—', now.max_tracking_error],
    ];
    card.querySelector('.grid').innerHTML = cells
      .map(
        ([name, value, before]) =>
          `<span>${name}<b>${value}</b>${before != null ? `<small>now ${fmt(before, before < 1 ? 3 : 1)}</small>` : ''}</span>`,
      )
      .join('');
    card.querySelector('.measured').textContent = t
      ? `Gravity up to ${fmt(t.gravity_max)} Nm, friction ${fmt(t.friction)} Nm · verified ${fmt(result.verified.down)} down, ` +
        `${fmt(result.verified.up)} up rad` +
        (v?.max_lag != null ? ` · worst lag ${fmt(v.max_lag, 3)} rad` : '') +
        (result.usable
          ? ` · usable ${fmt(result.usable.recommended)} of ${fmt(result.usable.swept)} rad swept ` +
            `at these settings (now ${fmt(result.usable.today)})`
          : '')
      : 'Not measured yet.';
    const notes = [...(r?.notes || []), ...(result.events || []).map((e) => `Guard: ${e.text}`)];
    card
      .querySelector('.notes')
      .replaceChildren(...notes.map((text) => Object.assign(document.createElement('li'), { textContent: text })));
    const savable = r?.gains_met && v?.passed;
    const pick = card.querySelector('label');
    pick.hidden = !savable;
    card.querySelector('.pick').checked = tuneSaving.has(motor);
  }

  function renderTune(u, state) {
    const tab = document.querySelector('.tab[data-tab=tune]');
    tab.disabled = !u;
    if (!u) {
      if (document.body.dataset.tab === 'tune') showTab('check');
      return;
    }
    const running = ['running', 'starting'].includes(u.phase);
    const choice = u.receiver_choice || { mode: 'live', arm: 'right' };
    const live = choice.mode === 'live';
    const what =
      u.mode === 'verify'
        ? 'MINERVA CHECK LIVE JOINT SWEEP'
        : u.mode === 'return'
          ? 'RETURN TO REFERENCE'
          : choice.arm === 'head'
            ? 'JOG'
            : 'SERVO SWEEP';
    const part = choice.arm === 'head' ? 'HEAD' : `${choice.arm.toUpperCase()} ARM`;
    $('u-eyebrow').textContent = live
      ? `${what} · LIVE ${part} · MOTORS MOVE ON THEIR OWN · ${choice.arm === 'head' ? 'H IN REACH' : 'FOOT SWITCH IN REACH'}`
      : `${what} · VIRTUAL RECEIVER · NO MOTORS MOVE`;
    $('u-eyebrow').className = `eyebrow ${live ? 'live' : 'warn'}`;
    for (const button of document.querySelectorAll('#u-arm button')) {
      button.setAttribute('aria-pressed', String(button.dataset.arm === choice.arm));
      button.disabled = running;
    }
    const motors = tuneMotors(state, choice.arm);
    const chosen = new Set(u.joints_choice || motors.map((row) => row.name));
    const joints = $('u-joints');
    const layout = motors.map((row) => row.name).join(',');
    if (joints.dataset.layout !== layout) {
      joints.dataset.layout = layout;
      joints.querySelectorAll('button').forEach((b) => b.remove());
      const everyJoint = document.createElement('button');
      everyJoint.dataset.all = '1';
      everyJoint.textContent = 'All';
      everyJoint.title = 'Sweep every joint of the arm';
      everyJoint.onclick = () => act('/api/helm/tune/configure', { arm: choice.arm, joints: null });
      joints.append(everyJoint);
      for (const row of motors) {
        const button = document.createElement('button');
        button.dataset.motor = row.name;
        button.textContent = row.label.replace(/^(Left|Right) /, '');
        button.title = row.label;
        button.onclick = () => {
          const names = motors.map((r) => r.name);
          const now = ctx.last?.tune?.joints_choice;
          let list;
          if (!now) {
            list = [row.name]; // From every joint, a click picks just this one.
          } else {
            const current = new Set(now);
            if (current.has(row.name)) current.delete(row.name);
            else current.add(row.name);
            list = names.filter((name) => current.has(name));
            if (!list.length) return; // At least one joint; All brings the rest back.
          }
          act('/api/helm/tune/configure', { arm: choice.arm, joints: list.length === names.length ? null : list });
        };
        joints.append(button);
      }
    }
    const every = !u.joints_choice;
    for (const button of joints.querySelectorAll('button')) {
      const on = button.dataset.all ? every : !every && chosen.has(button.dataset.motor);
      button.classList.toggle('off', !on && !every);
      button.setAttribute('aria-pressed', String(on));
      button.disabled = running;
    }
    const progress = u.progress;
    $('u-phase').textContent = running
      ? u.stage || u.phase
      : { stopped: 'Stopped', fault: 'Fault' }[u.phase] || u.phase;
    $('u-done').textContent = progress ? `${progress.joints_done}/${progress.joints}` : '—';
    $('u-cycle').textContent = u.cycle_ms ? `${u.cycle_ms.p50.toFixed(1)} / ${u.cycle_ms.p99.toFixed(1)} ms` : '—';
    // From the receiver's own status, running or not: after a fault it reads off once the receiver has disabled.
    $('u-motors').textContent = u.motors_enabled == null ? '—' : u.motors_enabled ? 'on' : 'off';
    $('u-message').textContent = (u.fault ? `${u.fault} · ` : '') + (u.message || '');
    $('u-events').replaceChildren(
      ...(progress?.events || []).map((e) =>
        Object.assign(document.createElement('li'), { textContent: `${e.task}: ${e.text}` }),
      ),
    );
    $('u-finish').disabled = !running;
    $('u-disable').disabled = !running;
    const session = $('u-session');
    session.textContent = running ? 'Stop session' : live ? 'Start LIVE sweep' : 'Start sweep';
    session.disabled = u.phase === 'starting';
    if (tuneConfirm && running) closeTuneConfirm();

    const container = $('tune-results');
    const results = u.results || {};
    const order = Object.keys(results);
    if (container.dataset.layout !== order.join(',')) {
      container.dataset.layout = order.join(',');
      container.replaceChildren();
      ucards.clear();
      for (const motor of order) {
        const card = tuneCard(motor, results[motor]);
        ucards.set(motor, card);
        container.append(card);
      }
    }
    for (const motor of order)
      updateTuneCard(ucards.get(motor), motor, results[motor], progress?.motor === motor && running);
    for (const motor of [...tuneSaving]) {
      if (!results[motor]?.recommendation?.gains_met || !results[motor]?.verification?.passed) tuneSaving.delete(motor);
    }
    $('u-save').disabled = running || !tuneSaving.size;
  }

  for (const button of document.querySelectorAll('#u-arm button')) {
    button.onclick = () =>
      act(
        '/api/helm/tune/configure',
        { arm: button.dataset.arm },
        button.dataset.arm === 'head'
          ? 'The head is jogged: each joint alone, slowly, to its ends and back.'
          : `The sweep will run on the ${button.dataset.arm} arm.`,
      );
  }
  $('u-finish').onclick = () => tuneKey('X');
  $('u-disable').onclick = () => tuneKey('H');
  $('u-save').onclick = () => {
    const motors = [...tuneSaving];
    act(
      '/api/helm/tune/save',
      { motors },
      `Saved ${motors.length} joint${motors.length > 1 ? 's' : ''} to the servo calibration; live teleop uses it from its next session. Deploy before the next Minerva Check: the release carries config/devices.`,
    );
  };
  $('u-session').onclick = () => {
    const u = ctx.last?.tune;
    if (['running', 'starting'].includes(u?.phase)) {
      askTune(
        'Stop the sweep session?',
        [
          'The arm is lowered slowly to the reference first, then disabled; the joint under test is not finished.',
          'Disable (H) instead removes torque at once: the arm goes limp where it is.',
        ],
        'Stop',
        () => act('/api/helm/tune/stop', {}, 'Sweep stopped: the arm was lowered and disabled.'),
      );
      return;
    }
    const choice = u?.receiver_choice || { mode: 'live', arm: 'right' };
    if (choice.mode !== 'live') {
      act('/api/helm/tune/start', {}, 'Starting the sweep on the virtual receiver.');
      return;
    }
    const other = choice.arm === 'left' ? 'right' : 'left';
    const motors = tuneMotors(ctx.last, choice.arm);
    const picked = u?.joints_choice ? motors.filter((row) => u.joints_choice.includes(row.name)) : motors;
    const names = picked.map((row) => row.label.replace(/^(Left|Right) /, '')).join(', ');
    if (choice.arm === 'head') {
      // Never a sweep: turned and tilted down together, the head reaches its shoulder (the user, 2026-10-29).
      askTune(
        'Start the LIVE jog on the head?',
        [
          u?.joints_choice ? `Joints: ${names} only.` : `Joints: both: ${names}, one after the other.`,
          "Each joint alone goes slowly from the head's reference to one end of its range, back, to the other end and " +
            'back; the other joint stays at its reference. Nothing is measured to save.',
          'The head rests limp where it is: the jog first raises it slowly to its reference (straight ahead, level) ' +
            'and ends by lowering it back to where it rested. Nothing is within its reach.',
          'Both arms hang in their reference pose and stay disabled.',
          "H disables the head at once (its servos go limp): the foot switch does not cut the head's power.",
          'Guards stop it on lag, effort or heat.',
        ],
        'Start LIVE jog on the head',
        () =>
          act(
            '/api/helm/tune/start',
            { confirm: true },
            "Starting the head's jog: its receiver checks each servo and that the head is still where it rests.",
          ),
      );
      return;
    }
    askTune(
      `Start the LIVE servo sweep on the ${choice.arm} arm?`,
      [
        u?.joints_choice ? `Joints: ${names} only.` : `Joints: all ${motors.length}: ${names}.`,
        `The motors move on their own, joint by joint, about 5 to 7 minutes per joint (${picked.length} joint${picked.length === 1 ? '' : 's'}).`,
        'The foot switch (e-stop) is in your hand throughout.',
        `The ${choice.arm} arm hangs straight down in its reference pose, gripper closed, and its path is clear.`,
        `The ${other} arm stays disabled.`,
        'Each move is checked against the collision model first; guards stop a task on lag, effort or heat.',
      ],
      `Start LIVE sweep on the ${choice.arm} arm`,
      () =>
        act(
          '/api/helm/tune/start',
          { confirm: true },
          `Starting the sweep on the ${choice.arm} arm: checking it is still and in its reference pose.`,
        ),
    );
  };

  function closeCheckConfirm() {
    $('c-confirm').hidden = true;
  }
  $('c-confirm-cancel').onclick = closeCheckConfirm;

  function askCheck(arm) {
    const other = arm === 'left' ? 'right' : 'left';
    $('c-confirm-title').textContent = `Run the live joint sweep on the ${arm} arm?`;
    $('c-confirm-list').replaceChildren(
      ...[
        'The motors move on their own: each joint out and back, then across its range at its settings; the gripper opens fully and closes.',
        'The foot switch (e-stop) is in your hand throughout.',
        `The ${arm} arm hangs straight down in its reference pose, gripper closed, and its path is clear.`,
        `The ${other} arm stays disabled.`,
      ].map((text) => Object.assign(document.createElement('li'), { textContent: text })),
    );
    const go = $('c-confirm-go');
    go.textContent = `Sweep the ${arm} arm`;
    go.onclick = () => {
      closeCheckConfirm();
      act('/api/helm/check/live', { arm, confirm: true }, () => {
        showTab('tune'); // Its progress, Finish (X) and Disable (H) are there.
        return `Live joint sweep of the ${arm} arm starting: checking it is still and in its reference pose.`;
      });
    };
    $('c-confirm').hidden = false;
    $('c-confirm-cancel').focus();
  }

  return {
    askCheck,
    closeCheckConfirm,
    closeTuneConfirm,
    renderCheck,
    renderLeaders,
    renderTune,
    tuneKey,
  };
}
