// Helm Teleop manual motor-tuning panel (extracted from helm.js).

export function createManualTuning(ctx) {
  const { $, poll, range, render, request, signed } = ctx;

  const manualFields = ['kp', 'kd', 'speed', 'follow', 'travel_rad'];
  const manualCards = new Map();
  let manualState = null,
    manualBase = null,
    manualDraft = new Map(),
    manualPending = false,
    manualConflict = false;
  // The velocity feed-forward switch as drafted, and whether a session runs (it switches only at a session start).
  let manualFeedforward = false,
    manualSessionRunning = false;
  const manualRetiredSessions = [];
  const manualNumber = (value) => (Number.isFinite(value) ? String(Number(value.toPrecision(6))) : '—');

  // Top following speed in open travel (teleop.lifecycle): a command leads the joint's position, predicted to when
  // it is computed, by at most its lead, and the drive sees it about a loop later, when the joint has closed v × lag
  // of it. At a steady speed v the pull Kp × (lead − v × lag) meets the damping Kd × v plus friction. J3 at 320 / 8
  // (live-20261013T031504Z): 0.70–0.75 rad/s estimated, 0.69–0.71 measured. With velocity fed forward the damping
  // acts about the command's speed, so Kd drops out: Kp × (lead − v × lag) meets friction alone.
  function leadLimitedSpeed(following, kp, kd, feedforward) {
    const pull = kp * following.max_lead - following.friction_nm;
    return pull <= 0 ? 0 : pull / ((feedforward ? 0 : kd) + kp * following.command_lag_s);
  }

  function manualEstimate(row, draft) {
    const f = row.following;
    if (!f || f.gripper) return { text: '', binds: '' };
    const [kp, kd, limit] = ['kp', 'kd', 'speed'].map((field) => manualValue(draft, field, row));
    if (![kp, kd, limit].every(Number.isFinite)) return { text: '', binds: '' };
    const vff = manualFeedforward,
      speed = leadLimitedSpeed(f, kp, kd, vff),
      lead = `${f.max_lead.toFixed(3)} rad`;
    const lag = `${(f.command_lag_s * 1000).toFixed(0)} ms`,
      values = `(${manualNumber(kp)} × ${f.max_lead.toFixed(4)} − ` + `${f.friction_nm.toFixed(2)})`;
    const title =
      (vff
        ? `(Kp × lead − friction) ÷ (Kp × ${lag}) = ${values} ÷ (${manualNumber(kp)} × ${f.command_lag_s.toFixed(3)}). ` +
          "The command's speed is fed forward, so Kd damps the joint about it instead of dragging it."
        : `(Kp × lead − friction) ÷ (Kd + Kp × ${lag}) = ${values} ÷ (${manualNumber(kd)} + ${manualNumber(kp)} × ` +
          `${f.command_lag_s.toFixed(3)}). Position-only control sends no velocity, so Kd drags against all motion.`) +
      ' The drive sees each command about a loop late. Open travel only: commands slow near either end.';
    // As shown (two decimals): 0.998 under a 1 rad/s limit reads as the limit, not "1.00, under your 1".
    if (Number(speed.toFixed(2)) >= limit)
      return {
        binds: 'limit',
        title,
        text:
          `Top speed is your ${manualNumber(limit)} rad/s limit; ` +
          `the ${lead} lead alone would allow ≈ ${speed.toFixed(2)} rad/s.`,
      };
    // A drive that reports no torque leaves its sweep's friction at zero (left J1: 5e-20 Nm).
    const friction = f.friction_nm >= 0.01 ? '' : ' No friction was measured for this joint, so expect less.';
    return {
      binds: 'lead',
      title,
      text:
        speed > 0
          ? `Top speed ≈ ${speed.toFixed(2)} rad/s, under your ${manualNumber(limit)} rad/s limit: the ${lead} lead caps it ` +
            `at these gains. Raise Kp to follow faster${vff ? '' : ' (lowering Kd does too, but damps less)'}.` +
            friction
          : `At this Kp the ${lead} lead pulls with ${(kp * f.max_lead).toFixed(2)} Nm, under the joint's ` +
            `${f.friction_nm.toFixed(2)} Nm of friction: it may not follow.`,
    };
  }
  // Draft text matches the Active line (9.799999999999999 shows as 9.8); text left as shown keeps the exact value.
  const manualText = (value) => (value == null ? '' : manualNumber(value));

  function manualValue(draft, field, row) {
    if (field === 'follow') return draft.follow;
    const value = draft[field].trim();
    if (row && value === manualText(row[field])) return row[field]; // Untouched: the exact applied value.
    return value === '' ? (field === 'travel_rad' ? null : NaN) : Number(value);
  }

  function manualRowChanged(motor, row) {
    const draft = manualDraft.get(motor);
    return !draft || manualFields.some((field) => manualValue(draft, field, row) !== row[field]);
  }

  function manualHasEdits() {
    return (
      !!manualBase &&
      (manualBase.rows.some((row) => manualRowChanged(row.motor, row)) ||
        manualFeedforward !== (manualBase.velocity_feedforward === true) ||
        [...manualCards.values()].some((card) =>
          [...card.querySelectorAll('input')].some((input) => input.validity.badInput),
        ))
    );
  }

  function resetManualDraft(settings) {
    manualBase = settings;
    manualFeedforward = settings.velocity_feedforward === true;
    $('manual-vff').checked = manualFeedforward;
    manualDraft = new Map(
      settings.rows.map((row) => [
        row.motor,
        Object.fromEntries(
          manualFields.map((field) => [field, field === 'follow' ? row[field] : manualText(row[field])]),
        ),
      ]),
    );
    manualConflict = false;
    for (const [motor, card] of manualCards) {
      const draft = manualDraft.get(motor);
      if (!draft) continue;
      for (const field of manualFields) {
        const input = card.querySelector(`[data-field="${field}"]`);
        if (field === 'follow') input.checked = draft[field];
        else input.value = draft[field];
      }
    }
  }

  function manualFeedback(message = '', bad = false) {
    $('manual-feedback').textContent = message;
    $('manual-feedback').className = `muted${bad ? ' bad' : ''}`;
  }

  function manualValid() {
    return [...manualCards.values()].every((card) =>
      [...card.querySelectorAll('input')].every((input) => input.checkValidity()),
    );
  }

  function updateManualActions() {
    if (!manualState?.enabled) return;
    const edits = manualHasEdits(),
      valid = manualValid();
    $('manual-apply').disabled = manualPending || manualConflict || !edits || !valid || !manualState.can_apply;
    $('manual-revert').disabled = manualPending || (!edits && !manualConflict);
    $('manual-save').disabled = manualPending || manualConflict || edits || !manualState.can_save;
    $('manual-restore').disabled =
      manualPending || manualConflict || edits || !manualState.saved_revision || !manualState.can_apply;
    $('manual-vff').disabled = manualPending || manualConflict || manualSessionRunning || !manualState.can_apply;
    $('manual-vff-note').textContent = manualSessionRunning
      ? `${manualState.velocity_feedforward ? 'On' : 'Off'} for this session; it switches at the next session start.`
      : manualFeedforward
        ? "From the next session: Kd damps each joint about its command's speed instead of dragging it. None is fed " +
          'toward an end inside its braking zone. Expect more overshoot when a fast move stops.'
        : 'Off: position only. Kd damps and also drags against motion (the safer, slower default).';
    $('manual-mirror-left').disabled = manualPending || manualConflict || !mirrorPairs('left', 'right').length;
    $('manual-mirror-right').disabled = manualPending || manualConflict || !mirrorPairs('right', 'left').length;
    $('manual-gate').textContent = manualPending
      ? 'Waiting for the receiver to acknowledge the settings…'
      : manualConflict
        ? 'The session or active settings changed. Revert edits to review the current values before applying.'
        : !valid
          ? 'Enter finite values within the displayed bounds. Travel may be blank.'
          : !manualState.can_apply
            ? manualState.reason || 'Hold with T before applying settings.'
            : edits
              ? 'Draft edits are not active. Apply to test them; Save writes only applied settings.'
              : !manualState.can_save && manualState.dirty
                ? manualState.reason || 'Saving is not available in this state.'
                : '';
    for (const [motor, card] of manualCards) {
      const row = manualState.rows.find((row) => row.motor === motor);
      const changed = row && manualRowChanged(motor, row);
      card.dataset.edited = String(!!changed);
      card.querySelector('.manual-draft-status').textContent = changed ? 'Draft · not applied' : 'Matches active';
      const estimate = card.querySelector('.manual-estimate'),
        speed = row ? manualEstimate(row, manualDraft.get(motor)) : {};
      estimate.textContent = speed.text || '';
      estimate.hidden = !speed.text;
      estimate.title = speed.title || '';
      estimate.dataset.binds = speed.binds || '';
      for (const input of card.querySelectorAll('input')) input.disabled = manualPending;
    }
  }

  function buildManualRow(row) {
    const card = document.createElement('div');
    card.className = 'manual-row';
    card.innerHTML = `<div class="manual-row-head"><div><b class="manual-label"></b><span class="motor"></span></div>
        <label class="manual-follow"><input type="checkbox" data-field="follow"> Follow</label></div>
      <p class="manual-active"></p><div class="manual-fields"></div>
      <p class="manual-estimate"></p><span class="manual-draft-status"></span>`;
    card.querySelector('.manual-label').textContent = row.label;
    card.querySelector('.motor').textContent = row.motor;
    const fields = [
      ['kp', 'Kp'],
      ['kd', 'Kd'],
      ['speed', 'Speed · rad/s'],
      ['travel_rad', 'Travel · ±rad'],
    ];
    for (const [field, title] of fields) {
      const label = document.createElement('label');
      label.textContent = title;
      const input = document.createElement('input');
      input.type = 'number';
      input.dataset.field = field;
      input.step = 'any';
      input.required = field !== 'travel_rad';
      input.setAttribute('aria-label', `${row.label}: draft ${title}`);
      if (field === 'travel_rad') input.placeholder = 'Full range';
      const bound = document.createElement('small');
      bound.dataset.bound = field;
      label.append(input, bound);
      card.querySelector('.manual-fields').append(label);
    }
    const draft = manualDraft.get(row.motor);
    for (const input of card.querySelectorAll('input')) {
      const field = input.dataset.field;
      if (field === 'follow') {
        input.checked = draft.follow;
        input.setAttribute('aria-label', `${row.label}: follow the leader (unchecked holds position)`);
      } else input.value = draft[field];
      input.addEventListener('input', () => {
        const current = manualDraft.get(row.motor);
        current[field] = field === 'follow' ? input.checked : input.value;
        manualFeedback();
        updateManualActions();
      });
    }
    return card;
  }

  function renderManual(t) {
    const settings = t?.tuning;
    $('manual-tuning').hidden = !settings?.enabled;
    $('settings-manual-unavailable').hidden = !!settings?.enabled;
    if (!settings?.enabled) return;
    // A late poll must not replace an acknowledged revision or a newer session.
    if (
      manualRetiredSessions.includes(settings.session_id) ||
      (manualState?.session_id === settings.session_id && settings.revision < manualState.revision)
    )
      return;
    const changed =
      !manualState || manualState.session_id !== settings.session_id || manualState.revision !== settings.revision;
    if (manualState && manualState.session_id !== settings.session_id) {
      manualRetiredSessions.push(manualState.session_id);
      if (manualRetiredSessions.length > 8) manualRetiredSessions.shift();
    }
    if (changed) {
      if (manualHasEdits()) manualConflict = true;
      else resetManualDraft(settings);
    }
    manualState = settings;
    manualSessionRunning = t.phase === 'running';
    const container = $('manual-rows'),
      layout = settings.rows.map((row) => row.motor).join(',');
    if (container.dataset.layout !== layout) {
      container.dataset.layout = layout;
      container.replaceChildren();
      manualCards.clear();
      let arm = null;
      for (const row of settings.rows) {
        if (!manualDraft.has(row.motor))
          manualDraft.set(
            row.motor,
            Object.fromEntries(
              manualFields.map((field) => [field, field === 'follow' ? row[field] : manualText(row[field])]),
            ),
          );
        const nextArm = row.motor.startsWith('left_')
          ? 'LEFT ARM'
          : row.motor.startsWith('right_')
            ? 'RIGHT ARM'
            : 'JOINTS';
        if (nextArm !== arm) {
          const heading = document.createElement('h3');
          heading.className = 'arm';
          heading.textContent = arm = nextArm;
          container.append(heading);
        }
        const card = buildManualRow(row);
        manualCards.set(row.motor, card);
        container.append(card);
      }
    }
    const applied = t.phase === 'running' ? 'Active in session' : 'Ready for next session';
    $('manual-state').textContent =
      `${applied} · ${settings.dirty ? 'changes not saved' : settings.saved_revision ? 'matches saved settings' : 'profile defaults'}`;
    if (t.phase === 'running' && Number.isFinite(t.observation_age_ms) && t.observation_age_ms > 500)
      $('manual-state').textContent += ` · joint display is ${(t.observation_age_ms / 1000).toFixed(1)} s old`;
    const following = settings.rows.filter((row) => row.follow);
    $('manual-scope').textContent =
      `Applied follow selection: ${following.length ? following.map((row) => row.label).join(', ') : 'none; all joints hold'}.` +
      (settings.control === 'direct-velocity-feedforward'
        ? " Control: velocity fed forward, so Kd damps each joint about its command's speed (raise it to damp wobble)."
        : settings.control === 'direct-position-only'
          ? ' Control: position only, so Kd also drags against motion.'
          : '');
    for (const row of settings.rows) {
      const card = manualCards.get(row.motor);
      card.querySelector('.manual-active').textContent =
        `Active: Kp ${manualNumber(row.kp)} · Kd ${manualNumber(row.kd)} · ` +
        `${manualNumber(row.speed)} rad/s · ${row.travel_rad == null ? 'full usable travel' : `±${manualNumber(row.travel_rad)} rad`} · ${row.follow ? 'follows' : 'holds'}`;
      for (const [field, bounds] of Object.entries(row.bounds)) {
        const input = card.querySelector(`[data-field="${field}"]`),
          bound = card.querySelector(`[data-bound="${field}"]`);
        if (!input || !bound) continue;
        [input.min, input.max] = bounds.map(String);
        bound.textContent = `${manualNumber(bounds[0])}–${manualNumber(bounds[1])}`;
        bound.title = 'Receiver bounds; these cannot be raised from this panel';
      }
    }
    updateManualActions();
  }

  async function manualAction(action) {
    if (!manualState || manualPending || ctx.busy) return;
    const edits = manualHasEdits();
    if (
      manualConflict ||
      (action === 'apply'
        ? !edits || !manualValid() || !manualState.can_apply
        : edits || (action === 'save' ? !manualState.can_save : !manualState.can_apply))
    )
      return;
    const payload = { session_id: manualState.session_id, revision: manualState.revision };
    if (action === 'apply') {
      payload.joints = manualState.rows.map((row) => ({
        motor: row.motor,
        ...Object.fromEntries(
          manualFields.map((field) => [field, manualValue(manualDraft.get(row.motor), field, row)]),
        ),
      }));
      payload.velocity_feedforward = manualFeedforward;
    }
    manualPending = ctx.busy = true;
    manualFeedback();
    updateManualActions();
    try {
      const state = await request(`/api/helm/teleop/tuning/${action}`, payload);
      const acknowledged = state?.teleop?.tuning;
      if (!acknowledged?.enabled)
        throw new Error('Settings acknowledgement is missing. Refresh the session state before retrying.');
      resetManualDraft(acknowledged);
      manualState = acknowledged;
      render(state);
      const ready =
        state.teleop.phase === 'running'
          ? 'Engage with T when ready to test.'
          : 'Ready for the next session. Start, Idle, Enable, then Engage to test.';
      manualFeedback(
        action === 'save'
          ? 'Applied settings saved for future sessions.'
          : `${action === 'restore' ? 'Saved settings restored and applied.' : 'Settings applied.'} ${ready}`,
      );
    } catch (error) {
      manualFeedback(`${error.message} Your draft edits have been kept.`, true);
    } finally {
      manualPending = ctx.busy = false;
      updateManualActions();
    }
  }

  $('manual-apply').onclick = () => manualAction('apply');
  $('manual-vff').onchange = () => {
    manualFeedforward = $('manual-vff').checked;
    updateManualActions();
  };
  $('manual-save').onclick = () => manualAction('save');
  $('manual-restore').onclick = () => manualAction('restore');
  $('manual-revert').onclick = () => {
    if (!manualState || manualPending) return;
    resetManualDraft(manualState);
    manualFeedback('Draft edits reverted. Active motor settings are unchanged.');
    updateManualActions();
  };

  // Copy one arm's Kp, Kd and speed to the same joints of the other arm, as draft edits that Apply uses. Follow
  // and travel stay per arm. A value outside the other joint's bounds is clamped to them, and the panel says so.
  const MIRRORED_FIELDS = ['kp', 'kd', 'speed'];
  function mirrorPairs(from, to) {
    // [source row, same joint on the other arm], for joints both arms have.
    const rows = manualState?.rows || [];
    return rows
      .filter((row) => row.motor.startsWith(`${from}_`))
      .map((row) => [row, rows.find((other) => other.motor === `${to}_${row.motor.slice(from.length + 1)}`)])
      .filter(([, target]) => target);
  }

  function manualMirror(from, to) {
    if (!manualState || manualPending || manualConflict) return;
    const clamped = [];
    const pairs = mirrorPairs(from, to);
    for (const [source, target] of pairs) {
      const draft = manualDraft.get(target.motor),
        card = manualCards.get(target.motor);
      for (const field of MIRRORED_FIELDS) {
        const value = manualValue(manualDraft.get(source.motor), field, source);
        if (!Number.isFinite(value)) continue; // An unfinished draft entry is left for the operator.
        const [low, high] = target.bounds[field];
        const fitted = Math.min(Math.max(value, low), high);
        if (fitted !== value)
          clamped.push(
            `${target.label} ${field === 'speed' ? 'speed' : field === 'kp' ? 'Kp' : 'Kd'} ${manualNumber(fitted)}`,
          );
        draft[field] = manualText(fitted);
        const input = card?.querySelector(`[data-field="${field}"]`);
        if (input) input.value = draft[field];
      }
    }
    manualFeedback(
      `Copied Kp, Kd and speed of ${pairs.length} ${from} joints to the ${to} arm as draft edits; ` +
        'follow and travel are unchanged. Apply to use them.' +
        (clamped.length ? ` Clamped to the ${to} arm's bounds: ${clamped.join(', ')}.` : ''),
    );
    updateManualActions();
  }
  $('manual-mirror-left').onclick = () => manualMirror('left', 'right');
  $('manual-mirror-right').onclick = () => manualMirror('right', 'left');

  return {
    renderManual,
  };
}
