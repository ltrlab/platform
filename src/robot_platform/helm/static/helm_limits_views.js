// Helm joint limit cards, zeroing, access control, task name box, and teleop joint cards (extracted from helm.js).
import { bridgeView } from './network.js';
import { taskNameView, tidyTask } from './task_view.js';
import { jointZeroBlocked, jointZeroResult, jointZeroStatus, pendingLines, zeroChoices } from './joint_zero.js';

export function createLimitsViews(ctx) {
  const { $, DEG, act, fixed, range, request, say, signed } = ctx;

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
        saved
          ? 'Wider than the saved range. Confirm to replace it.'
          : 'Both ends held. Confirm when this joint is done.',
      ];
    else if (saved) [status, text] = ['saved', `Saved ${range(saved)} · new sweep: ${problem}`];
    else [status, text] = ['sweeping', problem];
    if (row.jumps) text += ` · ${row.jumps} sudden jump${row.jumps > 1 ? 's' : ''} ignored`;
    if (row.discarded && !row.samples)
      text += ' · Reading jumped across a reconnect, so the unsaved sweep was discarded';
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
    if (state?.robot?.connection && !['tether', 'robot'].includes(state.robot.connection))
      return 'Choose Tether first.';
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
      lastResult = zero?.last;
    if (busy) return;
    if (blocked) {
      node.textContent = blocked;
      node.classList.remove('bad');
      return;
    }
    if (gripperZeroError && !(lastResult?.finished_at > gripperZeroError.at)) {
      node.textContent = gripperZeroError.message;
      node.classList.add('bad');
      return;
    }
    if (!lastResult) return;
    const name = lastResult.motor === 'left_gripper' ? 'Left gripper' : 'Right gripper';
    const value = (v) => (Number.isFinite(v) ? `${v.toFixed(4)} rad` : '—');
    node.classList.toggle('bad', !lastResult.success);
    node.textContent = lastResult.success
      ? `${name} zeroed: read ${value(lastResult.before_rad)} before, ${value(lastResult.after_save_rad ?? lastResult.after_zero_rad)} after` +
        `${lastResult.save_response_missing ? ' (the drive gave no reply to the save)' : ''}. Saved on the drive; power-cycle ` +
        'the arm, then check it still reads 0 when closed.'
      : `${name} not zeroed: ${lastResult.error || 'the robot reported a failure'}`;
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
      renderGripperZero(ctx.last);
      try {
        ctx.render(await request('/api/helm/grippers/zero', { motor: block.dataset.motor, confirm: true }, 90000));
      } catch (error) {
        gripperZeroError = { message: `Not zeroed: ${error.message}`, at: Date.now() / 1000 };
      } finally {
        gripperZeroPending = false;
        renderGripperZero(ctx.last);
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
            if (ctx.last) renderJointZero(ctx.last);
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
    if (ctx.last) renderJointZero(ctx.last);
    try {
      ctx.render(await request(`/api/helm/joint-zero/${action}`, payload, 240000));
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
      if (ctx.last) renderJointZero(ctx.last);
    }
  }
  $('jz-choose').onclick = () => {
    $('jz-picker').hidden = false;
  };
  $('jz-cancel').onclick = () => {
    $('jz-picker').hidden = true;
    jointZeroChosen.clear();
    if (ctx.last) renderJointZero(ctx.last);
  };
  $('jz-cycled').onchange = () => {
    if (ctx.last) renderJointZero(ctx.last);
  };
  $('jz-zero').onclick = () => jointZeroAction('zero', { motors: [...jointZeroChosen], confirm: true });
  $('jz-verify-go').onclick = () => jointZeroAction('verify', { confirm: true });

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
    ctx.renderNetwork(state.network);
    ctx.renderPairing(state.pairing);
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
    const holder = ctx.last?.access?.holder;
    if (holder && performance.now() > claimArmed) {
      // Asked in the page: embedded browsers suppress confirm().
      claimArmed = performance.now() + 4000;
      $('access-claim').textContent = `Take control from ${holder.device}?`;
      return;
    }
    claimArmed = 0;
    act('/api/helm/control/claim', {}, 'This device is in control.');
  };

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
      if (ctx.last) renderTaskName(ctx.last);
      return task ? `Each new episode records “${task}”.` : 'New episodes record no task.';
    });
  };
  $('task-name-text').oninput = () => ctx.last && renderTaskName(ctx.last);
  $('task-name-text').onkeydown = (event) => {
    if (event.key !== 'Escape' || taskNameSynced === null) return;
    $('task-name-text').value = taskNameSynced; // Back to the task in use.
    if (ctx.last) renderTaskName(ctx.last);
  };
  $('task-name-text').onblur = () => ctx.last && renderTaskName(ctx.last);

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

  return {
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
  };
}
