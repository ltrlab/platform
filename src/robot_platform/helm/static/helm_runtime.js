// Helm HTTP request, state render orchestrator, startup bindings, and poll loop (extracted from helm.js).
import { linkedEpisode } from './replay.js';
import { SettingsPanel } from './settings.js';

export function createHelmRuntime(ctx) {
  const { $, closeDisable, responseMeta, stateOrder, underTorque } = ctx;

  async function request(path, payload, timeoutMs = payload === undefined ? 3000 : 15000) {
    const meta = { id: ++ctx.requestId, startedAt: performance.now() };
    const options =
      payload === undefined
        ? { cache: 'no-store', signal: AbortSignal.timeout(timeoutMs) }
        : {
            method: 'POST',
            cache: 'no-store',
            signal: AbortSignal.timeout(timeoutMs),
            body: JSON.stringify(payload),
            headers: { 'Content-Type': 'application/json', 'X-Helm-Token': ctx.token || '' },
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
    if (ctx.busy) return;
    ctx.busy = true;
    try {
      render(await request(path, payload));
      if (done) say(typeof done === 'function' ? done() : done, 'good');
    } catch (error) {
      say(error.message, 'bad');
    } finally {
      ctx.busy = false;
    }
  }

  function render(state) {
    if (!state) return;
    const meta = responseMeta.get(state);
    if (meta && state !== ctx.last && !stateOrder.accept(state, meta.id)) return;
    const newlyReceived = state !== ctx.last;
    ctx.last = state;
    if (newlyReceived) ctx.pedalControls.update(state, meta?.startedAt);
    ctx.renderGripperZero(state);
    ctx.renderJointZero(state);
    if (!underTorque(state)) closeDisable(); // Nothing left to drop: the question no longer applies.
    ctx.token = state.action_token;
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
    else if (session.stale_lock_pid && !ctx.lockNoticeShown)
      banner = `Took over a calibration lock left by exited process ${session.stale_lock_pid}.`;
    else if (ctx.replacedFiles(state)) banner = ctx.replacedFiles(state);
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
    if (!ctx.cards.size) {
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
          const card = ctx.build(row);
          ctx.cards.set(row.name, card);
          container.append(card);
        }
      }
      container.append($('head-setup')); // The head's section stays after the arms.
    }
    for (const row of limits.rows) ctx.update(ctx.cards.get(row.name), row, live);
    ctx.renderLeaders(state.leaders);
    ctx.renderTeleop(state.teleop);
    ctx.replayView?.setTeleop(state.teleop, state.mode);
    renderGripFeedback(state.teleop);
    renderSteady(state.teleop);
    ctx.renderHead(state);
    ctx.renderHeadset(state);
    ctx.renderHeadSetup(state);
    ctx.renderCalibration(state);
    ctx.renderTwin(state);
    ctx.renderMaps(state);
    ctx.renderRecording(state);
    ctx.renderUps(state.ups);
    ctx.renderPower(state);
    ctx.renderAccess(state);
    ctx.renderTune(state.tune, state);
    ctx.renderCheck(state.check);
    ctx.settingsPanel.updateContext(state);
    ctx.renderGlobalControls(state);
    ctx.renderMode(state);
    ctx.renderTask(state);
    ctx.updateCameraView();
    ctx.publishTelemetry(state);
    ctx.renderPedals();
  }

  // Helm on Minerva (helm --on-robot): the GELLO bridge from the operator PC, and which device is in control. Only the
  // device in control changes anything; any logged-in device can still Disable or Shut down. They take the place of the
  // Via choice and the mode pill (on Minerva, Helm reaches the robot one way and always in robot mode), so the header
  // still fits 1280 px; the details are in their tooltips.

  function openLinkedReplay() {
    const episode = linkedEpisode(location.hash);
    if (!episode) return;
    history.replaceState(null, '', location.pathname + location.search);
    ctx.showTab('replay');
    ctx.replayView.load(episode);
  }
  addEventListener('hashchange', openLinkedReplay);
  openLinkedReplay();

  $('connect').onclick = () => {
    const viewing = ctx.last?.live_view ? ctx.last.live_view.enabled : ctx.last?.link?.running;
    act(
      viewing ? '/api/helm/disconnect' : '/api/helm/connect',
      {},
      viewing
        ? 'Disconnected. CAN links are down; the live view stays off until Connect.'
        : 'Connecting. Motors stay disabled.',
    );
  };
  $('save').onclick = () => act('/api/helm/limits/save', {}, () => `Saved to ${ctx.last.limits.path}.`);
  $('c-run').onclick = () => act('/api/helm/check/run', {}, 'Minerva Check started. Motors stay disabled.');
  $('l-connect').onclick = () => {
    const connected = ['reading', 'connecting'].includes(ctx.last?.leaders?.state);
    act(
      connected ? '/api/helm/leaders/disconnect' : '/api/helm/leaders/connect',
      {},
      connected ? 'Leaders disconnected.' : 'Connecting the leaders (read-only).',
    );
  };
  $('l-capture').onclick = () => act('/api/helm/leaders/reference', {}, 'Leader zero set and saved.');
  $('l-save').onclick = () => act('/api/helm/leaders/save', {}, () => `Saved to ${ctx.last.leaders.path}.`);
  setTimeout(() => {
    ctx.lockNoticeShown = true;
  }, 15000);

  async function poll() {
    let state = null;
    try {
      if (!ctx.busy) state = await request('/api/helm/state');
    } catch (error) {
      document.body.dataset.feed = 'fault';
      ctx.pedalControls.disconnect();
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

  return {
    act,
    poll,
    render,
    request,
    say,
  };
}
