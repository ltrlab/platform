// The recording card (helm.js renderTask): one button that records, then finishes, and in words why it cannot.
//
// Every session on Live both arms can record (helm/teleop.py TeleopSession._session_capture): there is no setup step
// on the robot; the simulator's task scene is chosen before its session (Set up task). A failed episode keeps its
// partial file and ends only itself: Record starts the next one in the same session (2026-11-08).

const LIFECYCLE_READY = ['HOLD', 'TELEOP'];

// What the capture is waiting for before Record can start, from its status (helm/task_capture.py).
export function readiness(task) {
  const cameras = Object.entries(task.cameras || {}).filter(([, camera]) => camera && typeof camera === 'object');
  const stale = cameras
    .filter(([, camera]) => !camera.fresh)
    .map(([name, camera]) => (camera.error ? `${name} (${camera.error})` : name));
  if (stale.length) return `Waiting for camera frames: ${stale.join(', ')}.`;
  if (task.head && task.head.fresh === false)
    return 'Waiting for the head pose: the head must be running in this session.';
  const phase = task.task?.phase;
  return phase ? `Waiting: ${phase}.` : 'Waiting for the capture to be ready.';
}

// A start the capture refused ("no fresh head pose..."): its reason, until the next command; null otherwise.
export function refusedStart(task) {
  const command = task?.last_command || {};
  return command.state === 'failed' && command.action === 'start_record' ? command.error || 'no reason given' : null;
}

// The last saved episode, in words, or null: "Last episode saved · 1:18 · 1,174 frames".
export function lastEpisode(recording) {
  if (recording?.complete !== true || recording.active) return null;
  const { frames, hz } = recording;
  const words = ['Last episode saved'];
  if (Number.isFinite(frames) && hz > 0) {
    const seconds = Math.round(frames / hz);
    words.push(`${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`);
  }
  if (Number.isFinite(frames)) words.push(`${frames.toLocaleString('en-US')} frames`);
  return words.join(' · ');
}

// {setup, record: {action, label, enabled, reason}, failure, status, last}: `record` is the one button, `reason` why it
// cannot act (null when it can); `failure` the last failed episode's reason, kept until the next episode starts.
// Readiness is Helm's steady word (`record_ready`, helm/pedals.py Steady): `capture_ready` changes many times a second.
export function taskView(state) {
  const t = state?.teleop || {};
  const task = t.task || {};
  const simulation = state?.mode === 'simulation';
  const running = ['starting', 'running'].includes(t.phase);
  const recording = task.recording || {};
  const active = recording.active === true || recording.state === 'recording';
  const command = task.last_command || {};
  const pending = command.state === 'pending';
  const saving = (pending && command.action === 'stop_record') || ['finishing', 'stopping'].includes(recording.state);
  const refused = !active && !pending ? refusedStart(task) : null;
  const ready = task.record_ready ?? task.capture_ready;
  const failure = !active && recording.state === 'failed' && recording.error ? recording.error : null;
  let reason = null;
  if (t.recording_fault) reason = "This session's own log failed: stop the session before recording again.";
  else if (!running) reason = t.recording_unavailable || 'Start a session first.';
  else if (t.task_unavailable) reason = t.task_unavailable;
  else if (task.failed)
    reason = `Recording stopped in this session (${task.error || 'the capture ended'}): stop the session and start it again to record.`;
  else if (saving) reason = 'Saving the episode…';
  else if (active) reason = null;
  else if (pending) reason = 'Waiting for the capture to answer…';
  else if (!LIFECYCLE_READY.includes(t.state)) reason = 'Record works while the arms hold (E) or follow (T).';
  else if (!task.available) reason = 'The capture is starting…';
  else if (!ready) reason = readiness(task);
  const record = {
    action: active ? 'stop_record' : 'start_record',
    label: saving ? 'Saving…' : active ? 'Finish recording' : pending ? 'Starting…' : 'Record',
    enabled: running && reason === null,
    reason,
  };
  let status;
  if (t.recording_fault) status = 'Recording failed for this session.';
  else if (saving) status = reason;
  else if (active)
    status = `Recording${recording.episode ? ` episode ${recording.episode}` : ''}. Finish recording (or pedal A) saves it.`;
  else if (!running)
    status = t.recording_unavailable
      ? `A session started now records nothing: ${t.recording_unavailable}.`
      : simulation
        ? 'Start the session, then Record while the arms hold or follow.'
        : 'Every session on Live both arms can record: start one, then Record while the arms hold or follow.';
  else if (refused) status = `It did not start: ${refused}. ${record.enabled ? 'Press Record again.' : reason}`;
  else if (failure)
    status = `Episode failed: ${failure}. Its partial file is kept${record.enabled ? '; Record starts the next episode.' : '.'}`;
  else status = record.enabled ? 'Ready: Record (or pedal A) starts an episode.' : reason;
  return {
    setup: { shown: simulation, enabled: simulation && !running && !!state?.teleop },
    record,
    failure,
    status,
    last: lastEpisode(recording),
  };
}

// The task's spacing tidied as Helm tidies it (data/task_text.py clean): the same task typed twice is the same task.
export function tidyTask(text) {
  return String(text ?? '')
    .split(/\s+/)
    .filter(Boolean)
    .join(' ');
}

// The Task box (helm.js renderTaskName): {inUse, earlier, changed, use: {enabled}, note, missing}. `typed` is what the
// box holds now. The task is the operator's own words, never chosen from a list: `earlier` offers back only tasks they
// named before. A running session takes a change from its next episode; one recording keeps the task it started with.
export function taskNameView(state, typed) {
  const t = state?.teleop || {};
  const running = t.phase === 'running';
  const inUse = running && typeof t.recording_task === 'string' ? t.recording_task : t.recording_task_saved || '';
  const recording = t.task?.recording || {};
  const active = recording.active === true || recording.state === 'recording';
  const episodeTask = active && typeof recording.task === 'string' ? recording.task : null;
  const wanted = typed === undefined || typed === null ? inUse : tidyTask(typed);
  const changed = wanted !== inUse;
  const simulation = state?.mode === 'simulation';
  let note;
  if (changed)
    note = wanted
      ? `Use (or Enter) records “${wanted}” from the next episode.`
      : 'Use (or Enter) records the next episodes with no task named.';
  else if (!inUse)
    note = simulation
      ? 'No task named: the simulator records its cube handoff. Type what the demonstrations do.'
      : 'No task named: episodes are saved without one. Type what the demonstrations do.';
  else if (episodeTask !== null && episodeTask !== inUse)
    note = `This episode records “${episodeTask || 'no task'}”; the next records “${inUse}”.`;
  else note = active ? `This episode records “${inUse}”.` : `Each new episode records “${inUse}”.`;
  const starting = t.phase === 'starting'; // Helm takes a change once the session runs (teleop.py).
  return {
    inUse,
    earlier: (Array.isArray(t.recording_tasks) ? t.recording_tasks : []).filter(
      (old) => typeof old === 'string' && old !== inUse,
    ),
    changed,
    use: { enabled: Boolean(state?.teleop) && changed && !starting },
    note,
    missing: !inUse && !changed,
  };
}
