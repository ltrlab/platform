// Policy mode on the page: the choices (hold_still and the policies exported to Minerva), and what a running
// policy session shows. The session itself is teleop's: helm.js starts it with the live confirmation.

export const HOLD_STILL = 'hold_still';

// The select's choices from /api/helm/policies: hold_still first, then each exported or remote LAN policy (newest first).
export function policyOptions(listing) {
  const options = [
    { value: HOLD_STILL, label: 'hold_still · holds the reference pose (try policy mode)', disabled: false, task: '' },
  ];
  for (const row of listing?.policies || []) {
    const remote = row.kind === 'minerva_remote_policy' || String(row.spec || '').startsWith('remote:');
    const cameras = Array.isArray(row.camera_roles) ? `${row.camera_roles.length} cameras` : 'cameras unknown';
    const value = row.spec || `${remote ? 'remote' : 'lerobot'}:${row.path}`;
    const title = row.error || (row.endpoint ? `${row.endpoint}${row.task ? ` · ${row.task}` : ''}` : row.path);
    options.push({
      value,
      disabled: !!row.error,
      title,
      task: row.task || '',
      label:
        `${row.name} · ${row.policy_type || 'policy'} ${row.fps ? `${row.fps} fps` : ''} · ${cameras}` +
        (remote ? ' · remote' : '') +
        (row.error ? ` · ${row.error}` : ''),
    });
  }
  return options;
}

// A spec's short name: hold_still, or the policy's directory.
export function policyLabel(spec) {
  if (!spec) return '—';
  if (spec === HOLD_STILL) return HOLD_STILL;
  let path = spec;
  for (const prefix of ['lerobot:', 'remote:', 'checkpoint:']) {
    if (path.startsWith(prefix)) {
      path = path.slice(prefix.length);
      break;
    }
  }
  return path.split(/[\\/]/).filter(Boolean).pop() || spec;
}

// Whether a running policy session may switch its language task instruction now (never while the policy moves the arms
// or while an episode is recording).
export function canSwitchPolicyTask(state, policy, recordingActive = false) {
  if (!policy || policy.loading || recordingActive) return false;
  if (policy.takeover && policy.driver === 'leaders')
    return ['DISABLED', 'IDLE', 'HOLD', 'ENGAGING', 'TELEOP'].includes(state);
  return ['DISABLED', 'IDLE', 'HOLD'].includes(state);
}

// The card's numbers: chunks answered, the newest one's age and the inference time.
export function policyStats(policy) {
  if (!policy) return '';
  if (policy.loading) return 'loading the policy…';
  const parts = [`${policy.chunks ?? 0} chunks`];
  if (Number.isFinite(policy.chunk_age_s)) parts.push(`${policy.chunk_age_s.toFixed(2)} s old`);
  if (Number.isFinite(policy.inference_ms)) parts.push(`${Math.round(policy.inference_ms)} ms`);
  if (policy.stale_cycles) parts.push(`${policy.stale_cycles} stale cycles`);
  return parts.join(' · ');
}

// Who drives a policy session with takeover (policy corrections): the policy, or the operator with the leaders.
export function driverText(policy) {
  if (!policy?.takeover) return '';
  return policy.driver === 'leaders' ? 'You drive: your corrections are recorded as yours' : 'The policy drives';
}

// The card's switch: what O (or pedal B while the arms follow) does next; null where it means nothing.
export function switchLabel(state, policy) {
  if (!policy?.takeover || policy.loading || !['DISABLED', 'IDLE', 'HOLD', 'ENGAGING', 'TELEOP'].includes(state))
    return null;
  return policy.driver === 'leaders' ? 'Hand back (O)' : 'Take over (O)';
}

// What the operator does next, by the lifecycle state and, with takeover, by who drives.
export function policyNote(state, policy) {
  if (!policy) return '';
  if (policy.loading) return 'Loading the policy onto the GPU: its first calls take a few seconds.';
  if (policy.takeover && policy.driver === 'leaders') {
    if (state === 'TELEOP')
      return 'You drive the arms with the leaders: a correction. Hand back (pedal B or O) holds them, then Resume gives them to the policy.';
    if (state === 'ENGAGING') return 'Aligning the arms to your leaders at the alignment speed.';
    if (state === 'HOLD')
      return 'You drive next: line up the leaders with the arms, then Resume (pedal B or T) aligns the arms to them. O gives them back to the policy instead.';
    return 'You drive first: Enable (E), then Engage (T) aligns the arms to your leaders.';
  }
  if (state === 'TELEOP')
    return policy.takeover
      ? 'The policy drives the arms. Take over (pedal B or O): they hold, then Resume aligns them to your leaders. Shutdown (X) lowers; the foot switch cuts power.'
      : 'The policy drives the arms. Hold (T) pauses; Shutdown (X) lowers; the foot switch cuts power.';
  if (state === 'ENGAGING') return "Aligning to the policy's first action at the alignment speed.";
  if (state === 'HOLD')
    return policy.aligned
      ? "Engage (T) moves the arms to the policy's first action at the alignment speed, then the policy drives them."
      : "Computing the policy's first action from where the arms hold…";
  if (state === 'IDLE') return 'Enable (E) holds the arms and asks the policy for its first action.';
  return 'Idle (I), then Enable (E): the policy plans from where the arms are; Engage (T) hands it the arms.';
}
