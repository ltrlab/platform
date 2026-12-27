// Replay: recorded episodes played back by their own clock.
//
// ReplayModel is the playhead, with no DOM: frames are shown at their recorded times, so uneven gaps between frames
// replay in real time at any speed. ReplayView renders it (episode list, cameras, scrubber, joint timeline) and
// tells subscribers about every frame it shows, the hook for later layers (3D pose, overlays, annotations).

export const ROLE_ORDER = ['head', 'right_wrist', 'left_wrist']; // Top to bottom in the stacked column, as Teleop.
export const ROLE_LABEL = { head: 'Head', right_wrist: 'Right wrist', left_wrist: 'Left wrist' };
// An episode's cameras in that order, then any others as recorded.
export const orderRoles = (roles) =>
  ROLE_ORDER.filter((role) => roles.includes(role)).concat(roles.filter((role) => !ROLE_ORDER.includes(role)));
export const SPEEDS = [0.1, 0.25, 0.5, 0.75, 1, 2, 4]; // On the arms, up to 1x (ARM_SPEEDS).
export const PREFETCH_S = 1.2;
export const JOINT_COLORS = ['#7cc4ff', '#7fdca4', '#f2c380', '#ff8b98', '#c39bff', '#7fe0dc'];
// The same hues, deep enough to read on the white day screen.
export const JOINT_COLORS_DAY = ['#1f6fbf', '#1b8a4c', '#a86400', '#c2334a', '#7a4fd0', '#0f8a85'];
// The timeline's chrome, in Helm's type (fonts.css) at 16 px: the dark screen at night, and by day the white one the
// rest of the page has (theme.js sets <html data-theme>).
export const TIMELINE = {
  night: {
    background: '#12151a',
    lane: '#363d47',
    label: '#a9b2bd',
    font: "'Atkinson Hyperlegible Next', system-ui, sans-serif",
    fontPx: 16,
    playhead: '#f2f4f7',
    playheadPx: 2,
  },
  day: {
    background: '#ffffff',
    lane: '#d5dbe3',
    label: '#566070',
    font: "'Atkinson Hyperlegible Next', system-ui, sans-serif",
    fontPx: 16,
    playhead: '#15181d',
    playheadPx: 2,
    colors: JOINT_COLORS_DAY,
  },
};
export const timelineLook = (canvas) => {
  const root = canvas.ownerDocument?.documentElement?.dataset || {};
  return TIMELINE[root.theme === 'dark' ? 'night' : 'day'];
};

// The 3D model's pose at a replayed frame: the recorded positions mapped onto the URDF joints as the stopped reader
// maps live ones, sent to the viewer as its own telemetry stream (a recording does not go stale).
export function replayTelemetry(view, live, sequence) {
  const names = view?.summary?.joints || [],
    q = view?.series?.qpos?.[view?.index],
    mapping = view?.mapping;
  if (!live?.model || !live?.urdf_sha256 || !Array.isArray(q) || !mapping) return null;
  const rows = [];
  names.forEach((motor, column) => {
    const entry = mapping[motor],
      value = q[column];
    if (!entry || !Number.isFinite(value)) return;
    rows.push({
      motor,
      joint: entry.joint,
      label: motor,
      position: entry.scale * value + entry.offset,
      position_unit: entry.unit,
      source: 'replay',
      age_seconds: 0,
      stale: false,
      mapping_verified: true,
    });
  });
  return {
    model: live.model,
    urdf_sha256: live.urdf_sha256,
    stream_id: `replay:${view.episode}`,
    sequence,
    rows,
    age_seconds: 0,
    stale: false,
    stale_after_s: 86400,
  };
}

// The recording a link names (#replay=<session>/<episode>), or null: The Kitchen's Policies page links to one this way.
export function linkedEpisode(hash) {
  const match = /^#replay=([A-Za-z0-9][A-Za-z0-9._-]{0,63})(?:\/|%2F)(task_episode_[0-9a-f]{32})$/.exec(hash || '');
  return match ? `${match[1]}/${match[2]}` : null;
}

export class ReplayModel {
  constructor() {
    this.speed = 1;
    this.load([]);
  }

  load(times) {
    this.times = Array.from(times ?? [], Number);
    this.index = 0;
    this.playing = false;
    this.anchor = null;
  }

  get length() {
    return this.times.length;
  }
  get last() {
    return Math.max(0, this.length - 1);
  }
  get duration() {
    return this.length > 1 ? this.times[this.last] - this.times[0] : 0;
  }
  get time() {
    return this.length ? this.times[this.index] - this.times[0] : 0;
  }
  get atEnd() {
    return this.index >= this.last;
  }

  // The last frame recorded at or before `t` seconds from the first.
  indexAt(t) {
    if (this.length < 2) return 0;
    const target = this.times[0] + t;
    if (!(target > this.times[0])) return 0;
    if (target >= this.times[this.last]) return this.last;
    let lo = 0,
      hi = this.last;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (this.times[mid] <= target) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  seek(index, now) {
    const target = Math.round(Number(index));
    this.index = Math.min(this.last, Math.max(0, Number.isFinite(target) ? target : 0));
    if (this.playing) this.anchor = { wall: now, t: this.time };
    return this.index;
  }

  seekTime(t, now) {
    return this.seek(this.indexAt(t), now);
  }

  step(frames) {
    this.pause();
    return this.seek(this.index + frames);
  }

  play(now) {
    if (this.length < 2) return false;
    if (this.atEnd) this.index = 0;
    this.playing = true;
    this.anchor = { wall: now, t: this.time };
    return true;
  }

  pause() {
    this.playing = false;
    this.anchor = null;
  }

  toggle(now) {
    if (this.playing) {
      this.pause();
      return false;
    }
    return this.play(now);
  }

  setSpeed(speed, now) {
    if (!(speed > 0) || !Number.isFinite(speed)) throw new RangeError('Playback speed must be a positive number');
    if (this.playing) this.anchor = { wall: now, t: this.time };
    this.speed = speed;
  }

  // Advance by the wall clock; true when something to show changed (a new frame, or playback ended).
  tick(now) {
    if (!this.playing || !this.anchor) return false;
    const t = this.anchor.t + ((now - this.anchor.wall) / 1000) * this.speed;
    const previous = this.index;
    if (t >= this.duration) {
      this.index = this.last;
      this.pause();
      return true;
    }
    this.index = this.indexAt(t);
    return this.index !== previous;
  }
}

export function formatSeconds(seconds) {
  if (!Number.isFinite(seconds)) return '—';
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  const minutes = Math.floor(seconds / 60);
  return `${minutes}:${(seconds - minutes * 60).toFixed(1).padStart(4, '0')}`;
}

// A session's time from its name: the robot's 'live-20261021T004507Z', the simulation's 'sim-…' or a bare
// '20261021T004507Z' -> a Date; a generated run's own folder name -> null.
export function sessionDate(session) {
  const match = /^(?:live-|sim-)?(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z$/.exec(session || '');
  if (!match) return null;
  const [, y, mo, d, h, mi, s] = match.map(Number);
  return new Date(Date.UTC(y, mo - 1, d, h, mi, s));
}

// Where an episode came from (helm.episode_worker's data_source and collection_mode): '' for the robot's.
export function episodeOrigin(episode) {
  if (episode?.data_source !== 'simulation') return '';
  return episode.collection_mode ? 'Generated' : 'Simulated in Helm';
}

// Episodes grouped by session, newest session first (by the time its name gives, else its newest episode's), the
// robot's, the simulation's and generated runs together; within one, numbered in recording order.
export function groupEpisodes(episodes) {
  const sessions = new Map();
  for (const episode of episodes || []) {
    if (!sessions.has(episode.session)) sessions.set(episode.session, []);
    sessions.get(episode.session).push(episode);
  }
  return [...sessions.entries()]
    .map(([session, list]) => {
      const ordered = [...list]
        .sort((a, b) => a.modified - b.modified)
        .map((episode, i) => ({ ...episode, number: i + 1 }));
      const date = sessionDate(session);
      const when = date ? date.getTime() / 1000 : Math.max(...list.map((episode) => episode.modified ?? 0));
      return { session, date, origin: episodeOrigin(ordered[0]), when, episodes: ordered.reverse() };
    })
    .sort((a, b) => b.when - a.when || (a.session < b.session ? 1 : a.session > b.session ? -1 : 0))
    .map(({ when, ...group }) => group);
}

// An episode's training verdict: 'keep', 'discard', or null (not reviewed, or cleared).
export function verdictOf(episode) {
  const verdict = episode?.review?.verdict;
  return verdict === 'keep' || verdict === 'discard' ? verdict : null;
}

// How many episodes are kept, discarded and still to review.
export function reviewCounts(episodes) {
  const counts = { keep: 0, discard: 0, unreviewed: 0 };
  for (const episode of episodes || []) counts[verdictOf(episode) ?? 'unreviewed'] += 1;
  return counts;
}

// Whether `episode` shows under the list filter 'all', 'unreviewed', 'keep' or 'discard'.
export function shownBy(filter, episode) {
  return !filter || filter === 'all' || (verdictOf(episode) ?? 'unreviewed') === filter;
}

// What a live replay would drive: the receiver Teleop has selected, and where its loop runs.
export function receiverLabel(teleop, mode) {
  if (!teleop) return 'No teleop profile';
  const choice = teleop.receiver_choice || { mode: 'virtual' };
  if (choice.mode === 'live')
    return `LIVE · ${choice.arm === 'both' ? 'both arms' : `${choice.arm} arm`} · motors move`;
  const where = teleop.target === 'pc' ? 'loop on this PC' : "loop on Minerva's Jetson";
  return `${mode === 'simulation' ? 'Simulated Minerva' : 'Virtual receiver'} · ${where} · no motors move`;
}

// On the arms: the speeds a replay plays at (faster than recorded is refused), and the loops it can run.
export const ARM_SPEEDS = [0.1, 0.25, 0.5, 0.75, 1];
export const ARM_LOOPS = [
  ['off', 'Once'],
  ['episode', 'Loop this episode'],
  ['list', "Loop this session's episodes"],
];

// The replay the arms play now (the loop's view of it) while a replay session runs, else null.
export function armsReplay(teleop) {
  return teleop && ['running', 'starting'].includes(teleop.phase) && teleop.replay ? teleop.replay : null;
}

// True while the arms play on, or are about to (one press stepping to Engage): Pause is the thing to offer.
export function armsPlaying(state, replay) {
  if (!replay || replay.finished || replay.blocked) return false;
  if (replay.starting) return true;
  return !replay.paused && ['ENGAGING', 'TELEOP'].includes(state);
}

// `id`'s session's complete episodes in the order recorded: a list loop plays them in turn.
export function sessionPlaylist(episodes, id) {
  const group = groupEpisodes(episodes).find((item) => item.episodes.some((episode) => episode.id === id));
  if (!group) return [id];
  return group.episodes
    .filter((episode) => episode.complete && !episode.partial && !episode.error)
    .sort((a, b) => a.number - b.number)
    .map((episode) => episode.id);
}

// ON THE ARMS's main button for the selected episode: start a session playing it, switch the running replay to it,
// or none (the arms play it already); `reason` says why it cannot.
export function armsButton(teleop, mode, episode, entry) {
  const arms = armsReplay(teleop);
  const complete = !!episode?.summary?.complete && !entry?.partial;
  if (!episode) return { action: null, label: '', reason: '' };
  if (arms) {
    if (arms.episode === episode.id) return { action: null, label: '', reason: '' };
    return {
      action: 'switch',
      label: 'Play this on the arms',
      reason: !complete
        ? 'Only a complete episode can be replayed on the arms.'
        : arms.loading
          ? 'Still reading the last one asked for.'
          : arms.blocked || '',
    };
  }
  const live = teleop?.receiver_choice?.mode === 'live';
  const label = live ? 'Play LIVE on Minerva' : mode === 'simulation' ? 'Play on simulated Minerva' : 'Play on Minerva';
  let reason = '';
  if (!teleop) reason = 'Replaying on the arms needs Helm started with a teleop profile.';
  else if (!complete) reason = 'Only a complete episode can be replayed on the arms.';
  else if (['running', 'starting'].includes(teleop.phase)) reason = 'Stop the teleop session in Teleop first.';
  return { action: 'start', label, reason };
}

// What the arms do now, for the line under ON THE ARMS: {text, tone}. `label(id)` names an episode.
export function armsStatus(state, replay, label = (id) => id) {
  if (!replay) return { text: '', tone: '' };
  if (replay.blocked) return { text: replay.blocked, tone: 'bad' };
  if (replay.error) return { text: replay.error, tone: 'bad' };
  if (replay.loading) return { text: `Reading ${label(replay.loading)}: the arms go on as they are.`, tone: 'warn' };
  const loop =
    replay.loop === 'episode'
      ? ` · looping, ${replay.loops} done`
      : replay.loop === 'list'
        ? ` · looping ${replay.playlist.length} episodes, round ${replay.loops + 1}`
        : '';
  const starting = {
    DISABLED: 'Starting: powering the motors (Idle)…',
    IDLE: 'Starting: holding the arms (Enable)…',
    HOLD: 'Starting: the arms move to the frame at the alignment speed (Engage)…',
  };
  if (replay.starting)
    return { text: starting[state] || 'Starting the session: the arms are checked, then the receiver…', tone: 'warn' };
  if (state === 'ENGAGING')
    return { text: `Aligning: the arms move to the frame at the alignment speed${loop}`, tone: 'warn' };
  if (replay.realigning)
    return { text: 'Held: the arms then move to the new frame at the alignment speed…', tone: 'warn' };
  if (replay.finished) return { text: `Finished: the arms hold its last pose${loop}`, tone: '' };
  if (state === 'TELEOP')
    return replay.paused
      ? { text: `Paused: the arms hold this frame${loop}`, tone: '' }
      : { text: `Playing on the arms at ${replay.speed}×${loop}`, tone: 'good' };
  if (state === 'HOLD') return { text: 'Held: Play moves the arms back to the frame and plays on.', tone: '' };
  if (state === 'SHUTDOWN') return { text: 'Returning: the arms lower to the reference.', tone: 'warn' };
  return { text: 'Stopped: Play powers the arms and plays.', tone: '' };
}

// A live replay's playback position (the loop's view of it): {fraction, text}.
export function replayProgress(replay) {
  if (!replay) return { fraction: 0, text: '' };
  const { time_s: t, duration_s: duration, frame, frames, speed, finished } = replay;
  if (!Number.isFinite(duration) || !Number.isFinite(t))
    return { fraction: 0, text: `${speed}× · reading the episode…` };
  const fraction = duration > 0 ? Math.min(1, Math.max(0, t / duration)) : 1;
  return {
    fraction,
    text:
      `${formatSeconds(t)} / ${formatSeconds(duration)} · frame ${frame + 1} of ${frames} · ` +
      `${speed}×${finished ? ' · finished' : ''}`,
  };
}

// What the operator does next in a live replay, by the lifecycle state; in simulation, with what the cube does.
export function replayNote(state, replay) {
  if (!replay) return '';
  if (replay.cube === 'own') return `${replayStep(state, replay)} ${CUBE_UNKNOWN}`;
  return replayStep(state, replay);
}

const CUBE_UNKNOWN = 'The recording does not say where its cube was, so the arms may miss it.';

function replayStep(state, replay) {
  if (replay.finished)
    return (
      'Finished: the arms hold its last pose. Engage (T) replays it from the start' +
      (replay.cube === 'recorded' ? ', with the cube back where it began; ' : '; ') +
      'Shutdown (X) lowers the arms.'
    );
  if (state === 'TELEOP' && replay.paused) return 'Paused in Replay: the arms hold this frame. Play there plays on.';
  if (state === 'TELEOP') return 'Replaying: the arms follow the recorded commands. Hold (T) pauses.';
  if (state === 'ENGAGING') return "Aligning: the arms move to the episode's pose at the alignment speed first.";
  const started = Number.isFinite(replay.time_s) && replay.time_s > 0;
  if (state === 'HOLD')
    return started
      ? 'Paused. Engage (T) aligns back to where it stopped and continues.'
      : "Engage (T) moves the arms to the episode's first frame at the alignment speed, then replays it.";
  if (state === 'IDLE') return 'Enable (E) holds the arms, then Engage (T) starts the replay.';
  return 'Idle (I), then Enable (E) and Engage (T): the arms align to the first frame, then replay the episode.';
}

// The next animation frame, or a timer when the browser is not drawing the page (covered or minimized windows send
// no animation frames): playback keeps time either way, since the model plays by the wall clock.
export function nextFrame(callback, { raf = globalThis.requestAnimationFrame, timer = globalThis.setTimeout } = {}) {
  let done = false;
  const run = () => {
    if (done) return;
    done = true;
    callback();
  };
  raf?.(run);
  timer(run, 40);
}

export function frameUrl(episodeId, index, role) {
  const [session, name] = episodeId.split('/');
  return `/api/helm/episodes/${encodeURIComponent(session)}/${encodeURIComponent(name)}/frame/${index}/${encodeURIComponent(role)}`;
}

// One camera: shows the latest wanted frame, never queuing more than one load behind the one in flight.
