// Replay: recorded episodes played back by their own clock.
//
// ReplayModel is the playhead, with no DOM: frames are shown at their recorded times, so uneven gaps between frames
// replay in real time at any speed. ReplayView renders it (episode list, cameras, scrubber, joint timeline) and
// tells subscribers about every frame it shows, the hook for later layers (3D pose, overlays, annotations).

export const ROLE_ORDER = ['head', 'right_wrist', 'left_wrist']; // Top to bottom in the stacked column, as Teleop.
export const ROLE_LABEL = { head: 'Head', right_wrist: 'Right wrist', left_wrist: 'Left wrist' };
// An episode's cameras in that order, then any others as recorded.
const orderRoles = (roles) =>
  ROLE_ORDER.filter((role) => roles.includes(role)).concat(roles.filter((role) => !ROLE_ORDER.includes(role)));
export const SPEEDS = [0.25, 0.5, 1, 2, 4];
const PREFETCH_S = 1.2;
const JOINT_COLORS = ['#7cc4ff', '#7fdca4', '#f2c380', '#ff8b98', '#c39bff', '#7fe0dc'];
// The same hues, deep enough to read on the white day screen.
const JOINT_COLORS_DAY = ['#1f6fbf', '#1b8a4c', '#a86400', '#c2334a', '#7a4fd0', '#0f8a85'];
// The timeline's chrome, in Helm's type (fonts.css) at 16 px: the dark screen at night, and by day the white one the
// rest of the page has (theme.js sets <html data-theme>).
const TIMELINE = {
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
const timelineLook = (canvas) => {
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
  if (replay.starting && starting[state]) return { text: starting[state], tone: 'warn' };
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
class CameraPanel {
  constructor(role, doc) {
    this.role = role;
    this.figure = doc.createElement('figure');
    this.figure.className = 'replay-camera';
    this.img = doc.createElement('img');
    this.img.alt = `${ROLE_LABEL[role] || role} camera`;
    this.caption = doc.createElement('figcaption');
    this.caption.textContent = ROLE_LABEL[role] || role;
    this.note = doc.createElement('span');
    this.note.className = 'replay-camera-note';
    this.figure.append(this.img, this.caption, this.note);
    this.current = this.wanted = null;
    this.loading = false;
    this.img.onload = () => this.settle(true);
    this.img.onerror = () => this.settle(false);
  }

  settle(ok) {
    this.loading = false;
    this.figure.dataset.state = ok ? 'shown' : 'missing';
    this.note.textContent = ok ? '' : 'Frame unavailable';
    if (this.wanted && this.wanted !== this.current) this.show(this.wanted);
  }

  show(url) {
    this.wanted = url;
    if (this.loading || url === this.current) return;
    this.loading = true;
    this.current = url;
    this.img.src = url;
  }
}

// The Teleop panel's card while an episode drives the arms: its playback position, and its recorded camera frames
// there, to set beside the live cameras. Each camera loads only its latest wanted frame.
export class LiveReplayCard {
  constructor({ elements, doc = document }) {
    this.e = elements;
    this.doc = doc;
    this.episode = null;
    this.panels = new Map();
  }

  render(replay, { state = null, label = null } = {}) {
    const { e } = this;
    e.card.hidden = !replay;
    if (!replay) {
      this.episode = null;
      return;
    }
    if (replay.episode !== this.episode) {
      this.episode = replay.episode;
      this.panels = new Map(ROLE_ORDER.map((role) => [role, new CameraPanel(role, this.doc)]));
      e.frames.replaceChildren(...[...this.panels.values()].map((panel) => panel.figure));
    }
    const { fraction, text } = replayProgress(replay);
    e.title.textContent = label || replay.episode;
    e.time.textContent = text;
    e.fill.style.width = `${(fraction * 100).toFixed(1)}%`;
    e.track?.setAttribute('aria-valuenow', String(Math.round(fraction * 100)));
    if (Number.isInteger(replay.frame)) {
      for (const panel of this.panels.values()) panel.show(frameUrl(replay.episode, replay.frame, panel.role));
    }
    e.note.textContent = replayNote(state, replay);
  }
}

// Joint positions over the whole episode, one lane per arm, one for the grippers and one for the neck; click or drag
// to seek.
class JointTimeline {
  constructor(canvas, onSeek) {
    this.canvas = canvas;
    this.onSeek = onSeek;
    this.series = null;
    this.background = null;
    this.dragging = false;
    this.time = 0;
    globalThis.addEventListener?.('helm-theme', () => {
      this.background = null;
      this.draw(this.time);
    });
    canvas.addEventListener('pointerdown', (event) => {
      if (!this.series) return;
      this.dragging = true;
      canvas.setPointerCapture?.(event.pointerId);
      this.seekTo(event, 'start');
    });
    canvas.addEventListener('pointermove', (event) => {
      if (this.dragging) this.seekTo(event, 'move');
    });
    const end = (event) => {
      if (!this.dragging) return;
      this.dragging = false;
      this.seekTo(event, 'end');
    };
    canvas.addEventListener('pointerup', end);
    canvas.addEventListener('pointercancel', end);
  }

  seekTo(event, phase) {
    const rect = this.canvas.getBoundingClientRect();
    const fraction = Math.min(1, Math.max(0, (event.clientX - rect.left) / Math.max(1, rect.width)));
    this.onSeek(fraction * this.duration, phase);
  }

  get duration() {
    const t = this.series?.t || [];
    return t.length > 1 ? t[t.length - 1] - t[0] : 0;
  }

  setSeries(series, joints) {
    this.series = series;
    this.lanes = [];
    const lane = (label, test) => {
      const columns = joints.map((name, column) => ({ name, column })).filter(({ name }) => test(name));
      if (columns.length) this.lanes.push({ label, columns });
    };
    lane('Left arm', (name) => name.startsWith('left_arm'));
    lane('Right arm', (name) => name.startsWith('right_arm'));
    lane('Grippers', (name) => name.endsWith('_gripper'));
    lane('Neck', (name) => name.startsWith('head_'));
    this.background = null;
  }

  resize() {
    const ratio = globalThis.devicePixelRatio || 1;
    const width = Math.max(1, Math.round(this.canvas.clientWidth * ratio));
    const height = Math.max(1, Math.round(this.canvas.clientHeight * ratio));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
      this.background = null;
    }
  }

  paintBackground() {
    const { width, height } = this.canvas;
    const canvas = this.canvas.ownerDocument.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const g = canvas.getContext('2d');
    const ratio = globalThis.devicePixelRatio || 1,
      look = timelineLook(this.canvas);
    g.fillStyle = look.background;
    g.fillRect(0, 0, width, height);
    const t = this.series?.t || [];
    const qpos = this.series?.qpos || [];
    if (t.length < 2 || !this.lanes.length) return canvas;
    const duration = t[t.length - 1] - t[0];
    const laneHeight = height / this.lanes.length;
    this.lanes.forEach(({ label, columns }, laneIndex) => {
      const top = laneIndex * laneHeight;
      let low = Infinity,
        high = -Infinity;
      for (const row of qpos)
        for (const { column } of columns) {
          low = Math.min(low, row[column]);
          high = Math.max(high, row[column]);
        }
      const middle = (low + high) / 2;
      const span = Math.max(high - low, 0.1) * 1.15; // A still joint draws flat, not magnified noise.
      const y = (value) => top + laneHeight * (0.5 - (value - middle) / span);
      g.strokeStyle = look.lane;
      g.lineWidth = 1;
      g.beginPath();
      g.moveTo(0, top + 0.5);
      g.lineTo(width, top + 0.5);
      g.stroke();
      columns.forEach(({ column }, i) => {
        const colors = look.colors || JOINT_COLORS;
        g.strokeStyle = colors[i % colors.length];
        g.lineWidth = 1.25 * ratio;
        g.beginPath();
        const step = Math.max(1, Math.floor(qpos.length / width));
        for (let k = 0; k < qpos.length; k += step) {
          const x = ((t[k] - t[0]) / duration) * width;
          if (k === 0) g.moveTo(x, y(qpos[k][column]));
          else g.lineTo(x, y(qpos[k][column]));
        }
        g.stroke();
      });
      g.fillStyle = look.label;
      g.font = `${look.fontPx * ratio}px ${look.font}`;
      g.fillText(label, 6 * ratio, top + (look.fontPx + 3) * ratio);
    });
    return canvas;
  }

  draw(time) {
    this.time = time;
    this.resize();
    const g = this.canvas.getContext('2d');
    if (!this.background) this.background = this.paintBackground();
    g.drawImage(this.background, 0, 0);
    const duration = this.duration;
    if (!(duration > 0)) return;
    const x = Math.round((time / duration) * this.canvas.width) + 0.5;
    const look = timelineLook(this.canvas);
    g.strokeStyle = look.playhead;
    g.lineWidth = look.playheadPx * Math.max(1, globalThis.devicePixelRatio || 1);
    g.beginPath();
    g.moveTo(x, 0);
    g.lineTo(x, this.canvas.height);
    g.stroke();
  }
}

export class ReplayView {
  // `elements` holds the page's nodes by role; `request(path)` fetches JSON or throws with the server's message.
  // `onLive(episode, speed, label, {loop, playlist})`: Play on Minerva, the selected episode driving the arms in a new
  // session, one press (helm.js starts it). `onKey(key)` and `onStop()`: Return (X), Disable (H) and Stop session, as
  // in Teleop. While the arms play the episode on screen, this tab's controls are theirs (`linked`).
  constructor({
    elements,
    request,
    now = () => performance.now(),
    frame = nextFrame,
    doc = document,
    onLive = null,
    onKey = null,
    onStop = null,
  }) {
    this.e = elements;
    this.request = request;
    this.onLive = onLive;
    this.onKeyPress = onKey;
    this.onStop = onStop;
    this.arms = null; // The running replay (armsReplay).
    this.followArms = false; // Show whatever the arms play (after Play on Minerva or a switch).
    this.loop = 'off';
    this.sentSeekAt = -Infinity;
    this.heldUntil = -Infinity;
    this.dragging = false;
    this.teleop = this.mode = null;
    this.now = now;
    this.frame = frame;
    this.doc = doc;
    this.model = new ReplayModel();
    this.listing = { episodes: [], busy: null, error: null };
    this.episode = null;
    this.panels = new Map();
    this.prefetched = new Map();
    this.listeners = new Set();
    this.active = false;
    this.ticking = false;
    this.listedAt = -Infinity;
    this.timeline = new JointTimeline(elements.timeline, (t, phase) => this.scrubTime(t, phase));
    for (const speed of SPEEDS) {
      const option = doc.createElement('option');
      option.value = String(speed);
      option.textContent = `${speed}×`;
      elements.speed.append(option);
    }
    elements.speed.value = '1';
    elements.play.onclick = () => this.toggle();
    elements.back.onclick = () => this.step(-1);
    elements.forward.onclick = () => this.step(1);
    elements.refresh.onclick = () => this.refreshList(true);
    elements.speed.onchange = () => {
      const speed = Number(elements.speed.value);
      if (this.linked()) this.control({ action: 'speed', speed: Math.min(speed, 1) });
      else this.model.setSpeed(speed, this.now());
      this.render();
    };
    elements.scrub.oninput = () => {
      this.model.seek(Number(elements.scrub.value), this.now());
      if (this.linked()) {
        this.dragging = true;
        this.seekArms(false);
      }
      this.render();
    };
    elements.scrub.onchange = () => {
      this.dragging = false;
      if (this.linked()) this.seekArms(true);
    };
    // Training review: Keep or Discard each episode; the list shows and filters by it.
    this.filter = 'all';
    this.reviewing = false;
    if (elements.filter)
      elements.filter.onchange = () => {
        this.filter = elements.filter.value;
        this.renderList();
      };
    if (elements.keep) {
      elements.keep.onclick = () => this.review('keep');
      elements.discard.onclick = () => this.review('discard');
      elements.clear.onclick = () => this.review(null);
    }
    if (elements.liveStart) elements.liveStart.onclick = () => this.liveAction();
    if (elements.liveLoop) {
      for (const [value, text] of ARM_LOOPS) {
        const option = doc.createElement('option');
        option.value = value;
        option.textContent = text;
        elements.liveLoop.append(option);
      }
      elements.liveLoop.onchange = () => {
        this.loop = elements.liveLoop.value;
        if (this.arms) this.control(this.loopChange());
        this.renderLive();
      };
    }
    if (elements.liveReturn) elements.liveReturn.onclick = () => this.onKeyPress?.('X');
    if (elements.liveDisable) elements.liveDisable.onclick = () => this.onKeyPress?.('H');
    if (elements.liveStop) elements.liveStop.onclick = () => this.onStop?.();
    doc.addEventListener('keydown', (event) => this.onKey(event));
    globalThis.addEventListener?.('resize', () => this.render());
  }

  // Helm's teleop state: what Play on Minerva would drive, and the replay the arms play now. While the arms play the
  // episode on screen the playhead follows theirs; after Play on Minerva or a switch the screen follows the arms to
  // whatever they play next (a list loop's next episode).
  setTeleop(teleop, mode) {
    this.teleop = teleop;
    this.mode = mode;
    const before = this.arms;
    this.arms = armsReplay(teleop);
    if (!this.arms) this.followArms = false;
    if (this.arms && before?.loop !== this.arms.loop && this.e.liveLoop) this.loop = this.arms.loop;
    if (this.followArms && this.arms && this.arms.episode !== this.episode?.id && this.loadingId !== this.arms.episode)
      this.load(this.arms.episode);
    // Just after a seek the arms' last reported time is the old one: keep the playhead where it was put a moment.
    if (this.linked() && !this.dragging && this.now() >= this.heldUntil && Number.isFinite(this.arms.time_s)) {
      this.model.pause();
      this.model.seekTime(this.arms.time_s, this.now());
      this.render();
    } else if (this.linked() || before) this.render();
    this.renderLive();
  }

  // True while the arms play the episode this tab shows: its controls are then the arms'.
  linked() {
    return !!(this.arms && this.episode && this.arms.episode === this.episode.id);
  }

  // A change to the running replay (TeleopCore.replay_control); its result shows with the next state.
  async control(change) {
    try {
      await this.request('/api/helm/teleop/replay', change);
      if (this.e.liveStatus) this.e.liveStatus.dataset.tone = '';
    } catch (error) {
      if (this.e.liveStatus) {
        this.e.liveStatus.textContent = error.message;
        this.e.liveStatus.dataset.tone = 'bad';
      }
    }
  }

  loopChange() {
    return this.loop === 'list'
      ? {
          action: 'loop',
          loop: 'list',
          playlist: sessionPlaylist(this.listing.episodes, this.arms?.episode || this.episode?.id),
        }
      : { action: 'loop', loop: this.loop, playlist: [] };
  }

  // The arms to the playhead shown: while dragging at most every 150 ms, then where it is let go.
  seekArms(final) {
    const now = this.now();
    if (!final && now - this.sentSeekAt < 150) return;
    this.sentSeekAt = now;
    this.heldUntil = now + 600;
    this.control({ action: 'seek', time_s: this.model.time });
  }

  // ON THE ARMS's main button: Play on Minerva (a new session, one press), or Play this on the arms (a switch).
  liveAction() {
    const entry = this.listing.episodes.find((item) => item.id === this.episode?.id);
    const button = armsButton(this.teleop, this.mode, this.episode, entry);
    if (!button.action || button.reason) return;
    this.followArms = true;
    if (button.action === 'switch') {
      this.control({ action: 'episode', episode: this.episode.id });
      return;
    }
    const speed = Math.min(Number(this.e.speed.value) || 1, 1);
    const loop = this.loop;
    const playlist = loop === 'list' ? sessionPlaylist(this.listing.episodes, this.episode.id) : [];
    this.onLive?.(this.episode.id, speed, this.labelFor(this.episode.id), { loop, playlist });
  }

  renderLive() {
    const { e } = this;
    if (!e.live) return;
    e.live.hidden = !this.episode && !this.arms;
    if (e.live.hidden) return;
    const live = this.teleop?.receiver_choice?.mode === 'live';
    const entry = this.listing.episodes.find((item) => item.id === this.episode?.id);
    const button = armsButton(this.teleop, this.mode, this.episode, entry);
    e.liveReceiver.textContent = receiverLabel(this.teleop, this.mode);
    e.liveReceiver.dataset.live = String(live);
    e.liveStart.hidden = !button.action;
    e.liveStart.disabled = !!button.reason;
    e.liveStart.textContent = button.label;
    if (e.liveLoop) e.liveLoop.value = this.arms ? this.arms.loop : this.loop;
    if (e.liveSession) e.liveSession.hidden = !this.arms;
    if (e.liveNow) {
      const status = armsStatus(this.teleop?.state, this.arms, (id) => this.labelFor(id));
      e.liveNow.textContent = this.arms
        ? `${this.labelFor(this.arms.episode)}${this.linked() ? '' : ' (not the one shown)'} · ${status.text}`
        : '';
      e.liveNow.dataset.tone = status.tone;
    }
    if (e.liveStatus.dataset.tone !== 'bad' || !this.arms) {
      e.liveStatus.textContent = button.reason;
      e.liveStatus.dataset.tone = button.reason ? 'warn' : '';
    }
  }

  // Called with {episode, summary, series, index, time} for every frame shown.
  subscribe(listener) {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  setActive(active) {
    this.active = active;
    if (!active) {
      this.model.pause();
      this.render();
      return;
    }
    if (this.now() - this.listedAt > 10000) this.refreshList();
    this.render();
  }

  async refreshList(explicit = false) {
    this.listedAt = this.now();
    this.e.listStatus.textContent = 'Reading the episode list…';
    try {
      this.listing = await this.request('/api/helm/episodes');
    } catch (error) {
      this.listing = { ...this.listing, error: error.message };
    }
    this.renderList();
    if (explicit && !this.listing.error && !this.listing.busy) this.e.listStatus.textContent = 'Episode list updated.';
  }

  renderList() {
    const { episodes, busy, error } = this.listing;
    const counts = reviewCounts(episodes);
    this.e.listStatus.textContent =
      busy ||
      error ||
      (episodes.length
        ? `${episodes.length} episodes · ${counts.keep} kept · ${counts.discard} discarded · ${counts.unreviewed} to review`
        : 'No recorded episodes yet.');
    this.e.listStatus.dataset.tone = error ? 'bad' : busy ? 'warn' : '';
    this.e.list.replaceChildren();
    // Numbered within the whole session first, so an episode keeps its number under any filter.
    for (const group of groupEpisodes(episodes)) {
      const shown = group.episodes.filter((episode) => shownBy(this.filter, episode));
      if (!shown.length) continue;
      const heading = this.doc.createElement('div');
      heading.className = 'replay-session';
      const when = group.date
        ? group.date.toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })
        : group.session;
      heading.textContent = group.origin ? `${group.origin} · ${when}` : when;
      this.e.list.append(heading);
      for (const episode of shown) {
        const button = this.doc.createElement('button');
        button.type = 'button';
        button.className = 'replay-episode';
        button.dataset.episode = episode.id;
        button.setAttribute('aria-current', String(this.episode?.id === episode.id));
        const title = this.doc.createElement('b');
        title.textContent = `Episode ${episode.number}`;
        const badge = this.doc.createElement('span');
        badge.className = 'replay-badge';
        if (episode.error) {
          badge.textContent = 'unreadable';
          badge.dataset.tone = 'bad';
        } else if (episode.partial || !episode.complete) {
          badge.textContent = 'partial';
          badge.dataset.tone = 'warn';
        } else {
          badge.textContent = 'complete';
        }
        const meta = this.doc.createElement('span');
        meta.className = 'replay-meta';
        meta.textContent = [
          formatSeconds(episode.duration ?? NaN),
          `${episode.frames} frames`,
          `${(episode.size / 1e6).toFixed(0)} MB`,
        ].join(' · ');
        button.append(title, badge, meta);
        const verdict = verdictOf(episode);
        if (verdict) {
          const mark = this.doc.createElement('span');
          mark.className = 'replay-verdict';
          mark.dataset.verdict = verdict;
          mark.textContent = verdict === 'keep' ? 'kept' : 'discarded';
          if (episode.review?.note) mark.title = episode.review.note;
          button.append(mark);
        }
        button.onclick = () => {
          this.followArms = false; // Shown, not played: Play this on the arms plays it.
          this.load(episode.id);
        };
        this.e.list.append(button);
      }
    }
    this.renderReview();
    this.renderLive();
  }

  // The selected episode's training review: its verdict and note, and the Keep, Discard and Clear buttons.
  renderReview() {
    const { e } = this;
    if (!e.review) return;
    e.review.hidden = !this.episode;
    if (!this.episode) return;
    const entry = this.listing.episodes.find((item) => item.id === this.episode.id);
    const verdict = verdictOf(entry);
    const complete = !!this.episode.summary?.complete && !entry?.partial;
    e.verdict.textContent =
      verdict === 'keep' ? 'Kept for training' : verdict === 'discard' ? 'Discarded' : 'Not reviewed';
    e.verdict.dataset.verdict = verdict || '';
    if (this.doc.activeElement !== e.note && !this.reviewing) e.note.value = entry?.review?.note || '';
    e.keep.disabled = this.reviewing || !complete;
    e.keep.title = complete ? 'Use this episode for training' : 'Only a complete episode can be kept for training';
    e.discard.disabled = this.reviewing;
    e.clear.disabled = this.reviewing || !verdict;
  }

  async review(verdict) {
    if (!this.episode || this.reviewing) return;
    const id = this.episode.id;
    this.reviewing = true;
    this.renderReview();
    this.e.reviewStatus.textContent = 'Saving the review…';
    this.e.reviewStatus.dataset.tone = '';
    try {
      const path = `/api/helm/episodes/${id.split('/').map(encodeURIComponent).join('/')}/review`;
      const { review } = await this.request(path, { verdict, note: this.e.note.value.trim() });
      const entry = this.listing.episodes.find((item) => item.id === id);
      if (entry) entry.review = review;
      this.e.reviewStatus.textContent =
        verdict === 'keep'
          ? 'Kept for training.'
          : verdict === 'discard'
            ? 'Discarded: not used for training.'
            : 'Review cleared.';
    } catch (error) {
      this.e.reviewStatus.textContent = error.message;
      this.e.reviewStatus.dataset.tone = 'bad';
    } finally {
      this.reviewing = false;
      this.renderList();
    }
  }

  async load(id) {
    this.model.pause();
    this.loadingId = id;
    this.e.status.textContent = 'Loading the episode…';
    this.e.status.dataset.tone = '';
    let data;
    try {
      data = await this.request(`/api/helm/episodes/${id.split('/').map(encodeURIComponent).join('/')}`);
    } catch (error) {
      this.e.status.textContent = error.message;
      this.e.status.dataset.tone = 'bad';
      return;
    } finally {
      if (this.loadingId === id) this.loadingId = null;
    }
    this.episode = { id, ...data };
    if (this.e.reviewStatus) this.e.reviewStatus.textContent = '';
    this.model.load(data.series.t);
    this.prefetched.clear();
    this.panels = new Map(orderRoles(data.summary.roles).map((role) => [role, new CameraPanel(role, this.doc)]));
    this.e.cameras.replaceChildren(...[...this.panels.values()].map((panel) => panel.figure));
    this.e.scrub.max = String(this.model.last);
    this.timeline.setSeries(data.series, data.summary.joints || []);
    this.e.status.textContent = '';
    this.renderList();
    this.renderDetails();
    this.render();
  }

  renderDetails() {
    const summary = this.episode?.summary;
    if (!summary) {
      this.e.details.replaceChildren();
      return;
    }
    const rows = [
      ['Duration', formatSeconds(summary.duration)],
      ['Frames', `${summary.frames} at ${summary.rate_hz ? summary.rate_hz.toFixed(1) : '—'} Hz`],
      [
        'Cameras',
        orderRoles(summary.roles)
          .map((role) => ROLE_LABEL[role] || role)
          .join(', '),
      ],
      ['File', summary.complete ? 'complete' : 'partial: recording did not finish'],
      ['Recorded', summary.collected_at ? new Date(summary.collected_at).toLocaleString() : '—'],
      ['Task', summary.language_instruction || 'not described'],
    ];
    const list = this.doc.createElement('dl');
    for (const [label, value] of rows) {
      const term = this.doc.createElement('dt');
      term.textContent = label;
      const detail = this.doc.createElement('dd');
      detail.textContent = value;
      list.append(term, detail);
    }
    this.e.details.replaceChildren(list);
  }

  toggle() {
    if (!this.episode) return;
    if (this.linked()) {
      this.control({ action: armsPlaying(this.teleop?.state, this.arms) ? 'pause' : 'play' });
      return;
    }
    this.model.toggle(this.now());
    this.render();
  }

  step(frames) {
    if (!this.episode) return;
    this.model.step(frames);
    if (this.linked()) this.seekArms(true);
    this.render();
  }

  // The timeline dragged: on screen at once; on the arms they pause, hold, then align to it at the alignment speed.
  scrubTime(t, phase) {
    if (!this.episode) return;
    if (this.linked()) {
      this.dragging = phase !== 'end';
      this.model.seekTime(t, this.now());
      this.seekArms(phase === 'end');
      this.render();
      return;
    }
    if (phase === 'start') {
      this.resumeAfterScrub = this.model.playing;
      this.model.pause();
    }
    this.model.seekTime(t, this.now());
    if (phase === 'end' && this.resumeAfterScrub) this.model.play(this.now());
    this.render();
  }

  onKey(event) {
    if (!this.active || !this.episode || event.ctrlKey || event.metaKey || event.altKey) return;
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(event.target?.tagName)) return;
    if (event.key === ' ' && event.target?.tagName === 'BUTTON') return; // The focused button's own click.
    const second = Math.max(1, Math.round(this.model.length / Math.max(this.model.duration, 1e-9)));
    const actions = {
      ' ': () => this.toggle(),
      ArrowLeft: () => this.step(event.shiftKey ? -second : -1),
      ArrowRight: () => this.step(event.shiftKey ? second : 1),
      Home: () => {
        this.model.seek(0, this.now());
        if (this.linked()) this.seekArms(true);
        this.render();
      },
      End: () => {
        this.model.seek(this.model.last, this.now());
        if (this.linked()) this.seekArms(true);
        this.render();
      },
    };
    const action = actions[event.key];
    if (!action) return;
    event.preventDefault();
    action();
  }

  render() {
    const { model, e } = this;
    const loaded = !!this.episode;
    const linked = this.linked();
    for (const control of [e.play, e.back, e.forward, e.scrub, e.speed]) control.disabled = !loaded;
    const playing = linked ? armsPlaying(this.teleop?.state, this.arms) : model.playing;
    e.play.textContent = playing ? 'Pause' : model.atEnd && loaded && !linked ? 'Replay' : 'Play';
    e.play.setAttribute('aria-pressed', String(playing));
    e.play.title = linked ? 'Play or pause the arms (Space)' : 'Play or pause (Space)';
    e.stage?.setAttribute('data-arms', String(linked));
    for (const option of e.speed.options) option.disabled = linked && Number(option.value) > 1;
    if (linked && Number.isFinite(this.arms.speed) && Number(e.speed.value) !== this.arms.speed) {
      if (![...e.speed.options].some((option) => Number(option.value) === this.arms.speed)) {
        const option = this.doc.createElement('option');
        option.value = String(this.arms.speed);
        option.textContent = `${this.arms.speed}×`;
        e.speed.append(option);
      }
      e.speed.value = String(this.arms.speed);
    }
    e.title.textContent = loaded ? `${this.episodeLabel()} · ${this.episode.id.split('/')[1]}` : 'No episode selected';
    if (linked && e.status.dataset.tone !== 'bad') {
      const live = this.teleop?.receiver_choice?.mode === 'live';
      e.status.textContent = `${live ? 'ON THE ARMS · LIVE' : 'ON THE ARMS'} · ${armsStatus(this.teleop?.state, this.arms).text}`;
    } else if (!linked && e.status.textContent.startsWith('ON THE ARMS')) e.status.textContent = '';
    if (!loaded) {
      e.time.textContent = '—';
      return;
    }
    e.scrub.value = String(model.index);
    e.time.textContent = `${formatSeconds(model.time)} / ${formatSeconds(model.duration)} · frame ${model.index + 1} of ${model.length}`;
    for (const panel of this.panels.values()) panel.show(frameUrl(this.episode.id, model.index, panel.role));
    if (this.active) this.timeline.draw(model.time);
    if (model.playing) this.prefetch();
    const view = {
      episode: this.episode.id,
      summary: this.episode.summary,
      series: this.episode.series,
      index: model.index,
      time: model.time,
      mapping: this.episode.model_mapping || null,
    };
    for (const listener of this.listeners) listener(view);
    if (model.playing && !this.ticking) {
      this.ticking = true;
      this.frame(() => this.advance());
    }
  }

  advance() {
    this.ticking = false;
    if (!this.active) return;
    if (this.model.tick(this.now())) this.render();
    else if (this.model.playing) {
      this.ticking = true;
      this.frame(() => this.advance());
    }
  }

  // Ask for the next stretch of frames before the playhead needs them (complete episodes are browser-cached).
  prefetch() {
    if (!this.episode?.summary?.complete) return;
    const { model } = this;
    const until = model.indexAt(model.time + PREFETCH_S * model.speed);
    const keep = new Set();
    for (let index = model.index + 1; index <= until; index++) {
      for (const role of this.panels.keys()) {
        const url = frameUrl(this.episode.id, index, role);
        keep.add(url);
        if (!this.prefetched.has(url)) {
          const image = new Image();
          image.src = url;
          this.prefetched.set(url, image);
        }
      }
    }
    for (const url of this.prefetched.keys()) if (!keep.has(url)) this.prefetched.delete(url);
  }

  episodeLabel() {
    for (const group of groupEpisodes(this.listing.episodes)) {
      const match = group.episodes.find((episode) => episode.id === this.episode?.id);
      if (match) return `Episode ${match.number}`;
    }
    return 'Episode';
  }

  // 'Episode 3 · <its session's date>' for a listed episode; its id when the list does not have it.
  labelFor(id) {
    for (const group of groupEpisodes(this.listing.episodes)) {
      const match = group.episodes.find((episode) => episode.id === id);
      if (match)
        return `Episode ${match.number}${
          group.date ? ` · ${group.date.toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })}` : ''
        }`;
    }
    const [session, name = ''] = String(id).split('/');
    const date = sessionDate(session);
    return date ? `${date.toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })} · ${name.slice(-8)}` : id;
  }
}
