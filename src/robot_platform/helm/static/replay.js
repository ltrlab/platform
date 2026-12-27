import {
  JOINT_COLORS,
  JOINT_COLORS_DAY,
  PREFETCH_S,
  TIMELINE,
  orderRoles,
  ARM_LOOPS,
  ARM_SPEEDS,
  ROLE_LABEL,
  ROLE_ORDER,
  ReplayModel,
  SPEEDS,
  armsButton,
  armsPlaying,
  armsReplay,
  armsStatus,
  episodeOrigin,
  formatSeconds,
  frameUrl,
  groupEpisodes,
  linkedEpisode,
  nextFrame,
  receiverLabel,
  replayNote,
  replayProgress,
  replayTelemetry,
  reviewCounts,
  sessionDate,
  sessionPlaylist,
  shownBy,
  timelineLook,
  verdictOf,
} from './replay_model.js';
export * from './replay_model.js';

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
