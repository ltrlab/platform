import assert from 'node:assert/strict';
import {
  ReplayModel,
  episodeOrigin,
  formatSeconds,
  groupEpisodes,
  linkedEpisode,
  replayTelemetry,
  reviewCounts,
  sessionDate,
  shownBy,
  SPEEDS,
  verdictOf,
} from '../../src/robot_platform/helm/static/replay.js';

// Uneven gaps, as recording waits for a new frame from every camera: playback must follow the recorded times.
const times = [0, 0.05, 0.16, 0.2, 0.3];
const model = new ReplayModel();
model.load(times);
assert.equal(model.length, 5);
assert.equal(model.duration, 0.3);
for (const [t, index] of [
  [-1, 0],
  [0, 0],
  [0.049, 0],
  [0.05, 1],
  [0.1, 1],
  [0.16, 2],
  [0.25, 3],
  [0.3, 4],
  [9, 4],
]) {
  assert.equal(model.indexAt(t), index, `indexAt(${t})`);
}

// Real time at speed 1, then twice as fast from the moment the speed changes.
assert.equal(model.play(1000), true);
assert.equal(model.tick(1000 + 100), true);
assert.equal(model.index, 1);
assert.equal(model.tick(1000 + 120), false); // Still frame 1: nothing new to show.
assert.equal(model.tick(1000 + 160), true);
assert.equal(model.index, 2);
model.setSpeed(2, 1160);
model.tick(1160 + 50); // .16 s + 2 x 50 ms = .26 s
assert.equal(model.index, 3);
assert.equal(model.tick(1160 + 1000), true); // Past the end: the last frame, and playback stops.
assert.equal(model.index, 4);
assert.equal(model.playing, false);
assert.equal(model.atEnd, true);

// Play at the end starts over; seeking while playing restarts the clock there.
model.setSpeed(1, 0);
model.play(5000);
assert.equal(model.index, 0);
model.seek(3, 5010);
model.tick(5010 + 50); // .2 s + 50 ms = .25 s
assert.equal(model.index, 3);

// Stepping pauses and clamps; seeks clamp and tolerate junk.
model.step(1);
assert.equal(model.playing, false);
assert.equal(model.index, 4);
model.step(1);
assert.equal(model.index, 4);
for (const [target, index] of [
  [-5, 0],
  [99, 4],
  [NaN, 0],
  ['2', 2],
  [1.6, 2],
])
  assert.equal(model.seek(target, 0), index);
assert.equal(model.seekTime(0.17, 0), 2);
assert.equal(model.time, 0.16);

// Toggle, invalid speeds, and an empty or one-frame episode.
assert.equal(model.toggle(0), true);
assert.equal(model.toggle(0), false);
assert.throws(() => model.setSpeed(0, 0), RangeError);
assert.throws(() => model.setSpeed(-1, 0), RangeError);
assert.throws(() => model.setSpeed(Infinity, 0), RangeError);
const empty = new ReplayModel();
assert.equal(empty.play(0), false);
assert.equal(empty.tick(1000), false);
assert.equal(empty.time, 0);
assert.equal(empty.duration, 0);
empty.load([3]);
assert.equal(empty.play(0), false);
assert.deepEqual(SPEEDS, [0.1, 0.25, 0.5, 0.75, 1, 2, 4]);

// Labels.
assert.equal(formatSeconds(4.25), '4.3 s');
assert.equal(formatSeconds(64.45), '1:04.5');
assert.equal(formatSeconds(NaN), '—');
assert.equal(sessionDate('live-20261021T004507Z').toISOString(), '2026-10-21T00:45:07.000Z');
assert.equal(sessionDate('tune-20261021T004507Z'), null);
// Helm's simulation (sim-<UTC>), a bare UTC folder, and a generated run's own folder name.
assert.equal(sessionDate('sim-20261208T201500Z').toISOString(), '2026-12-08T20:15:00.000Z');
assert.equal(sessionDate('20261208T201500Z').toISOString(), '2026-12-08T20:15:00.000Z');
assert.equal(sessionDate('bench-120'), null);
assert.equal(episodeOrigin({ data_source: 'real' }), '');
assert.equal(episodeOrigin({ data_source: 'simulation' }), 'Simulated in Helm');
assert.equal(episodeOrigin({ data_source: 'simulation', collection_mode: 'scripted_demonstrator' }), 'Generated');
assert.deepEqual(
  groupEpisodes([
    { id: 'bench-120/a', session: 'bench-120', modified: 1, data_source: 'simulation', collection_mode: 'x' },
    { id: 'sim-20261208T201500Z/b', session: 'sim-20261208T201500Z', modified: 2, data_source: 'simulation' },
  ]).map((group) => [group.session, group.origin]),
  [
    ['sim-20261208T201500Z', 'Simulated in Helm'],
    ['bench-120', 'Generated'],
  ],
);

// Sessions newest first; episodes numbered in recording order, listed newest first.
const groups = groupEpisodes([
  { id: 'live-20261020T235949Z/a', session: 'live-20261020T235949Z', modified: 5 },
  { id: 'live-20261021T004507Z/b', session: 'live-20261021T004507Z', modified: 30 },
  { id: 'live-20261021T004507Z/c', session: 'live-20261021T004507Z', modified: 10 },
  { id: 'live-20261021T004507Z/d', session: 'live-20261021T004507Z', modified: 20 },
]);
assert.deepEqual(
  groups.map((group) => group.session),
  ['live-20261021T004507Z', 'live-20261020T235949Z'],
);
assert.deepEqual(
  groups[0].episodes.map((episode) => [episode.id.slice(-1), episode.number]),
  [
    ['b', 3],
    ['d', 2],
    ['c', 1],
  ],
);
assert.deepEqual(groupEpisodes(undefined), []);
console.log('replay model checks passed');

// Training review: each episode's verdict, the counts and the list filter.
const reviewed = [
  { id: 'a', review: { verdict: 'keep', note: 'clean' } },
  { id: 'b', review: { verdict: 'discard' } },
  { id: 'c', review: { verdict: null } }, // Cleared: back to review.
  { id: 'd' },
  { id: 'e', review: { verdict: 'maybe' } }, // Not a verdict this page knows: still to review.
];
assert.deepEqual(reviewed.map(verdictOf), ['keep', 'discard', null, null, null]);
assert.deepEqual(reviewCounts(reviewed), { keep: 1, discard: 1, unreviewed: 3 });
assert.deepEqual(reviewCounts([]), { keep: 0, discard: 0, unreviewed: 0 });
const ids = (filter) => reviewed.filter((episode) => shownBy(filter, episode)).map((episode) => episode.id);
assert.deepEqual(ids('all'), ['a', 'b', 'c', 'd', 'e']);
assert.deepEqual(ids(undefined), ['a', 'b', 'c', 'd', 'e']);
assert.deepEqual(ids('keep'), ['a']);
assert.deepEqual(ids('discard'), ['b']);
assert.deepEqual(ids('unreviewed'), ['c', 'd', 'e']);
console.log('replay review checks passed');

// Replay on Minerva: what it would drive, its playback position and the next step, and Teleop's card.
const live = await import('../../src/robot_platform/helm/static/replay.js');
assert.equal(live.receiverLabel(null), 'No teleop profile');
assert.equal(
  live.receiverLabel({ receiver_choice: { mode: 'live', arm: 'both' }, target: 'jetson' }),
  'LIVE · both arms · motors move',
);
assert.equal(live.receiverLabel({ receiver_choice: { mode: 'live', arm: 'left' } }), 'LIVE · left arm · motors move');
assert.equal(
  live.receiverLabel({ receiver_choice: { mode: 'virtual' }, target: 'jetson' }, 'robot'),
  "Virtual receiver · loop on Minerva's Jetson · no motors move",
);
assert.equal(
  live.receiverLabel({ target: 'pc' }, 'simulation'),
  'Simulated Minerva · loop on this PC · no motors move',
);

const playing = { episode: 's/e', time_s: 1.5, duration_s: 6, frame: 22, frames: 91, speed: 0.5, finished: false };
assert.deepEqual(live.replayProgress(playing), { fraction: 0.25, text: '1.5 s / 6.0 s · frame 23 of 91 · 0.5×' });
assert.equal(
  live.replayProgress({ ...playing, time_s: 6, frame: 90, finished: true }).text,
  '6.0 s / 6.0 s · frame 91 of 91 · 0.5× · finished',
);
assert.deepEqual(live.replayProgress({ episode: 's/e', speed: 1, time_s: null, duration_s: null }), {
  fraction: 0,
  text: '1× · reading the episode…',
}); // Starting: the loop has not read it yet.
assert.deepEqual(live.replayProgress(null), { fraction: 0, text: '' });

assert.match(live.replayNote('DISABLED', { ...playing, time_s: 0 }), /^Idle \(I\)/);
assert.match(live.replayNote('IDLE', playing), /^Enable \(E\)/);
assert.match(live.replayNote('HOLD', { ...playing, time_s: 0 }), /first frame at the alignment speed/);
assert.match(live.replayNote('HOLD', playing), /^Paused/);
assert.match(live.replayNote('ENGAGING', playing), /^Aligning/);
assert.match(live.replayNote('TELEOP', playing), /^Replaying/);
assert.match(live.replayNote('HOLD', { ...playing, finished: true }), /^Finished: .*from the start/);
assert.equal(live.replayNote('TELEOP', null), '');
// In simulation: the cube starts where the recording had it, or the page says it cannot know.
assert.match(live.replayNote('HOLD', { ...playing, finished: true, cube: 'recorded' }), /the cube back where it began/);
assert.doesNotMatch(live.replayNote('TELEOP', { ...playing, cube: 'recorded' }), /cube/);
assert.match(live.replayNote('IDLE', { ...playing, cube: 'own' }), /^Enable \(E\).*may miss it\.$/);
assert.doesNotMatch(live.replayNote('HOLD', { ...playing, cube: null }), /cube/);

// Teleop's card: one recorded frame per camera at the playback frame, each camera loading only its latest.
const node = (tag) => ({
  tag,
  children: [],
  dataset: {},
  style: {},
  attributes: {},
  hidden: false,
  textContent: '',
  append(...children) {
    this.children.push(...children);
  },
  replaceChildren(...children) {
    this.children = children;
  },
  setAttribute(name, value) {
    this.attributes[name] = value;
  },
});
const doc = { createElement: node };
const elements = Object.fromEntries(
  ['card', 'title', 'time', 'track', 'fill', 'frames', 'note'].map((key) => [key, node('div')]),
);
const card = new live.LiveReplayCard({ elements, doc });
card.render(null);
assert.equal(elements.card.hidden, true);
card.render(playing, { state: 'TELEOP', label: 'Episode 3 · Oct 21' });
assert.equal(elements.card.hidden, false);
assert.equal(elements.title.textContent, 'Episode 3 · Oct 21');
assert.equal(elements.fill.style.width, '25.0%');
assert.equal(elements.track.attributes['aria-valuenow'], '25');
assert.match(elements.note.textContent, /^Replaying/);
const images = () => elements.frames.children.map((figure) => figure.children[0]);
assert.deepEqual(
  images().map((img) => img.src),
  ['head', 'right_wrist', 'left_wrist'].map((role) => live.frameUrl('s/e', 22, role)),
);
card.render({ ...playing, frame: 23, time_s: 1.55 }, { state: 'TELEOP' });
assert.equal(images()[0].src, live.frameUrl('s/e', 22, 'head')); // Still loading frame 22: 23 waits.
images()[0].onload();
assert.equal(images()[0].src, live.frameUrl('s/e', 23, 'head'));
assert.equal(elements.title.textContent, 's/e'); // No label: the episode's id.
card.render({ ...playing, episode: 's/other', frame: 0 });
assert.equal(images()[0].src, live.frameUrl('s/other', 0, 'head')); // Another episode: fresh cameras.
// The model at a replayed frame: recorded positions through the stopped reader's mapping, as the viewer's telemetry.
const mapping = {
  left_arm_j1: { joint: 'left_arm_j1', scale: 1, offset: 0, unit: 'rad' },
  right_arm_j1: { joint: 'right_arm_j1', scale: -1, offset: 0.1, unit: 'rad' },
  left_gripper: { joint: 'left_gripper_finger_a_slide', scale: 0.00921, offset: -0.03, unit: 'm' },
};
const view = {
  episode: 's/e',
  index: 1,
  mapping,
  summary: { joints: ['left_arm_j1', 'right_arm_j1', 'left_gripper', 'extra'] },
  series: {
    qpos: [
      [0, 0, 0, 0],
      [0.5, 0.25, 2, 9],
    ],
  },
};
const pose = replayTelemetry(view, { model: 'minerva', urdf_sha256: 'abc' }, 7);
assert.deepEqual(
  [pose.model, pose.urdf_sha256, pose.stream_id, pose.sequence, pose.stale],
  ['minerva', 'abc', 'replay:s/e', 7, false],
);
assert.deepEqual(
  pose.rows.map((row) => [row.motor, row.joint, row.position_unit, row.source]),
  [
    ['left_arm_j1', 'left_arm_j1', 'rad', 'replay'],
    ['right_arm_j1', 'right_arm_j1', 'rad', 'replay'],
    ['left_gripper', 'left_gripper_finger_a_slide', 'm', 'replay'],
  ],
); // Unmapped columns are left out.
assert.ok(
  Math.abs(pose.rows[1].position - (-0.25 + 0.1)) < 1e-12 &&
    Math.abs(pose.rows[2].position - (2 * 0.00921 - 0.03)) < 1e-12,
);
assert.equal(replayTelemetry({ ...view, mapping: null }, { model: 'minerva', urdf_sha256: 'abc' }, 8), null);
assert.equal(replayTelemetry(view, null, 9), null); // No live model identity: nothing to pose.
console.log('live replay checks passed');

// A link to one recording, as The Kitchen's Policies page gives it: its session and name, and nothing else.
const id = `task_episode_${'0af'.repeat(10)}12`;
assert.equal(linkedEpisode(`#replay=20261211T043913Z-w0/${id}`), `20261211T043913Z-w0/${id}`);
assert.equal(linkedEpisode(`#replay=live-20261210T120000Z%2F${id}`), `live-20261210T120000Z/${id}`);
for (const hash of ['', '#', '#teleop', '#replay=', `#replay=../${id}`, `#replay=a/b/${id}`, '#replay=a/episode', null])
  assert.equal(linkedEpisode(hash), null);

// Replay's controls on the arms (2026-12-20): one press plays, and while the arms play the episode on screen, the
// controls under the cameras are theirs.
const arms = {
  episode: 's/e',
  time_s: 1,
  duration_s: 2,
  frame: 2,
  frames: 5,
  speed: 0.5,
  paused: false,
  finished: false,
  loop: 'off',
  playlist: [],
  loops: 0,
  loading: null,
  error: null,
  starting: false,
  realigning: false,
  blocked: null,
};
assert.equal(live.armsReplay({ phase: 'stopped', replay: arms }), null);
assert.equal(live.armsReplay({ phase: 'running', replay: null }), null);
assert.equal(live.armsReplay({ phase: 'running', replay: arms }), arms);
assert.equal(live.armsPlaying('TELEOP', arms), true);
assert.equal(live.armsPlaying('TELEOP', { ...arms, paused: true }), false);
assert.equal(live.armsPlaying('HOLD', arms), false);
assert.equal(live.armsPlaying('DISABLED', { ...arms, starting: true }), true); // One press under way: Pause stops it.
assert.equal(live.armsPlaying('TELEOP', { ...arms, finished: true }), false);
assert.deepEqual(live.ARM_SPEEDS, [0.1, 0.25, 0.5, 0.75, 1]);

const status = (state, replay) => live.armsStatus(state, replay, (id) => `<${id}>`);
assert.deepEqual(status('TELEOP', arms), { text: 'Playing on the arms at 0.5×', tone: 'good' });
assert.match(status('TELEOP', { ...arms, paused: true }).text, /^Paused: the arms hold this frame/);
assert.match(status('DISABLED', { ...arms, starting: true }).text, /powering the motors \(Idle\)/);
assert.match(status('IDLE', { ...arms, starting: true }).text, /holding the arms \(Enable\)/);
assert.match(status('HOLD', { ...arms, starting: true }).text, /alignment speed \(Engage\)/);
assert.match(status(null, { ...arms, starting: true }).text, /^Starting the session/); // Still opening.
assert.match(status('ENGAGING', arms).text, /^Aligning/);
assert.match(status('HOLD', { ...arms, realigning: true }).text, /new frame at the alignment speed/);
assert.deepEqual(status('TELEOP', { ...arms, loading: 's/f' }), {
  text: 'Reading <s/f>: the arms go on as they are.',
  tone: 'warn',
});
assert.equal(status('TELEOP', { ...arms, blocked: 'Held after a fault' }).tone, 'bad');
assert.match(status('TELEOP', { ...arms, loop: 'episode', loops: 2 }).text, /looping, 2 done$/);
assert.match(
  status('TELEOP', { ...arms, loop: 'list', playlist: ['a', 'b', 'c'], loops: 0 }).text,
  /3 episodes, round 1$/,
);
assert.deepEqual(status('TELEOP', null), { text: '', tone: '' });

const listed = [
  { id: 's/e2', session: 's', complete: true, modified: 2 },
  { id: 's/e1', session: 's', complete: true, modified: 1 },
  { id: 's/p', session: 's', complete: false, partial: true, modified: 3 },
  { id: 't/x', session: 't', complete: true, modified: 4 },
];
assert.deepEqual(live.sessionPlaylist(listed, 's/e2'), ['s/e1', 's/e2']); // Recorded order; partial ones left out.
assert.deepEqual(live.sessionPlaylist(listed, 'u/z'), ['u/z']);

const shown = { id: 's/e', summary: { complete: true } };
const liveTeleop = { phase: 'stopped', receiver_choice: { mode: 'live', arm: 'both' } };
assert.deepEqual(live.armsButton(liveTeleop, 'robot', shown, {}), {
  action: 'start',
  label: 'Play LIVE on Minerva',
  reason: '',
});
assert.equal(live.armsButton({ phase: 'stopped' }, 'simulation', shown, {}).label, 'Play on simulated Minerva');
assert.match(live.armsButton(liveTeleop, 'robot', { id: 's/e', summary: {} }, {}).reason, /complete episode/);
assert.match(live.armsButton({ phase: 'running', replay: null }, 'robot', shown, {}).reason, /Stop the teleop/);
assert.equal(live.armsButton({ phase: 'running', replay: arms }, 'robot', shown, {}).action, null); // Playing it.
assert.deepEqual(live.armsButton({ phase: 'running', replay: arms }, 'robot', { ...shown, id: 's/f' }, {}), {
  action: 'switch',
  label: 'Play this on the arms',
  reason: '',
});
assert.match(
  live.armsButton({ phase: 'running', replay: { ...arms, loading: 's/g' } }, 'robot', { ...shown, id: 's/f' }, {})
    .reason,
  /Still reading/,
);

// The view itself, on a fake page: the transport is the arms' while they play the episode shown.
{
  const fake = (tag) => {
    const el = node(tag);
    el.listeners = {};
    el.addEventListener = (name, fn) => (el.listeners[name] = fn);
    el.removeAttribute = (name) => delete el.attributes[name];
    Object.defineProperty(el, 'options', { get: () => el.children });
    return el;
  };
  const page = { createElement: fake, addEventListener() {}, activeElement: null };
  globalThis.Image ??= class {}; // The screen's own playback prefetches frames.
  const names = [
    'list',
    'listStatus',
    'refresh',
    'details',
    'title',
    'status',
    'cameras',
    'play',
    'back',
    'forward',
    'scrub',
    'time',
    'speed',
    'timeline',
    'live',
    'liveReceiver',
    'liveStart',
    'liveLoop',
    'liveNow',
    'liveSession',
    'liveReturn',
    'liveDisable',
    'liveStop',
    'liveStatus',
    'stage',
  ];
  const el = Object.fromEntries(names.map((name) => [name, fake('div')]));
  const sent = [];
  const started = [];
  const keys = [];
  const request = async (path, body) => {
    if (body !== undefined) {
      sent.push([path, body]);
      return {};
    }
    return { series: { t: [10, 10.5, 11, 11.5, 12] }, summary: { complete: true, roles: ['head'], joints: [] } };
  };
  let clock = 1000;
  const replayView = new live.ReplayView({
    elements: el,
    request,
    now: () => clock,
    frame: () => {},
    doc: page,
    onLive: (...args) => started.push(args),
    onKey: (key) => keys.push(key),
    onStop: () => keys.push('stop'),
  });
  replayView.timeline = { setSeries() {}, draw() {} };
  replayView.listing = {
    episodes: [
      { id: 's/e', session: 's', complete: true, modified: 1, frames: 5, size: 1, duration: 2 },
      { id: 's/f', session: 's', complete: true, modified: 2, frames: 5, size: 1, duration: 2 },
    ],
  };
  await replayView.load('s/e');
  // No session yet: one press starts one, at the speed shown (never above 1x on the arms) and the loop chosen.
  replayView.setTeleop(liveTeleop, 'robot');
  assert.equal(el.liveStart.textContent, 'Play LIVE on Minerva');
  assert.equal(el.liveSession.hidden, true);
  el.speed.value = '2';
  el.liveLoop.value = 'list';
  el.liveLoop.onchange();
  el.liveStart.onclick();
  assert.deepEqual(started[0].slice(0, 2), ['s/e', 1]);
  assert.deepEqual(started[0][3], { loop: 'list', playlist: ['s/e', 's/f'] });
  // The arms play it: the playhead follows theirs, and the controls are theirs.
  replayView.setTeleop({ ...liveTeleop, phase: 'running', state: 'TELEOP', replay: arms }, 'robot');
  assert.equal(replayView.linked(), true);
  assert.equal(replayView.model.time, 1);
  assert.equal(el.play.textContent, 'Pause');
  assert.equal(el.liveStart.hidden, true);
  assert.equal(el.liveSession.hidden, false);
  assert.match(el.liveNow.textContent, /Playing on the arms at 0.5×$/);
  assert.equal(el.stage.attributes['data-arms'], 'true'); // The controls outlined: they are the arms'.
  assert.equal(el.speed.options.find((option) => option.value === '2').disabled, true); // Faster than recorded.
  replayView.toggle();
  assert.deepEqual(sent.at(-1), ['/api/helm/teleop/replay', { action: 'pause' }]);
  el.speed.value = '0.25';
  el.speed.onchange();
  assert.deepEqual(sent.at(-1)[1], { action: 'speed', speed: 0.25 });
  replayView.scrubTime(1.5, 'start');
  replayView.scrubTime(1.5, 'end');
  assert.deepEqual(sent.at(-1)[1], { action: 'seek', time_s: 1.5 });
  replayView.setTeleop({ ...liveTeleop, phase: 'running', state: 'HOLD', replay: { ...arms, time_s: 1 } }, 'robot');
  assert.equal(replayView.model.time, 1.5); // Just after the seek the arms' old time does not pull the playhead back.
  clock += 1000;
  replayView.setTeleop(
    { ...liveTeleop, phase: 'running', state: 'TELEOP', replay: { ...arms, time_s: 1.5, paused: true } },
    'robot',
  );
  assert.equal(el.play.textContent, 'Play');
  replayView.toggle();
  assert.deepEqual(sent.at(-1)[1], { action: 'play' });
  el.liveReturn.onclick();
  el.liveDisable.onclick();
  el.liveStop.onclick();
  assert.deepEqual(keys, ['X', 'H', 'stop']);
  // Another episode shown: its own playback on screen, and one press plays it on the arms instead.
  await replayView.load('s/f');
  assert.equal(replayView.linked(), false);
  assert.equal(el.liveStart.hidden, false);
  assert.equal(el.liveStart.textContent, 'Play this on the arms');
  const before = sent.length;
  replayView.toggle(); // The screen's own playback: nothing sent.
  assert.equal(sent.length, before);
  el.liveStart.onclick();
  assert.deepEqual(sent.at(-1)[1], { action: 'episode', episode: 's/f' });
}
console.log('replay transport checks passed');
