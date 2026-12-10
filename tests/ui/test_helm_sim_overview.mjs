import assert from 'node:assert/strict';
import {
  DEFAULT_VIEW,
  SimOverview,
  clampView,
  orbit,
  zoom,
} from '../../src/robot_platform/helm/static/sim_overview.js';

// Views are held to what the renderer draws (simulation.live_cameras.view_request).
const far = { azimuth: -30, elevation: -120, distance: 10 },
  near = { azimuth: 725, elevation: 120, distance: 0.1 };
assert.deepEqual(clampView(far), { azimuth: 330, elevation: -89, distance: 6 });
assert.deepEqual(clampView(near), { azimuth: 5, elevation: 89, distance: 0.3 });
assert.deepEqual(orbit(DEFAULT_VIEW, 10, -20), { azimuth: 86, elevation: -14, distance: 1.8 });
assert.ok(Math.abs(zoom(DEFAULT_VIEW, 1).distance - 1.98) < 1e-12);

const target = () => {
  const handlers = {};
  return { handlers, addEventListener: (name, handler) => (handlers[name] = handler) };
};
const canvas = Object.assign(target(), {
  width: 0,
  height: 0,
  drawn: 0,
  setPointerCapture() {},
  getContext: () => ({ drawImage: () => canvas.drawn++ }),
});
const status = { textContent: '' };
const reset = target();
let clock = 0;
const posts = [],
  cameras = [],
  timers = [];
const overview = new SimOverview({
  canvas,
  status,
  reset,
  post: (view) => {
    posts.push(view);
    return Promise.resolve();
  },
  camera: (options) => {
    const camera = {
      options,
      started: false,
      stopped: false,
      stats: { fresh: false, fps: 0, message: 'waiting for a frame' },
      start() {
        this.started = true;
      },
      stop() {
        this.stopped = true;
      },
    };
    cameras.push(camera);
    return camera;
  },
  now: () => clock,
  every: (callback, ms) => timers.push({ callback, ms, active: true }) - 1,
  cancel: (timer) => (timers[timer].active = false),
});
const sim = { mode: 'simulation', action_token: 'token' };

// Not shown, or a robot's Helm: no stream, no request.
overview.update({ mode: 'robot', action_token: 'token' }, true);
overview.update(sim, false);
assert.deepEqual([cameras.length, posts.length], [0, 0]);

// Shown: the overview stream (asked for by name), a request at once and one every second.
overview.update(sim, true);
assert.equal(cameras.length, 1);
assert.equal(cameras[0].options.role, 'overview');
assert.equal(cameras[0].options.token(), 'token');
assert.equal(cameras[0].started, true);
assert.deepEqual(posts, [DEFAULT_VIEW]);
assert.equal(timers[0].ms, 1000);
assert.equal(status.textContent, 'Overview: waiting for a frame');

// A drag orbits, asking at most every 80 ms; the view moves with every step of it.
canvas.handlers.pointerdown({ clientX: 100, clientY: 100, pointerId: 1 });
clock = 10;
canvas.handlers.pointermove({ clientX: 110, clientY: 80 });
assert.equal(posts.length, 1);
clock = 100;
canvas.handlers.pointermove({ clientX: 120, clientY: 80 });
assert.deepEqual(posts.at(-1), { azimuth: 82, elevation: -14, distance: 1.8 });
canvas.handlers.pointerup();
clock = 120;
canvas.handlers.pointermove({ clientX: 300, clientY: 300 }); // Not dragging: nothing moves.
assert.equal(posts.length, 2);

// The wheel zooms; Reset asks for the scene's own view at once; the keepalive asks again.
clock = 300;
let prevented = false;
canvas.handlers.wheel({ deltaY: 4, preventDefault: () => (prevented = true) });
assert.ok(prevented);
assert.ok(Math.abs(posts.at(-1).distance - 1.98) < 1e-12);
reset.handlers.click();
assert.deepEqual(posts.at(-1), DEFAULT_VIEW);
const asked = posts.length;
timers[0].callback();
assert.equal(posts.length, asked + 1);

// A frame: drawn at its own size and released; the status says the rate.
let closed = 0;
overview.frame({ width: 640, height: 480, close: () => closed++ });
assert.deepEqual([canvas.width, canvas.height, canvas.drawn, closed], [640, 480, 1, 1]);
cameras[0].stats = { fresh: true, fps: 6, message: null };
overview.update(sim, true);
assert.equal(status.textContent, 'Overview · 6 fps · drag to orbit, wheel to zoom');
assert.equal(cameras.length, 1); // The same stream.

// A scene that stopped says so, and what to do: its pictures alone would only go stale.
overview.update({ ...sim, teleop: { ...sim.teleop, task: { error: 'RuntimeError: gone' } } }, true);
assert.equal(
  status.textContent,
  'The simulated scene stopped (RuntimeError: gone). Stop the session and start it again.',
);

// Hidden again: the stream and the keepalive stop; a late frame is released unseen; a drag asks nothing.
overview.update(sim, false);
assert.equal(cameras[0].stopped, true);
assert.equal(timers[0].active, false);
assert.equal(status.textContent, '');
overview.frame({ width: 640, height: 480, close: () => closed++ });
assert.deepEqual([canvas.drawn, closed], [1, 2]);
const before = posts.length;
clock = 1000;
canvas.handlers.pointerdown({ clientX: 0, clientY: 0 });
canvas.handlers.pointermove({ clientX: 50, clientY: 0 });
assert.equal(posts.length, before);
console.log('The simulation overview streams and asks only while shown, and orbits, zooms and resets its view.');
