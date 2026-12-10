// The simulation's overview (helm --sim): the whole task scene, robot, table, bucket and cube, from a free camera.
// The simulation's renderer draws it and Helm streams it like a camera (role 'overview'), so this page draws no 3D
// itself and takes no GPU from the simulation. Dragging orbits it, the wheel zooms, Reset returns to the scene's own
// view. While shown it asks for it at least every second; the renderer draws it only within 3 s of a request.
import { HeadCamera } from './xr_camera.js';

export const DEFAULT_VIEW = Object.freeze({ azimuth: 90, elevation: -20, distance: 1.8 }); // The scene's <global> view.
const ELEVATION = [-89, 89];
const DISTANCE = [0.3, 6];
const KEEPALIVE_MS = 1000;
const SEND_MS = 80; // At most ~12 view requests a second while dragging.

// A view held to what the renderer draws (simulation.live_cameras.view_request): azimuth in [0, 360), elevation and
// distance clamped.
export function clampView(view) {
  return {
    azimuth: ((view.azimuth % 360) + 360) % 360,
    elevation: Math.min(Math.max(view.elevation, ELEVATION[0]), ELEVATION[1]),
    distance: Math.min(Math.max(view.distance, DISTANCE[0]), DISTANCE[1]),
  };
}

// A drag of (dx, dy) pixels: right turns the scene left, up looks from higher.
export function orbit(view, dx, dy) {
  return clampView({ ...view, azimuth: view.azimuth - dx * 0.4, elevation: view.elevation - dy * 0.3 });
}

// Wheel steps: positive moves away.
export function zoom(view, steps) {
  return clampView({ ...view, distance: view.distance * 1.1 ** steps });
}

export class SimOverview {
  constructor({
    canvas,
    status,
    reset,
    post,
    camera = (options) => new HeadCamera(options),
    now = () => performance.now(),
    every = (callback, ms) => setInterval(callback, ms),
    cancel = (timer) => clearInterval(timer),
  }) {
    Object.assign(this, { canvas, status, post, makeCamera: camera, now, every, cancel });
    this.view = { ...DEFAULT_VIEW };
    this.camera = null;
    this.token = null;
    this.sentAt = -Infinity;
    this.drag = null;
    canvas.addEventListener('pointerdown', (event) => {
      this.drag = { x: event.clientX, y: event.clientY };
      canvas.setPointerCapture?.(event.pointerId);
    });
    canvas.addEventListener('pointermove', (event) => {
      if (!this.drag) return;
      this.view = orbit(this.view, event.clientX - this.drag.x, event.clientY - this.drag.y);
      this.drag = { x: event.clientX, y: event.clientY };
      this.send();
    });
    for (const end of ['pointerup', 'pointercancel']) canvas.addEventListener(end, () => (this.drag = null));
    canvas.addEventListener(
      'wheel',
      (event) => {
        event.preventDefault();
        this.view = zoom(this.view, Math.sign(event.deltaY));
        this.send();
      },
      { passive: false },
    );
    reset?.addEventListener('click', () => {
      this.view = { ...DEFAULT_VIEW };
      this.send(true);
    });
  }

  // Each state: the stream and the requests on while `visible` (the task scene running in simulation).
  update(state, visible) {
    this.token = state?.action_token || null;
    const showing = visible && state?.mode === 'simulation' && !!this.token;
    if (showing && !this.camera) {
      this.camera = this.makeCamera({
        token: () => this.token,
        role: 'overview',
        onFrame: (bitmap) => this.frame(bitmap),
      });
      this.camera.start();
      this.send(true);
      this.keepalive = this.every(() => this.send(true), KEEPALIVE_MS);
    } else if (!showing && this.camera) {
      this.camera.stop();
      this.camera = null;
      this.cancel(this.keepalive);
    }
    if (this.status) {
      const stats = this.camera?.stats,
        stopped = state?.teleop?.task?.error;
      this.status.textContent = !this.camera
        ? ''
        : stopped
          ? `The simulated scene stopped (${stopped}). Stop the session and start it again.`
          : stats.fresh
            ? `Overview · ${stats.fps.toFixed(0)} fps · drag to orbit, wheel to zoom`
            : `Overview: ${stats.message || 'waiting for the scene'}`;
    }
  }

  // Ask the renderer for the overview, aimed where this.view points it: at most every SEND_MS unless `force`.
  send(force = false) {
    const now = this.now();
    if (!this.camera || (!force && now - this.sentAt < SEND_MS)) return;
    this.sentAt = now;
    Promise.resolve(this.post(clampView(this.view))).catch(() => {}); // A lost request: the next one follows.
  }

  frame(bitmap) {
    if (!this.camera) {
      bitmap.close?.();
      return;
    }
    if (this.canvas.width !== bitmap.width || this.canvas.height !== bitmap.height) {
      this.canvas.width = bitmap.width;
      this.canvas.height = bitmap.height;
    }
    this.canvas.getContext('2d').drawImage(bitmap, 0, 0);
    bitmap.close?.();
  }
}
