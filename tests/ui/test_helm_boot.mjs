import assert from 'node:assert/strict';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const state = JSON.parse(process.argv[2]);
const ctx2d = new Proxy(
  { canvas: { width: 100, height: 100 } },
  { get: (target, prop) => (prop in target ? target[prop] : () => ({ width: 10 })) },
);
const els = new Map();
const mkEl = (id = '') => {
  if (id && els.has(id)) return els.get(id);
  const el = {
    id,
    value: '',
    textContent: '',
    innerHTML: '',
    className: '',
    hidden: false,
    disabled: false,
    checked: false,
    open: false,
    dataset: {},
    style: { setProperty() {}, removeProperty() {} },
    width: 100,
    height: 100,
    clientWidth: 100,
    clientHeight: 100,
    options: [],
    selectedIndex: 0,
    selectedOptions: [],
    children: [],
    contentWindow: { postMessage() {}, document: { addEventListener() {} } },
    classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
    setAttribute() {},
    removeAttribute() {},
    getAttribute: () => null,
    addEventListener() {},
    removeEventListener() {},
    querySelector: (selector) => mkEl(`${id}:${selector}`),
    querySelectorAll: () => [],
    closest: () => null,
    append() {},
    appendChild() {},
    replaceChildren() {},
    remove() {},
    insertAdjacentHTML() {},
    showModal() {
      this.open = true;
    },
    close() {
      this.open = false;
    },
    focus() {},
    blur() {},
    select() {},
    click() {
      if (this.onclick) this.onclick();
    },
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }),
    getContext: () => ctx2d,
  };
  if (id) els.set(id, el);
  return el;
};

globalThis.window = globalThis;
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
globalThis.location = {
  protocol: 'https:',
  host: '127.0.0.1:8760',
  origin: 'https://127.0.0.1:8760',
  hostname: '127.0.0.1',
  href: 'https://127.0.0.1:8760/',
  pathname: '/',
  search: '',
  hash: '',
};
globalThis.history = { replaceState() {} };
globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.sessionStorage = { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.matchMedia = () => ({ matches: false, addEventListener() {} });
globalThis.HTMLElement = class {};
globalThis.HTMLInputElement = class {};
globalThis.HTMLSelectElement = class {};
globalThis.HTMLButtonElement = class {};
globalThis.DOMParser = class {
  parseFromString() {
    return { body: mkEl('body') };
  }
};
const tabEls = ['check', 'limits', 'tune', 'teleop', 'replay', 'settings'].map((tab) => {
  const button = mkEl(`tab:${tab}`);
  button.dataset.tab = tab;
  return button;
});
globalThis.document = {
  documentElement: mkEl('html'),
  body: mkEl('body'),
  hidden: false,
  getElementById: (id) => mkEl(id),
  querySelector: (selector) => {
    const match = selector.match(/^\.tab\[data-tab=(\w+)\]$/);
    if (match) return tabEls.find((button) => button.dataset.tab === match[1]) || mkEl(`tab:${match[1]}`);
    return mkEl(`qs:${selector}`);
  },
  querySelectorAll: (selector) => (selector === '.tab[data-tab]' ? tabEls : []),
  createElement: (tag) => mkEl(`tag:${tag}:${Math.random()}`),
  createElementNS: (ns, tag) => mkEl(`ns:${tag}`),
  createTextNode: (text) => ({ textContent: text }),
  createDocumentFragment: () => mkEl('frag'),
  addEventListener() {},
};
const errors = [];
console.error = (...args) => {
  errors.push(args.map((arg) => arg?.stack || String(arg)).join(' '));
};
globalThis.fetch = async (url) => ({
  ok: true,
  status: 200,
  json: async () => (url === '/api/helm/state' ? state : { episodes: [], policies: [] }),
  text: async () => '',
});
globalThis.EventSource = class {
  addEventListener() {}
  close() {}
};
globalThis.WebSocket = class {
  addEventListener() {}
  close() {}
  send() {}
};
globalThis.ResizeObserver = class {
  observe() {}
  disconnect() {}
};
globalThis.IntersectionObserver = class {
  observe() {}
  disconnect() {}
};
globalThis.requestAnimationFrame = () => 0;
globalThis.cancelAnimationFrame = () => {};
globalThis.devicePixelRatio = 1;
globalThis.Image = class {};

const helmUrl = pathToFileURL(path.resolve('src/robot_platform/helm/static/helm.js')).href;
await import(helmUrl);
await new Promise((resolve) => setTimeout(resolve, 350));
for (const button of tabEls) button.click();
await new Promise((resolve) => setTimeout(resolve, 350));

assert.deepEqual(errors, [], `Helm page errors:\n${errors.join('\n')}`);
assert.equal(els.get('mode-pill').textContent, 'Robot mode');
assert.ok(els.get('robot-name').textContent.includes('Minerva'));
process.exit(0);
