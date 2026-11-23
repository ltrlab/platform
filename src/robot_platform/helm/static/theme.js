// Browser-only display preferences, like touch mode. Never sends requests or changes control availability.
// Day or night: index.html applies it before the first paint; the embedded 3D view reads the same key itself and is
// told of changes here (same origin).
const themeKey = 'helm-theme';
const root = document.documentElement;
const toggles = [...document.querySelectorAll('[data-theme-toggle]')];
const themeStatus = document.getElementById('theme-status');
const frame = document.getElementById('model-view');

function frameRoot() {
  try {
    return frame?.contentDocument?.documentElement || null;
  } catch {
    return null; /* Not loaded yet. */
  }
}

function apply(night) {
  const theme = night ? 'dark' : 'light';
  root.dataset.theme = theme;
  frameRoot()?.setAttribute('data-theme', theme);
  window.dispatchEvent(new CustomEvent('helm-theme', { detail: theme }));
  for (const button of toggles) {
    button.setAttribute('aria-pressed', String(night));
    if (button.dataset.themeToggle === 'label') button.textContent = `Night mode: ${night ? 'On' : 'Off'}`;
    else button.title = night ? 'Night mode is on: switch to day' : 'Switch to night mode';
  }
}

const night = () => root.dataset.theme === 'dark';
apply(night());
frame?.addEventListener('load', () => apply(night()));

function save(key, value, status) {
  try {
    localStorage.setItem(key, value);
    status.textContent = 'Display preference saved in this browser.';
  } catch {
    status.textContent = 'Applied for this page. Browser storage is unavailable; this preference may reset on reload.';
  }
}

for (const button of toggles)
  button.addEventListener('click', () => {
    const enabled = !night();
    apply(enabled);
    save(themeKey, enabled ? 'dark' : 'light', themeStatus);
  });

window.addEventListener('storage', (event) => {
  if (event.key === themeKey || event.key === null) {
    apply(event.newValue === 'dark');
    themeStatus.textContent = 'Display preference updated in another tab.';
  }
});
