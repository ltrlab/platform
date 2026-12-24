// The Teleop tab's Steady arms card without the DOM: its level, and what it costs (teleop/steady.py).

export const STEADY = {
  off: { label: 'Off', text: 'The arms follow your hands directly.' },
  light: { label: 'Light', text: 'Estimated to cut the wobble by a third. The arms follow about 17 ms later.' },
  strong: { label: 'Strong', text: 'Estimated to cut the wobble by half. The arms follow about 43 ms later.' },
};

// {shown, level, text}: `level` the one chosen. A change waits until the arms follow nothing, so it never moves them.
export function steadyView(teleop) {
  const running = teleop?.phase === 'running';
  const session = running ? teleop.steady : null;
  const level = session?.wanted ?? teleop?.steady_level ?? 'off';
  const { text } = STEADY[level] || STEADY.off;
  return {
    shown: Boolean(teleop) && !(running && !session),
    level,
    text: session && session.level !== session.wanted ? `${text} It starts once the arms hold (T).` : text,
  };
}
