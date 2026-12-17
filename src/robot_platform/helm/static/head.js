// The Teleop tab's Head card without the DOM: the head (helm/head_teleop.py) and the headset steering it (helm/xr.py,
// static/xr.html). The head follows the headset while a session follows (T); without one it looks where the card's
// sliders aim it, its zero until they do.

const SOURCES = {
  headset: 'following the headset',
  holding: 'holding: the headset went quiet',
  zero: 'at its zero',
  look: 'looking where it is aimed',
};
// The head's states in which an aim moves it at once (helm/head_teleop.py's cycle).
const MOVES = ['HOLD', 'ENGAGING', 'TELEOP'];

export const signedDegrees = (radians) => `${radians >= 0 ? '+' : ''}${((radians * 180) / Math.PI).toFixed(0)}°`;

// {shown, readout, fault, headset, zero, restart}: zero is whether the Zero button can act (a headset tracking);
// restart whether Restart head can (a faulted head while the arms hold: helm/teleop.py's restart_head).
export function headView(teleop, xr, host) {
  const head = teleop?.head;
  const headset = xr || {};
  const view = {
    shown: Boolean(head) || Boolean(headset.connected),
    fault: false,
    zero: Boolean(headset.tracking),
    restart: Boolean(head?.restartable),
  };
  if (head?.restarting) {
    view.readout = 'Restarting the head where its receiver holds it…';
  } else if (head?.fault) {
    view.readout = head.fault;
    view.fault = true;
  } else if (head) {
    view.readout =
      head.source === 'posing' && head.state !== 'HOLD'
        ? 'Head posed from here · the arms hold'
        : `Head ${head.state ? head.state.toLowerCase() : 'starting'}` +
          (head.source && head.state === 'TELEOP' ? ` · ${SOURCES[head.source] || head.source}` : '');
  } else {
    view.readout =
      teleop?.phase === 'running'
        ? 'No head in this session.'
        : 'No session: the head moves only while one follows (T).';
  }
  const name = headset.device || 'Headset';
  view.headset = headset.tracking
    ? `${name} tracking · ${Math.round(headset.rate_hz || 0)} Hz · yaw ${signedDegrees(headset.yaw)}` +
      ` · pitch ${signedDegrees(headset.pitch)}`
    : headset.connected
      ? `${name} connected: start head tracking in it.`
      : head?.look
        ? 'No headset: the sliders aim the head. ' +
          (MOVES.includes(head.state)
            ? 'It moves slowly, while the arms hold or follow.'
            : 'It goes there once it is engaged (T).')
        : `No headset: the head holds at its zero. On the Quest, open https://${host}/xr`;
  return view;
}

// The head's sliders, in whole degrees: {pan, tilt}, each {value, min, max}; `table` whether it is known where the table
// is, and `locked` why they cannot act now, or null. Null without a running head.
export function lookView(teleop) {
  const look = teleop?.phase === 'running' ? teleop.head?.look : null;
  if (!look) return null;
  const degrees = (radians) => (radians * 180) / Math.PI;
  const axis = (name) => ({
    value: Math.round(degrees(look[name])),
    min: Math.ceil(degrees(look.range[name][0])),
    max: Math.floor(degrees(look.range[name][1])),
  });
  let locked = null;
  if (teleop.head.fault) locked = 'The head faulted.';
  else if (teleop.head.returning) locked = 'The head is going back to its rest.';
  else if (teleop.task?.recording?.active) locked = 'An episode is recording: the head stays where it is.';
  return { pan: axis('pan'), tilt: axis('tilt'), table: Boolean(look.table), locked };
}
