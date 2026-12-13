// The Agent input's card (helm/agent.py): which agent is connected to Helm's MCP endpoint and when it last called, and
// the move it asked for. `t` is the teleop view (its `agent` the loop's agent source); `desk` is Helm's agent endpoint
// (state.agent: who is connected and the last call), null when Helm runs without one.

const seconds = (value) => (value == null ? '' : value < 1 ? 'just now' : `${Math.round(value)} s ago`);

export function agentView(t, desk) {
  const session = ['running', 'starting'].includes(t?.phase) ? t.agent : null;
  const connected = desk?.connected || [];
  const lastCall = desk?.last_call;
  const link = !desk
    ? { state: 'Unavailable', detail: 'Helm runs without the agent endpoint (--agent-token)', tone: 'bad' }
    : connected.length
      ? {
          state: connected.map((c) => c.client).join(', '),
          detail: lastCall ? `${lastCall.tool} ${lastCall.ok ? 'done' : 'refused'} ${seconds(lastCall.ago_s)}` : '',
          tone: 'ok',
        }
      : { state: 'Not connected', detail: 'No agent has called in the last 5 minutes', tone: '' };
  const move = session?.move
    ? {
        state: `Moving (#${session.move.id})`,
        detail: session.move.remaining_s != null ? `${session.move.remaining_s.toFixed(1)} s left` : '',
        tone: 'ok',
      }
    : session?.finished
      ? {
          state: session.finished.reached
            ? `Move #${session.finished.id} done`
            : `Move #${session.finished.id} stopped`,
          detail: `${session.moves} moves, ${session.refused} refused`,
          tone: '',
        }
      : { state: '—', detail: '', tone: '' };
  const status = !session
    ? 'Start the session, then Idle (I) and Enable (E): the agent engages from Hold.'
    : session.loading
      ? "Starting the agent's input."
      : t.state === 'TELEOP'
        ? 'The agent drives the arms. Hold (T), Return (X), Disable (H) and the foot switch stay yours.'
        : t.state === 'HOLD'
          ? 'Enabled and holding: the agent may engage.'
          : 'Idle (I), then Enable (E), so the agent can engage.';
  return { link, move, status };
}
