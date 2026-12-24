"""Paired devices: a computer that reaches Helm on its own, like the Kitchen, logs in with a token of its own, never
with Helm's password, and never with a password kept in its environment.

- **A one-time code pairs it.** A person makes one: in Settings → Paired devices (logged in, with control), or on
  Minerva with `python -m robot_platform.helm.pairing code ~/minerva/helm/pairing.json --name kitchen`. A code is
  8 letters and digits (40 bits), names the device it is for and what that device may do, works once, and only for
  10 minutes. Five wrong codes in a row void every code waiting, and each wrong code from an address doubles that
  address's wait, up to a minute.
- **Pairing** trades the code for the device's token: POST /api/helm/pair {"code", "device"}, over HTTPS (or on
  loopback). The device checks Helm's certificate against its pin first, so the code reaches this Helm only.
- **The token** is 32 random bytes, sent as `Authorization: Bearer <token>` on every request. Helm keeps only its
  SHA-256, in the pairing file beside the access file (`~/minerva/helm/pairing.json`, mode 600).
- **What a device may do** is fixed by the code: `watch` reads (GET) and nothing else; `operate` is a device like a
  logged-in browser, which changes anything only once it has control. Neither may make codes or unpair: only a
  person, logged in with the password, or on Minerva itself.
- **Pairing again** under the same name replaces the old token. **Unpairing** (Settings, or `... unpair FILE NAME`)
  takes effect on the device's next request, the file being read again whenever it changes.

Helm on loopback only (the operator PC) needs none of this and uses none of it, as with the password.
"""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
import threading
import time

KIND = 'helm_pairing'
SCHEMA = 1
SCOPES = ('watch', 'operate')
CODE_S = 600.0
CODE_LENGTH = 8
# Crockford's base 32: no I, L, O or U, so a code read aloud or off a screen is not mistyped.
ALPHABET = '0123456789ABCDEFGHJKMNPQRSTVWXYZ'
MAX_WRONG = 5
MAX_WAIT_S = 60.0
MAX_NAME = 40
MAX_DEVICES = 32


class PairingError(ValueError):
    """A code that does not pair: wrong, spent, expired, or tried too soon."""


def default_path(access_path):
    """The pairing file: beside Helm's access file."""
    return Path(access_path).with_name('pairing.json')


def normalize_code(text):
    """What a person typed -> the code's characters: case, spaces and dashes ignored, and O, I, L read as 0, 1, 1."""
    table = str.maketrans({'O': '0', 'I': '1', 'L': '1'})
    return ''.join(ch for ch in str(text or '').upper().translate(table) if ch in ALPHABET)


def shown_code(code):
    return f'{code[:4]}-{code[4:]}'


def clean_name(text):
    name = ' '.join(str(text or '').split())[:MAX_NAME]
    if not name:
        raise ValueError('A paired device needs a name, like kitchen')
    return name


def _digest(value, salt=b''):
    return hashlib.sha256(salt + value.encode()).hexdigest()


def _now_text(epoch):
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(epoch))


@contextmanager
def _file_lock(path):
    """One writer at a time across processes: Helm, and the command on Minerva that makes a code."""
    lock = Path(path).with_suffix('.lock')
    lock.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if os.name == 'nt':
            import msvcrt

            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        if os.name == 'nt':
            import msvcrt

            os.lseek(descriptor, 0, os.SEEK_SET)
            try:
                msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        os.close(descriptor)


def _empty():
    return {'kind': KIND, 'schema': SCHEMA, 'codes': [], 'devices': [], 'wrong': 0}


def _read(path):
    path = Path(path)
    if not path.exists():
        return _empty()
    document = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(document, dict) or document.get('kind') != KIND or document.get('schema') != SCHEMA:
        raise ValueError(f'{path} is not a Helm pairing file')
    document.setdefault('codes', [])
    document.setdefault('devices', [])
    document.setdefault('wrong', 0)
    return document


def _write(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
        handle.write(json.dumps(document, indent=1) + '\n')
    os.replace(temporary, path)


def _live_codes(document, now):
    return [code for code in document['codes'] if code['expires_at'] > now]


def make_code(path, name, scope='watch', *, made_by='Minerva', clock=time.time):
    """A new one-time code for the device `name`: (the code as shown, its expiry as epoch seconds)."""
    name = clean_name(name)
    if scope not in SCOPES:
        raise ValueError(f'A paired device may {" or ".join(SCOPES)}, not {scope!r}')
    code = ''.join(secrets.choice(ALPHABET) for _ in range(CODE_LENGTH))
    salt = secrets.token_bytes(16)
    now = clock()
    with _file_lock(path):
        document = _read(path)
        document['codes'] = [each for each in _live_codes(document, now) if each['name'] != name]
        document['codes'].append(
            {
                'name': name,
                'scope': scope,
                'salt': salt.hex(),
                'hash': _digest(code, salt),
                'expires_at': now + CODE_S,
                'made_at': _now_text(now),
                'made_by': str(made_by or 'a person')[:MAX_NAME],
            }
        )
        document['wrong'] = 0
        _write(path, document)
    return shown_code(code), now + CODE_S


def unpair(path, name):
    """Remove the paired device `name` (or with that id), and any code waiting for it. True if there was one."""
    with _file_lock(path):
        document = _read(path)
        devices = [each for each in document['devices'] if name not in (each['name'], each['id'])]
        codes = [each for each in document['codes'] if each['name'] != name]
        removed = len(devices) != len(document['devices'])
        if removed or len(codes) != len(document['codes']):
            document['devices'], document['codes'] = devices, codes
            _write(path, document)
        return removed


def listed(path, *, clock=time.time):
    """The paired devices and the codes waiting, as a person sees them: no token, no hash."""
    document = _read(path)
    now = clock()
    return {
        'devices': [
            {key: each.get(key) for key in ('id', 'name', 'scope', 'paired_at', 'paired_from', 'device')}
            for each in document['devices']
        ],
        'codes': [
            {'name': each['name'], 'scope': each['scope'], 'expires_in_s': round(each['expires_at'] - now)}
            for each in _live_codes(document, now)
        ],
    }


class Pairing:
    """Helm's side: trade a code for a token, and know a token's device. The file is read again when it changes."""

    def __init__(self, path, *, clock=time.time, monotonic=time.monotonic):
        self.path = Path(path)
        self.clock, self.monotonic = clock, monotonic
        self._lock = threading.Lock()
        self._seen = None  # (mtime_ns, size) of the file last read
        self._devices = {}  # token SHA-256 -> device
        self._failures = {}  # address -> (count, not_before), on the monotonic clock
        self._used = {}  # device id -> monotonic time of its last request
        self.changes = 0  # Counts each reading of a changed file, so Access can drop unpaired devices' sessions.

    def _stat(self):
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def _refresh(self):
        seen = self._stat()
        if seen == self._seen:
            return
        document = _read(self.path) if seen is not None else _empty()
        self._devices = {each['hash']: dict(each) for each in document['devices']}
        self._seen = seen
        self.changes += 1

    def device(self, token):
        """The paired device of `token`, or None."""
        if not token:
            return None
        with self._lock:
            self._refresh()
            device = self._devices.get(_digest(str(token)))
            if device is None:
                return None
            self._used[device['id']] = self.monotonic()
            return {key: device[key] for key in ('id', 'name', 'scope')}

    def device_ids(self):
        with self._lock:
            self._refresh()
            return {each['id'] for each in self._devices.values()}

    def pair(self, code, *, device=None, address=None):
        """Trade a one-time code for (token, device). A PairingError for a wrong, spent or expired code, or one tried
        too soon after a wrong one from the same address."""
        now_m = self.monotonic()
        with self._lock:
            count, not_before = self._failures.get(address, (0, 0.0))
            if now_m < not_before:
                raise PairingError(f'Too many wrong codes: try again in {not_before - now_m:.0f} s')
        typed = normalize_code(code)
        now = self.clock()
        with self._lock, _file_lock(self.path):
            document = _read(self.path)
            live = _live_codes(document, now)
            match = None
            if len(typed) == CODE_LENGTH:
                for each in live:
                    if secrets.compare_digest(_digest(typed, bytes.fromhex(each['salt'])), each['hash']):
                        match = each
            if match is None:
                count += 1
                self._failures[address] = (count, now_m + min(MAX_WAIT_S, 2.0 ** (count - 1)))
                document['codes'] = live
                document['wrong'] = int(document.get('wrong', 0)) + 1
                voided = document['wrong'] >= MAX_WRONG and bool(live)
                if voided:
                    document['codes'], document['wrong'] = [], 0
                _write(self.path, document)
                if voided:
                    raise PairingError('Wrong code. Too many wrong codes: every code waiting is void; make a new one')
                raise PairingError('Wrong or expired code')
            self._failures.pop(address, None)
            token = secrets.token_urlsafe(32)
            paired = {
                'id': f'd-{secrets.token_hex(4)}',
                'name': match['name'],
                'scope': match['scope'],
                'hash': _digest(token),
                'paired_at': _now_text(now),
                'paired_from': str(address or '')[:64] or None,
                'device': str(device or '').strip()[:MAX_NAME] or None,
            }
            devices = [each for each in document['devices'] if each['name'] != match['name']]
            if len(devices) >= MAX_DEVICES:
                raise PairingError(f'Helm keeps at most {MAX_DEVICES} paired devices: unpair one first')
            document['devices'] = [*devices, paired]
            document['codes'] = [each for each in live if each is not match]
            document['wrong'] = 0
            _write(self.path, document)
            self._seen = None  # Read it again on the next request.
            return token, {key: paired[key] for key in ('id', 'name', 'scope')}

    def make_code(self, name, scope='watch', *, made_by):
        return make_code(self.path, name, scope, made_by=made_by, clock=self.clock)

    def unpair(self, name):
        removed = unpair(self.path, name)
        with self._lock:
            self._seen = None
        return removed

    def snapshot(self):
        """What Settings → Paired devices shows."""
        try:
            view = listed(self.path, clock=self.clock)
        except (OSError, ValueError) as exc:
            return {'devices': [], 'codes': [], 'error': str(exc)}
        now_m = self.monotonic()
        with self._lock:
            for each in view['devices']:
                used = self._used.get(each['id'])
                each['last_seen_s'] = None if used is None else round(now_m - used, 1)
        return view


def bearer(request_headers):
    """The token of an `Authorization: Bearer ...` header, or None."""
    value = request_headers.get('Authorization', '')
    scheme, _, token = value.partition(' ')
    return token.strip() or None if scheme.lower() == 'bearer' else None


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python -m robot_platform.helm.pairing',
        description='Pair a computer with this Helm by a one-time code, list them, or unpair one.',
    )
    commands = parser.add_subparsers(dest='command', required=True)
    making = commands.add_parser('code', help='Make a one-time code (10 minutes, once)')
    making.add_argument('file', type=Path, help='The pairing file, ~/minerva/helm/pairing.json')
    making.add_argument('--name', required=True, help='The device it pairs, like kitchen')
    making.add_argument('--scope', choices=SCOPES, default='watch', help='watch (reads only, the default) or operate')
    listing = commands.add_parser('list', help='The paired devices and the codes waiting')
    listing.add_argument('file', type=Path)
    removing = commands.add_parser('unpair', help='Unpair a device by its name or id')
    removing.add_argument('file', type=Path)
    removing.add_argument('name')
    args = parser.parse_args(argv)
    if args.command == 'code':
        code, _ = make_code(args.file, args.name, args.scope, made_by='Minerva')
        print(f'{code}  pairs "{clean_name(args.name)}" to {args.scope}, once, for {CODE_S / 60:.0f} minutes')
        return 0
    if args.command == 'list':
        view = listed(args.file)
        for each in view['devices']:
            print(
                f'{each["id"]}  {each["name"]}  {each["scope"]}  paired {each["paired_at"]} from {each["paired_from"]}'
            )
        for each in view['codes']:
            print(f'code waiting for {each["name"]} ({each["scope"]}), {each["expires_in_s"]} s left')
        if not view['devices'] and not view['codes']:
            print('No paired devices.')
        return 0
    if unpair(args.file, args.name):
        print(f'Unpaired {args.name}.')
        return 0
    print(f'No paired device {args.name}.', file=sys.stderr)
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
