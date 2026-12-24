"""Paired devices (helm.pairing): a one-time code, once and for 10 minutes, traded for a token of the device's own;
wrong codes slow down and void the codes waiting; unpairing ends the token at once."""

import json

import pytest

from robot_platform.helm.pairing import (
    CODE_S,
    MAX_WRONG,
    Pairing,
    PairingError,
    bearer,
    listed,
    make_code,
    normalize_code,
    unpair,
)


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


def pairing(tmp_path, wall=None, steady=None):
    return Pairing(tmp_path / 'pairing.json', clock=wall or Clock(1.7e9), monotonic=steady or Clock())


def test_a_code_pairs_once_and_the_token_names_its_device(tmp_path):
    wall = Clock(1.7e9)
    helm = pairing(tmp_path, wall)
    code, expires_at = make_code(helm.path, 'kitchen', 'watch', clock=wall)
    assert expires_at == wall.now + CODE_S and len(code) == 9 and code[4] == '-'
    token, device = helm.pair(code.lower().replace('-', ' '), device='Kitchen on the lab NUC', address='192.0.2.9')
    assert device['name'] == 'kitchen' and device['scope'] == 'watch'
    assert helm.device(token) == device
    assert helm.device('not-a-token') is None and helm.device(None) is None
    with pytest.raises(PairingError):  # Spent.
        helm.pair(code, address='192.0.2.10')
    # Helm keeps the token's hash only: never the token, never the code.
    text = (tmp_path / 'pairing.json').read_text(encoding='utf-8')
    assert token not in text and code.replace('-', '') not in text
    shown = listed(helm.path, clock=wall)
    assert shown['codes'] == [] and shown['devices'][0]['paired_from'] == '192.0.2.9'
    assert 'hash' not in shown['devices'][0] and shown['devices'][0]['device'] == 'Kitchen on the lab NUC'


def test_a_code_runs_out_after_ten_minutes(tmp_path):
    wall = Clock(1.7e9)
    helm = pairing(tmp_path, wall)
    code, _ = make_code(helm.path, 'kitchen', clock=wall)
    wall.now += CODE_S + 1
    with pytest.raises(PairingError, match='Wrong or expired'):
        helm.pair(code, address='a')


def test_wrong_codes_wait_longer_and_five_void_the_codes_waiting(tmp_path):
    wall, steady = Clock(1.7e9), Clock()
    helm = pairing(tmp_path, wall, steady)
    code, _ = make_code(helm.path, 'kitchen', clock=wall)
    for attempt in range(MAX_WRONG):
        steady.now += 120  # Past each wait.
        with pytest.raises(PairingError) as wrong:
            helm.pair('0000-0000', address=f'192.0.2.{attempt}')
    assert 'void' in str(wrong.value)
    steady.now += 120
    with pytest.raises(PairingError):  # The right code is void too: a person makes a new one.
        helm.pair(code, address='192.0.2.50')
    # From one address, each wrong code doubles the wait before the next try.
    make_code(helm.path, 'kitchen', clock=wall)
    with pytest.raises(PairingError, match='Wrong'):
        helm.pair('1111-1111', address='192.0.2.60')
    with pytest.raises(PairingError, match='try again'):
        helm.pair('1111-1111', address='192.0.2.60')


def test_pairing_again_replaces_the_token_and_unpairing_ends_it(tmp_path):
    wall = Clock(1.7e9)
    helm = pairing(tmp_path, wall)
    first, _ = helm.pair(make_code(helm.path, 'kitchen', clock=wall)[0], address='a')
    second, device = helm.pair(make_code(helm.path, 'kitchen', 'operate', clock=wall)[0], address='a')
    assert helm.device(first) is None and helm.device(second)['scope'] == 'operate'
    assert helm.device_ids() == {device['id']}
    # Another process (the command on Minerva) unpairs it: Helm reads the changed file on the next request.
    assert unpair(helm.path, 'kitchen') is True
    assert helm.device(second) is None and helm.device_ids() == set()
    assert unpair(helm.path, 'kitchen') is False


def test_codes_are_typed_forgivingly_and_names_and_scopes_are_checked(tmp_path):
    assert normalize_code('abcd-efgo') == 'ABCDEFG0' and normalize_code('il1o') == '1110'
    with pytest.raises(ValueError):
        make_code(tmp_path / 'pairing.json', '  ', 'watch')
    with pytest.raises(ValueError):
        make_code(tmp_path / 'pairing.json', 'kitchen', 'admin')
    assert bearer({'Authorization': 'Bearer abc'}) == 'abc'
    assert bearer({'Authorization': 'Basic abc'}) is None and bearer({}) is None


def test_the_command_on_minerva_makes_lists_and_unpairs(tmp_path, capsys):
    from robot_platform.helm.pairing import main

    path = tmp_path / 'pairing.json'
    assert main(['code', str(path), '--name', 'kitchen']) == 0
    code = capsys.readouterr().out.split()[0]
    token, _ = Pairing(path).pair(code, address='a')
    assert token and main(['list', str(path)]) == 0 and 'kitchen  watch' in capsys.readouterr().out
    assert main(['unpair', str(path), 'kitchen']) == 0 and json.loads(path.read_text())['devices'] == []
