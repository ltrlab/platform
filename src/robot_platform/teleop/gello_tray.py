"""The GELLO bridge's icon in the Windows notification area, with its menu.

    pythonw -m robot_platform.teleop.gello_tray --control FOLDER [--log FILE]

The bridge (teleop.gello_bridge) runs outside the desktop, where Windows shows no icon, so this is a program of its own
in the operator's desktop: it reads what the bridge reports and leaves it requests (teleop.gello_desk). Closing it, or
its failing, changes nothing for the bridge. scripts/install_gello_bridge.ps1 starts it at logon and puts it in the
Start menu.

`view` and `menu` say what the icon shows and offers; `show` is the Win32 part, with the standard library only.
"""

import argparse
import ipaddress
import os
from pathlib import Path
import struct
import sys
import time
import webbrowser

from .gello_desk import STALE_S, STATUS, ask, read_json

HELM_PORT = 8760  # ops.helm_service.PORT, not imported: this stays a small program.
APP = 'GELLO bridge'
MUTEX = 'Local\\MinervaGelloBridgeTray'

# Each tone has a color and a shape, so neither has to be told by color alone.
COLORS = {
    'good': (27, 127, 69),
    'session': (31, 95, 191),
    'attention': (190, 112, 0),
    'paused': (90, 100, 115),
    'off': (178, 38, 48),
}
_BRIDGE = (
    '................',
    '................',
    '................',
    '................',
    '......####......',
    '....##....##....',
    '...#..#..#..#...',
    '..#...#..#...#..',
    '.##############.',
    '.##############.',
    '..##........##..',
    '..##........##..',
    '..##........##..',
    '................',
    '................',
    '................',
)
_GAP = (
    *_BRIDGE[:4],
    '......#..#......',
    '....##....##....',
    '...#........#...',
    '..#..........#..',
    '.#####....#####.',
    '.#####....#####.',
    *_BRIDGE[10:],
)
_PAUSE = (*_BRIDGE[:4], *(('....###..###....',) * 8), *(_BRIDGE[:1] * 4))
_CROSS = (
    *_BRIDGE[:4],
    '...##......##...',
    '....##....##....',
    '.....##..##.....',
    '......####......',
    '......####......',
    '.....##..##.....',
    '....##....##....',
    '...##......##...',
    *(_BRIDGE[:1] * 4),
)
GLYPHS = {'good': _BRIDGE, 'session': _BRIDGE, 'attention': _GAP, 'paused': _PAUSE, 'off': _CROSS}


# -- what it says ------------------------------------------------------------------------


def helm_url(address):
    """Helm's page on Minerva at the address the bridge reached, or None for anything that is not an address."""
    try:
        found = ipaddress.ip_address(str(address))
    except ValueError:
        return None
    return f'https://{f"[{found}]" if found.version == 6 else found}:{HELM_PORT}/'


def view(status, now):
    """What the icon shows of the bridge's `status` (gello_desk.Desk): {tone, title, lines, url, state, busy}."""
    at = (status or {}).get('at')
    fresh = type(at) in (int, float) and abs(now - at) <= STALE_S
    state = status.get('state') if fresh else 'stopped'
    found = {'tone': 'off', 'title': 'Not running', 'lines': [], 'url': None, 'state': state, 'busy': False}
    if state == 'paused':
        found.update(tone='paused', title='Paused', lines=['Helm has no leader arms until you resume'])
    elif state == 'searching':
        found.update(tone='attention', title='Looking for Minerva')
    elif state == 'connected':
        way = {'wifi': ' over Wi-Fi', 'wired': ' by cable'}.get(status.get('path'), '')
        leaders = status.get('leaders')
        found.update(
            tone='session' if leaders == 'session' else 'good',
            title=f'Connected to Minerva{way}',
            url=helm_url(status.get('address')),
            busy=leaders == 'session',
            lines=[
                {'session': 'Leaders: driving a session', 'tab': 'Leaders: open in Helm’s Leaders tab'}.get(
                    leaders, 'Leaders: not in use'
                )
            ],
        )
        if status.get('path') == 'wifi' and not found['busy']:
            found['tone'] = 'attention'
            found['lines'].append('Late samples over Wi-Fi make the arms hold: use the cable to record')
    else:
        found.update(state='stopped', lines=['Windows starts it again within a minute'])
    if found['state'] != 'stopped':
        if status.get('problem'):
            if found['state'] == 'connected':
                found['tone'] = 'session' if found['busy'] else 'attention'
            found['lines'].append(_short(status['problem']))
        if status.get('refused') and found['busy']:
            found['lines'].append(_short(status['refused']))
    return found


def _short(text, most=90):
    text = ' '.join(str(text).split())
    return text if len(text) <= most else text[: most - 1] + '…'


def menu(seen, *, log=None):
    """The menu for a `view`: (action or None, words, enabled) rows, None for a line between groups."""
    state, free = seen['state'], not seen['busy']
    rows = [(None, seen['title'], False), *((None, line, False) for line in seen['lines']), None]
    rows += [('helm', 'Open Helm', seen['url'] is not None), None]
    rows.append(('reconnect', 'Reconnect now', state in ('connected', 'searching') and free))
    if state == 'paused':
        rows.append(('resume', 'Resume the bridge', True))
    else:
        rows.append(('pause', 'Pause the bridge', state in ('connected', 'searching') and free))
    if seen['busy']:
        rows.append((None, 'Stop the session in Helm to reconnect or pause', False))
    rows.append(None)
    if log:
        rows.append(('log', 'Show the log', True))
    rows.append(('close', 'Close this icon (the bridge keeps running)', True))
    return rows


# -- the picture -------------------------------------------------------------------------


def icon_image(tone):
    """The 32 x 32 icon of a tone, as Windows keeps one inside an .ico: a bitmap header, BGRA rows from the bottom
    up, and an empty mask."""
    red, green, blue = COLORS[tone]
    fill, ink, clear = bytes((blue, green, red, 255)), b'\xff\xff\xff\xff', b'\0\0\0\0'
    corners = {
        (0, 0),
        (1, 0),
        (0, 1),
        (31, 0),
        (30, 0),
        (31, 1),
        (0, 31),
        (1, 31),
        (0, 30),
        (31, 31),
        (30, 31),
        (31, 30),
    }
    rows = []
    for y in reversed(range(32)):
        rows.append(
            b''.join(
                clear if (x, y) in corners else ink if GLYPHS[tone][y // 2][x // 2] == '#' else fill for x in range(32)
            )
        )
    header = struct.pack('<IiiHHIIiiII', 40, 32, 64, 1, 32, 0, 32 * 32 * 4, 0, 0, 0, 0)
    return header + b''.join(rows) + bytes(32 * 4)


def write_ico(path, tone='good'):
    """An .ico file for the shortcuts."""
    image = icon_image(tone)
    Path(path).write_bytes(struct.pack('<HHHBBBBHHII', 0, 1, 1, 32, 32, 0, 0, 1, 32, len(image), 22) + image)


# -- Windows -----------------------------------------------------------------------------


def show(control, log=None, *, every_ms=1000):
    """Show the icon until it is closed. 0, or 1 where one is already shown."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL('user32', use_last_error=True)
    shell32 = ctypes.WinDLL('shell32', use_last_error=True)
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    LRESULT, WPARAM, LPARAM = ctypes.c_ssize_t, ctypes.c_size_t, ctypes.c_ssize_t
    PROCEDURE = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, WPARAM, LPARAM)

    class WindowClass(ctypes.Structure):
        _fields_ = [
            ('style', wintypes.UINT),
            ('lpfnWndProc', PROCEDURE),
            ('cbClsExtra', ctypes.c_int),
            ('cbWndExtra', ctypes.c_int),
            ('hInstance', wintypes.HINSTANCE),
            ('hIcon', wintypes.HICON),
            ('hCursor', wintypes.HANDLE),
            ('hbrBackground', wintypes.HBRUSH),
            ('lpszMenuName', wintypes.LPCWSTR),
            ('lpszClassName', wintypes.LPCWSTR),
        ]

    class IconData(ctypes.Structure):  # NOTIFYICONDATAW
        _fields_ = [
            ('cbSize', wintypes.DWORD),
            ('hWnd', wintypes.HWND),
            ('uID', wintypes.UINT),
            ('uFlags', wintypes.UINT),
            ('uCallbackMessage', wintypes.UINT),
            ('hIcon', wintypes.HICON),
            ('szTip', wintypes.WCHAR * 128),
            ('dwState', wintypes.DWORD),
            ('dwStateMask', wintypes.DWORD),
            ('szInfo', wintypes.WCHAR * 256),
            ('uVersion', wintypes.UINT),
            ('szInfoTitle', wintypes.WCHAR * 64),
            ('dwInfoFlags', wintypes.DWORD),
            ('guidItem', ctypes.c_ubyte * 16),
            ('hBalloonIcon', wintypes.HICON),
        ]

    for library, name, result, *arguments in (
        (kernel32, 'CreateMutexW', wintypes.HANDLE, wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR),
        (kernel32, 'GetModuleHandleW', wintypes.HMODULE, wintypes.LPCWSTR),
        (user32, 'RegisterClassW', wintypes.ATOM, ctypes.POINTER(WindowClass)),
        (user32, 'CreateWindowExW', wintypes.HWND, wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
         ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE,
         wintypes.LPVOID),
        (user32, 'DefWindowProcW', LRESULT, wintypes.HWND, wintypes.UINT, WPARAM, LPARAM),
        (user32, 'DestroyWindow', wintypes.BOOL, wintypes.HWND),
        (user32, 'PostQuitMessage', None, ctypes.c_int),
        (user32, 'PostMessageW', wintypes.BOOL, wintypes.HWND, wintypes.UINT, WPARAM, LPARAM),
        (user32, 'GetMessageW', ctypes.c_int, ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT),
        (user32, 'TranslateMessage', wintypes.BOOL, ctypes.POINTER(wintypes.MSG)),
        (user32, 'DispatchMessageW', LRESULT, ctypes.POINTER(wintypes.MSG)),
        (user32, 'RegisterWindowMessageW', wintypes.UINT, wintypes.LPCWSTR),
        (user32, 'SetTimer', ctypes.c_size_t, wintypes.HWND, ctypes.c_size_t, wintypes.UINT, wintypes.LPVOID),
        (user32, 'SetForegroundWindow', wintypes.BOOL, wintypes.HWND),
        (user32, 'CreatePopupMenu', wintypes.HMENU),
        (user32, 'AppendMenuW', wintypes.BOOL, wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR),
        (user32, 'DestroyMenu', wintypes.BOOL, wintypes.HMENU),
        (user32, 'TrackPopupMenu', ctypes.c_int, wintypes.HMENU, wintypes.UINT, ctypes.c_int, ctypes.c_int,
         ctypes.c_int, wintypes.HWND, wintypes.LPVOID),
        (user32, 'CreateIconFromResourceEx', wintypes.HICON, ctypes.c_char_p, wintypes.DWORD, wintypes.BOOL,
         wintypes.DWORD, ctypes.c_int, ctypes.c_int, wintypes.UINT),
        (shell32, 'Shell_NotifyIconW', wintypes.BOOL, wintypes.DWORD, ctypes.POINTER(IconData)),
    ):  # fmt: skip
        function = getattr(library, name)
        function.restype, function.argtypes = result, arguments

    WM_DESTROY, WM_CLOSE, WM_ENDSESSION, WM_CONTEXTMENU, WM_TIMER, WM_USER = 0x02, 0x10, 0x16, 0x7B, 0x113, 0x400
    CALLBACK, SELECT, KEY_SELECT = WM_USER + 20, WM_USER, WM_USER + 1
    ADD, MODIFY, DELETE, SET_VERSION = 0, 1, 2, 4
    MESSAGE, ICON, TIP, SHOW_TIP = 0x1, 0x2, 0x4, 0x80
    GRAYED, SEPARATOR = 0x1, 0x800
    RETURN_COMMAND, RIGHT_BUTTON, BOTTOM_ALIGN = 0x100, 0x2, 0x20

    mutex = kernel32.CreateMutexW(None, False, MUTEX)
    if mutex and ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        return 1
    try:  # The menu sharp, and its place in real pixels, on a scaled screen.
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except AttributeError:
        pass

    folder = Path(control)
    icons = {
        tone: user32.CreateIconFromResourceEx(image := icon_image(tone), len(image), True, 0x00030000, 32, 32, 0)
        for tone in COLORS
    }
    taskbar_created = user32.RegisterWindowMessageW('TaskbarCreated')
    shown = {'added': False, 'seen': None}

    def data(window, flags=0):
        found = IconData(cbSize=ctypes.sizeof(IconData), hWnd=window, uID=1, uFlags=flags, uCallbackMessage=CALLBACK)
        seen = shown['seen']
        if seen is not None:
            found.hIcon = icons[seen['tone']]
            found.szTip = f'{APP}: {seen["title"]}'[:127]
        return found

    def refresh(window):
        seen = view(read_json(folder / STATUS), time.time())
        if seen == shown['seen'] and shown['added']:
            return
        shown['seen'] = seen
        if shown['added'] and shell32.Shell_NotifyIconW(
            MODIFY, ctypes.byref(data(window, MESSAGE | ICON | TIP | SHOW_TIP))
        ):
            return
        # At logon the taskbar may not be there yet: tried again on the next tick.
        shown['added'] = bool(
            shell32.Shell_NotifyIconW(ADD, ctypes.byref(data(window, MESSAGE | ICON | TIP | SHOW_TIP)))
        )
        if shown['added']:
            versioned = data(window)
            versioned.uVersion = 4
            shell32.Shell_NotifyIconW(SET_VERSION, ctypes.byref(versioned))

    def open_menu(window, x, y):
        refresh(window)
        rows, popup = menu(shown['seen'], log=log), user32.CreatePopupMenu()
        for number, row in enumerate(rows, start=1):
            if row is None:
                user32.AppendMenuW(popup, SEPARATOR, 0, None)
            else:
                # What the bridge says is a row that does nothing, not a disabled one: Windows 11 grays every disabled
                # row, and these are the ones to read. Gray is for an action the bridge would refuse.
                kind = 0 if row[0] is None or row[2] else GRAYED
                user32.AppendMenuW(popup, kind, number, row[1].replace('&', '&&'))
        user32.SetForegroundWindow(window)  # Or the menu stays open when the operator clicks elsewhere.
        chosen = user32.TrackPopupMenu(popup, RETURN_COMMAND | RIGHT_BUTTON | BOTTOM_ALIGN, x, y, 0, window, None)
        user32.PostMessageW(window, 0, 0, 0)
        user32.DestroyMenu(popup)
        if chosen:
            act(window, rows[chosen - 1][0])

    def act(window, action):
        if action == 'close':
            user32.DestroyWindow(window)
        elif action == 'helm':
            if shown['seen']['url']:
                webbrowser.open(shown['seen']['url'])
        elif action == 'log':
            os.startfile(log)
        elif action is not None:
            ask(folder, action)

    def procedure(window, message, wparam, lparam):
        try:
            if message == CALLBACK:
                if lparam & 0xFFFF in (WM_CONTEXTMENU, SELECT, KEY_SELECT):
                    x, y = struct.unpack('<hh', struct.pack('<I', wparam & 0xFFFFFFFF))
                    open_menu(window, x, y)
                return 0
            if message == WM_TIMER:
                refresh(window)
                return 0
            if message == taskbar_created:  # Explorer started again and forgot every icon.
                shown['added'] = False
                refresh(window)
                return 0
            if message == WM_CLOSE or (message == WM_ENDSESSION and wparam):
                user32.DestroyWindow(window)
                return 0
            if message == WM_DESTROY:
                shell32.Shell_NotifyIconW(DELETE, ctypes.byref(data(window)))
                user32.PostQuitMessage(0)
                return 0
        except OSError:  # The folder or the log cannot be reached just now: the icon stays.
            return 0
        return user32.DefWindowProcW(window, message, wparam, lparam)

    kept = PROCEDURE(procedure)  # Windows calls it for as long as the window lives.
    instance = kernel32.GetModuleHandleW(None)
    described = WindowClass(lpfnWndProc=kept, hInstance=instance, lpszClassName='MinervaGelloBridgeTray')
    if not user32.RegisterClassW(ctypes.byref(described)):
        raise ctypes.WinError(ctypes.get_last_error())
    # A hidden window of its own, not a message-only one: those are not told that Explorer started again.
    window = user32.CreateWindowExW(0, 'MinervaGelloBridgeTray', APP, 0, 0, 0, 0, 0, None, None, instance, None)
    if not window:
        raise ctypes.WinError(ctypes.get_last_error())
    refresh(window)
    user32.SetTimer(window, 1, every_ms, None)
    message = wintypes.MSG()
    while user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
        user32.TranslateMessage(ctypes.byref(message))
        user32.DispatchMessageW(ctypes.byref(message))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python -m robot_platform.teleop.gello_tray',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--control', help="The folder the bridge's own --control names")
    parser.add_argument('--log', help="The bridge's log, for the menu")
    parser.add_argument('--write-icon', metavar='FILE', help='Write the .ico the shortcuts use, and end')
    args = parser.parse_args(argv)
    if args.write_icon:
        write_ico(args.write_icon)
        return 0
    if not args.control:
        parser.error('--control is required')
    if sys.platform != 'win32':
        parser.error('The icon is for the Windows notification area')
    return show(args.control, args.log)


if __name__ == '__main__':
    raise SystemExit(main())
