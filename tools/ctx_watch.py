"""Interactive view of named sessions. Display counts, never model or prompt text."""
import os
import select
import shutil
import signal
import sys
import termios
import time
import tty


def _safe(value):
    return "".join(c if " " <= c <= "~" else "?" for c in str(value))


def render(rows, selected, current, width, height, message=""):
    if width < 34 or height < 8:
        return ["Resize to at least 35 x 8"]
    names = sorted(rows)
    position = names.index(selected) if selected in rows else 0
    capacity = height - 6
    first = min(max(0, len(names) - capacity), max(0, position - capacity // 2))
    wide = width >= 60
    name_width = min(64, width - (41 if wide else 22))
    title = "context.asm   Sessions    " + str(len(names))
    head = f"   {'Name':<{name_width}} {'State':<8} {'Tokens':>8}"
    lines = [title, "", head + ("    MiB    Head" if wide else "")]
    for name in names[first:first + capacity]:
        r = rows[name]
        status = ("running" if r.get("running") else "snapshot" if r["snapshot"]
                  else "slot" if r["kind"] == "slot" else "paused")
        count = r.get("live_tokens", r.get("tokens", 0))
        pointer = (">" if name == selected else " ") + ("*" if name == current else " ")
        label = name if len(name) <= name_width else name[:name_width - 1] + "~"
        line = f"{pointer} {label:<{name_width}} {status:<8} {count:>8,}"
        if wide:
            line += f" {r.get('bytes', 0)/(1 << 20):6.1f}    {r.get('sha256', '-')[:8]}"
        lines.append(line)
    if not rows:
        lines.append("Start a session with ctx run")
    lines += ["", message or selected or "", "j/k move  Enter select  p suspend  s snapshot  b branch  q quit"
              if wide else "j/k  Enter  p stop  s/b copy  q quit"]
    return [_safe(line)[:width] for line in lines]


def _stop(*_):
    raise KeyboardInterrupt


def watch(store, once=False):
    if not once and not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise ValueError("use --once outside a terminal")
    selected, message, previous = None, "", None
    if not once:
        fd = sys.stdin.fileno()
        attr = termios.tcgetattr(fd)
        handlers = {s: signal.signal(s, _stop) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        if not once:
            tty.setcbreak(fd)
            sys.stdout.write("\033[?1049h\033[?25l")
        while True:
            rows = store.list()
            names = sorted(rows)
            try:
                current = store.selected()
            except ValueError:
                current = None
            if selected not in rows:
                selected = current if current in rows else next(iter(names), None)
            width, height = shutil.get_terminal_size()
            lines = render(rows, selected, current, width - 1, len(rows) + 8 if once else height, message)
            if once:
                print("\n".join(lines[:-3]))
                return
            if previous != lines:
                sys.stdout.write("\033[H" + "\033[K\n".join(lines) + "\033[J")
                sys.stdout.flush()
                previous = lines
            if not select.select([fd], [], [], .25)[0]:
                continue
            key = os.read(fd, 1)
            if key in (b"", b"q", b"Q", b"\x03", b"\x1b"):
                break
            if not names:
                continue
            message = ""
            try:
                if key in (b"k", b"j"):
                    selected = names[(names.index(selected) + (1 if key == b"j" else -1)) % len(names)]
                elif key in (b"\n", b"\r"):
                    store.checkout(selected)
                    message = "Selected " + selected
                elif key == b"p":
                    store.suspend(selected)
                    message = "Requested pause: " + selected
                elif key in (b"s", b"b"):
                    action = "snapshot" if key == b"s" else "branch"
                    target = selected[:46] + "-" + action[0] + "-" + format(time.time_ns() // 1000, "x")
                    getattr(store, action)(selected, target)
                    selected = target
                    message = "Created " + target
            except (OSError, ValueError) as exc:
                message = str(exc)
    except KeyboardInterrupt:
        pass
    finally:
        if not once:
            termios.tcsetattr(fd, termios.TCSADRAIN, attr)
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
            sys.stdout.write("\033[?25h\033[?1049l")
            sys.stdout.flush()
