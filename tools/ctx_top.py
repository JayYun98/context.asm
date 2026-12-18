"""Terminal view of the engine's atomic, content-free stats sidecar."""
import json
import os
import select
import shutil
import signal
import stat
import sys
import termios
import time
import tty

from context_asm._native import Metrics


def load(path):
    """Treat snapshots as data. Never render terminal escapes from the file."""
    if path.is_dir():
        path = path / "ctx.stats.json"
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not 1 <= info.st_size <= 65536:
            raise ValueError("expected a small, regular stats file")
        row = json.loads(f.read(65537))

    def count(v, signed=False):
        return type(v) is int and (-(1 << 63) if signed else 0) <= v < (1 << 64)

    numeric = ("sequence", "time_ms", "pid", "page_bytes", "reused", "prefill_tokens",
               "prompt_tokens", "ttft_us", "lookup_us", "prefetched", "generation_us", "steps")
    if (not isinstance(row, dict) or row.get("schema") != 1
            or row.get("source") not in ("ram", "file", "device", "mixed", "cold", "rejected")
            or not all(count(row.get(key)) for key in numeric)
            or not isinstance(row.get("cache"), dict) or "decode_tps" not in row):
        raise ValueError("invalid stats snapshot (expected schema 1)")
    speed = row["decode_tps"]
    if speed is not None and (type(speed) not in (int, float) or not 0 <= speed <= 1e16):
        raise ValueError("invalid decode speed")
    cache = row["cache"]
    for key, _ in Metrics._fields_:
        if not count(cache.get(key), key == "ring_error"):
            raise ValueError("invalid stats counter: " + key)
    return row

def size(n):
    for label in ("B", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB"):
        if n < 1024:
            return (f"{n:.1f}" if n < 10 and n != int(n) else f"{n:.0f}") + " " + label
        n /= 1024


def age_text(last_ms, now_ms):
    age = max(0, (now_ms - last_ms) // 1000)
    if age > 3600:
        return f"{age // 3600}h ago"
    if age > 60:
        return f"{age // 60}m ago"
    return f"{age}s ago"


def render(row, width, now_ms, paused=False):
    """Plain text is also the non-interactive and NO_COLOR representation."""
    c = row["cache"]
    narrow = width < 65
    age = age_text(row["time_ms"], now_ms)
    speed = f"{row['decode_tps']:.1f} tok/s" if row["decode_tps"] is not None else "n/a"
    state = "paused" if paused else "snapshot" if now_ms - row["time_ms"] > 15000 else "latest"
    out = [f"context.asm    {state}    {age}"]
    first = row["ttft_us"] / 1000
    prefix = f"{row['reused']:,}/{row['prompt_tokens']:,} reused"
    line = f"#{row['sequence']}  {row['source']}   {prefix}   {row['prefill_tokens']:,} evaluated"
    if narrow:
        out += [f"#{row['sequence']}  {row['source']}   {prefix}",
                f"TTFT {first:.2f} ms   {speed}"]
    else:
        out += [line, f"TTFT {first:.2f} ms    Lookup {row['lookup_us']/1000:.2f} ms    Decode {speed}"]

    out.append("")
    for key, name in (("device", "Device"), ("ram", "RAM"), ("storage", "File")):
        used, limit = c[key + "_bytes"], c[key + "_limit"]
        if not limit:
            out.append(f"{name:7}  off")
            continue
        bar = ""
        if not narrow:
            length = min(28, width - 40)
            cells = min(length, used * length // limit)
            part = int(cells < length and used * length % limit != 0)
            bar = "[" + "#" * cells + "+" * part + "." * (length - cells - part) + "]  "
        out.append(f"{name:7}  {bar}{size(used):>8} / {size(limit):>8}")

    hits = sum(c[name + "_hits"] for name in ("ram", "file", "device", "mixed"))
    refs, unique = c["references"], c["unique_pages"]
    out.append("")
    if narrow:
        out += [f"Hits     {hits:,}/{c['requests']:,}   Miss {c['misses']:,}",
                f"Pages    {unique:,}/{refs:,} unique", f"Reused   {c['reused_tokens']:,} tokens",
                f"Read {size(c['read_bytes'])}  Wrote {size(c['written_bytes'])}"]
    else:
        out += [f"Hits     {hits:,}/{c['requests']:,}    RAM {c['ram_hits']:,}    File {c['file_hits']:,}"
                f"    Device {c['device_hits']:,}    Mixed {c['mixed_hits']:,}",
                f"Saved    {c['checkpoints']:,} checkpoints    {unique:,}/{refs:,} unique pages"
                f"    {c['evictions']:,} evicted",
                f"Reuse    {c['reused_tokens']:,} tokens    {row['prefetched']:,} prefetched this request",
                f"File     {size(c['read_bytes'])} read    {size(c['written_bytes'])} written"]
    if c["ring_reads"] or c["worker_reads"] or c["ring_error"]:
        out.append(f"Async    {c['ring_reads']:,} ring / {c['worker_reads']:,} worker reads")
    if c["ring_error"]:
        out.append(f"Ring     unavailable ({c['ring_error']})")
    if c["rejected"] or c["device_errors"] or c["discarded"]:
        if narrow:
            out += [f"Rejected {c['rejected']:,}", f"Device errors {c['device_errors']:,}",
                    f"Stale {c['discarded']:,}"]
        else:
            out.append(f"Faults   {c['rejected']} rejected / {c['device_errors']} device / {c['discarded']} stale")
    return out


def _quit(*_):
    raise KeyboardInterrupt


def _live(path, interval):
    stdin = sys.stdin.fileno()
    old = termios.tcgetattr(stdin)
    signals = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP)}
    paused, row, previous = False, None, None
    try:
        for s in signals:
            signal.signal(s, _quit)
        tty.setcbreak(stdin)
        sys.stdout.write("\033[?1049h\033[?25l")
        while True:
            width, height = shutil.get_terminal_size((80, 24))
            width = max(1, width - 1)
            try:
                if not paused or row is None:
                    row = load(path)
                lines = render(row, width, time.time_ns() // 1000000, paused)
            except FileNotFoundError:
                lines = ["context.asm    waiting for stats", "", "Run ctx-llama --paged --stats"]
            except (ValueError, OSError):
                lines = ["context.asm    unreadable stats", "", "Check the snapshot path and format"]
            if height < 9 or width < 30:
                lines = ["Resize to at least 31x9"]
            if len(lines) + 2 > height:
                lines = lines[:max(0, height - 2)]
            footer = "q quit    Space " + ("resume" if paused else "pause")
            body = [line[:width] for line in lines + [footer]]
            if body != previous:
                sys.stdout.write("\033[H" + "\033[K\n".join(body) + "\033[J")
                sys.stdout.flush()
                previous = body
            if select.select([stdin], [], [], interval)[0]:
                key = os.read(stdin, 1)
                if key in (b"", b"q", b"Q", b"\x1b", b"\x03"):
                    break
                if key in (b" ", b"p") and row is not None:
                    paused = not paused
    except KeyboardInterrupt:
        pass
    finally:
        for s, handler in signals.items():
            signal.signal(s, handler)
        termios.tcsetattr(stdin, termios.TCSADRAIN, old)
        sys.stdout.write("\033[?25h\033[?1049l")
        sys.stdout.flush()

def top(args):
    if not 0.05 <= args.interval <= 60:
        raise ValueError("--interval must be 0.05..60 seconds")
    interactive = (sys.stdin.isatty() and sys.stdout.isatty()
                   and os.environ.get("TERM") != "dumb")
    if interactive and not args.once and not args.json:
        return _live(args.source, args.interval)
    row = load(args.source)
    if args.json:
        print(json.dumps(row, allow_nan=False))
    else:
        print("\n".join(render(row, shutil.get_terminal_size().columns, time.time_ns() // 1000000)))
