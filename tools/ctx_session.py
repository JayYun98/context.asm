"""Commands for sessions and live decoding."""
import json
import os
from pathlib import Path
import re
import shlex
import signal
import sys

from context_asm.decode import generate
from context_asm.sessions import Sessions


def add(commands):
    def command(name, help_text):
        p = commands.add_parser(name, help=help_text)
        p.set_defaults(session_command=True)
        p.add_argument("--store", type=Path, default=os.environ.get("CTX_SESSIONS", ".ctx-sessions"))
        return p

    for cmd in ("run", "resume"):
        p = command(cmd, "generate a new session" if cmd == "run" else "continue a suspended session")
        if cmd == "run":
            p.add_argument("model", type=Path)
            p.add_argument("--session", dest="name", required=True)
            p.add_argument("--prompt", help="default: read the entire prompt from stdin")
            p.add_argument("--context", type=int, default=512)
            p.add_argument("--seed", type=int, default=1)
            p.add_argument("--temperature", type=float, default=0)
            p.add_argument("--top-k", type=int, default=40)
            p.add_argument("--repeat", type=float, default=1.0)
            p.add_argument("--grammar", type=Path, help="GBNF file with a root rule")
            p.add_argument("--no-save", action="store_true", help="uninterrupted reference run")
        else:
            p.add_argument("name", nargs="?", help="default: checked-out session")
            p.add_argument("--model", type=Path, required=True)
        p.add_argument("--tokens", type=int, default=64, help="new tokens this invocation")
        p.add_argument("--every", type=int, default=0, help="publish every N tokens and on exit")
        p.add_argument("--stream", action="store_true", help="write decoded pieces to stderr")
        p.add_argument("--binary", type=Path, help="path to ctx-llama")
    for cmd, label in [
        ("snapshot", "pin the last committed state under a read-only name"),
        ("branch", "start a writable branch from a session or snapshot"),
        ("rollback", "reset a session to a compatible snapshot"),
        ("diff", "compare the changed pages in two saved sessions"),
    ]:
        p = command(cmd, label)
        p.add_argument("name")
        p.add_argument("target", help="snapshot name" if cmd in ("snapshot", "rollback") else "second name")
    for cmd, label in [
        ("suspend", "stop a running session after its next token"),
        ("checkout", "select the default session to resume"),
        ("delete", "forget the named head, preserving other branches"),
    ]:
        command(cmd, label).add_argument("name")
    command("verify-sessions", "check published sessions and snapshots without loading a model")
    command("list", "list saved and active sessions")
    monitor = command("sessions", "watch sessions; select, snapshot or suspend a session")
    monitor.add_argument("--once", action="store_true")
    for cmd in ("slot-save", "slot-restore"):
        p = command(cmd, "save or restore an idle local llama-server slot")
        p.add_argument("name")
        p.add_argument("--model", type=Path, required=True)
        p.add_argument("--slot-dir", type=Path, required=True, help="server --slot-save-path")
        p.add_argument("--slot", type=int, default=0)
        p.add_argument("--port", type=int, default=8080)
        p.add_argument("--config", default="", help="identity of extra engine options or adapters")
        if cmd == "slot-save":
            p.add_argument("--replace", action="store_true")
    command("receive", "receive a checkpoint over a trusted pipe")
    p = command("handoff", "pause generation and transfer missing pages")
    p.add_argument("name")
    dest = p.add_mutually_exclusive_group(required=True)
    dest.add_argument("--local", type=Path, help="destination session store")
    dest.add_argument("--to", help="SSH host running ctx")
    p.add_argument("--dest-store", help="session directory on the SSH host")
    p.add_argument("--as", dest="target")
    p.add_argument("--base", help="reuse pages of this destination session")
    p.add_argument("--move", action="store_true", help="delete source only after a durable ACK")


def run_decode(opts, store):
    settings = {}
    if opts.command == "run":
        prompt = opts.prompt if opts.prompt is not None else sys.stdin.read(65537)
        settings = dict(prompt=prompt, context=opts.context, seed=opts.seed,
                        temperature=opts.temperature, top_k=opts.top_k, repeat=opts.repeat,
                        grammar=opts.grammar.read_text() if opts.grammar else "",
                        save=not opts.no_save)
    stop = False

    def halt(*_):
        nonlocal stop
        stop = True

    def stream(position, token, piece):
        sys.stderr.buffer.write(piece)
        sys.stderr.buffer.flush()

    signal.signal(signal.SIGINT, halt)
    signal.signal(signal.SIGTERM, halt)
    return generate(store, opts.name or store.selected(), opts.model, steps=opts.tokens,
                    every=opts.every, on_token=stream if opts.stream else None,
                    stop=lambda: stop, binary=opts.binary, **settings)


def dispatch(opts):
    cmd = opts.command
    if cmd == "verify-sessions" and not opts.store.is_dir():
        raise ValueError("session store not found")
    store = Sessions(opts.store)
    if cmd == "verify-sessions":
        result = store.verify()
    elif cmd in ("run", "resume"):
        result = run_decode(opts, store)
    elif cmd == "sessions":
        from ctx_watch import watch
        return watch(store, opts.once)
    elif cmd == "list":
        result = store.list()
    elif cmd in ("slot-save", "slot-restore"):
        from context_asm.server import Slots
        server = Slots(store, opts.slot_dir, opts.model, port=opts.port, slot=opts.slot, config=opts.config)
        if cmd == "slot-save":
            result = server.save(opts.name, replace=opts.replace)
        else:
            result = server.restore(opts.name)
    elif cmd == "receive":
        from context_asm.migration import receive
        return receive(store, sys.stdin.buffer, sys.stdout.buffer)
    elif cmd == "handoff":
        from context_asm.migration import migrate
        if opts.local:
            if opts.dest_store or opts.local.resolve() == store.root.resolve():
                raise ValueError("specify a different --local directory")
            peer = [sys.executable, "-B", Path(__file__).with_name("ctx"), "receive", "--store", opts.local]
        else:
            if not opts.dest_store or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", opts.to):
                raise ValueError("expected SSH host and --dest-store")
            remote = shlex.join(["ctx", "receive", "--store", opts.dest_store])
            peer = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=15", "-oServerAliveInterval=15",
                    "-oServerAliveCountMax=3", opts.to, remote]
        result = migrate(store, opts.name, peer, target=opts.target, base=opts.base, move=opts.move)
    elif cmd in ("branch", "rollback", "snapshot", "diff"):
        result = getattr(store, cmd)(opts.name, opts.target)
    else:
        getattr(store, cmd)(opts.name)
        result = {"name": opts.name, "action": cmd}
    print(json.dumps(result, ensure_ascii=False))
