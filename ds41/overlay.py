"""Replace the model's paging queue and CLI in the isolated, pinned build tree."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
ds = root / "src" / "ds4"
store = (root / "store.orig").read_text()
a = store.index("    void reader() {")
b = store.index("    Cfg cfg_;", a)
reader = Path(__file__).with_name("reader.inc").read_text()
updated = '#include "pager.hpp"\n' + store[:a] + reader + "\n" + store[b:]
engram = (root / "engram.orig").read_text()
pattern = "os::pread_full(f, r.dst, r.n, r.off)"
if engram.count(pattern) != 1:
    sys.exit("unexpected Engram reader")
engram = '#include "pager.hpp"\n' + engram.replace(pattern, "ctx::row(int(f), r.dst, r.n, r.off)")
for f, body in [(ds / "ds4_store.hpp", updated), (ds / "ds4_engram_io.hpp", engram),
                (ds / "ds4_main.cpp", '#include "runner.cpp"\n')]:
    if not f.exists() or f.read_text() != body:
        f.write_text(body)
