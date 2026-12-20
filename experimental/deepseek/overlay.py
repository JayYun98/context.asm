"""Adapt only the extracted, pinned Maya build tree."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
ds = root / "src" / "ds4"
here = Path(__file__).parent


def replace(src, old, new):
    if src.count(old) != 1:
        sys.exit(f"unexpected Maya source near {old!r}")
    return src.replace(old, new)


def original(name, backup):
    path = root / backup
    if not path.exists():
        path.write_bytes((ds / name).read_bytes())
    return path.read_text()


def write(name, body):
    path = ds / name
    if not path.exists() or path.read_text() != body:
        path.write_text(body)


includes = '#include "pager.hpp"\n#include "range_guard.hpp"\n'
store = original("ds4_store.hpp", "store.orig")
a = store.index("    void reader() {")
b = store.index("    Cfg cfg_;", a)
reader = (here / "reader.inc").read_text()
write("ds4_store.hpp", includes + store[:a] + reader + "\n" + store[b:])

engram = original("ds4_engram_io.hpp", "engram.orig")
write("ds4_engram_io.hpp", includes + replace(
    engram, "os::pread_full(f, r.dst, r.n, r.off)",
    "(ctx::ranges::need(int(f), r.off, r.n) && ctx::row(int(f), r.dst, r.n, r.off))"))

os_h = original("ds4_os.hpp", "os.orig")
for name in ("pread_direct", "pread_par", "pread_full"):
    sig = f"inline bool {name}(fd_t f, void* dst, uint64_t n, uint64_t off) {{"
    os_h = replace(os_h, sig, sig + """
#ifdef CTX_DS41_RANGES
    if (!ctx::ranges::need(int(f), off, n)) return false;
#endif""")
write("ds4_os.hpp", '#ifdef CTX_DS41_RANGES\n#include "range_guard.hpp"\n#endif\n' + os_h)

model = original("ds4_model.cu", "model.orig")
assign = "m = {(uint8_t*) p, (size_t) size};"
model = replace(model, assign, """
#ifdef CTX_DS41_RANGES
            if (!ctx::ranges::protect(int(fds[(size_t) file]), p, size)) {
                os::unmap((uint8_t*) p, (size_t) size);
                return nullptr;
            }
#endif
            """ + assign)
entry = """    void cpu_experts(const Layer& l, const float* x, const std::vector<Ent>& ents, size_t ldx = 0,
                     const int* ord = nullptr) {
"""
model = replace(model, entry, entry + (here / "cpu_range.inc").read_text())
failed = "if (!b.ok[i]) {   // (a failed read:"
model = replace(model, failed, "if (!b.ok[i]) ctx::ranges::fail();\n                    " + failed)
write("ds4_model.cu", model)
write("ds4_main.cpp", '#include "runner.cpp"\n')
