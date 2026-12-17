"""Create a separate Strata v0.2.13 source tree with only Q5_K Engram backported."""
from pathlib import Path
import subprocess
import sys

def archive(repo, rev, dest):
    dest.mkdir(parents=True)
    with subprocess.Popen(["git", "-C", repo, "archive", rev], stdout=subprocess.PIPE) as p:
        subprocess.run(["tar", "xf", "-", "-C", dest], stdin=p.stdout, check=True)
        if p.wait():
            sys.exit("git archive failed")


def replace(s, a, b):
    if s.count(a) != 1:
        sys.exit("unexpected upstream source: " + a)
    return s.replace(a, b)


old, maya, out = map(Path, sys.argv[1:])
archive(old, "d2f096475817d4666c364c820b0ca830f751cfc5", out)
ds = out / "src/dsv41"
m = ds / "ds4_model.cu"
s = m.read_text()
s = replace(s, 'if (tw->dtype == "Q6_K") {', 'if (tw->dtype == "Q5_K") {\n                    fmt = 4;\n                } else if (tw->dtype == "Q6_K") {')
s = replace(s, 'if (fmt == 1 && pk.eg_hd', 'if ((fmt == 1 || fmt == 4) && pk.eg_hd')
s = replace(s, 'q6k || iq4)', 'q6k || iq4 || fmt == 4)')
s = replace(s, 'q6k ? hd / 256 * 210 : hd / 32 * 18', 'iq4 ? hd / 32 * 18 : hd / 256 * (q6k ? 210 : 176)')
m.write_text(s)
# Project Maya MIT, already attributed in Strata's ds4_q6k.cuh and third_party/project-maya.
q = subprocess.check_output(["git", "-C", maya, "show",
    "e625ac9a3438a1bc647d616028f574f738eb926e:src/ds4/ds4_q6k.cuh"], text=True)
start = q.index("constexpr int kQ5kBytes")
device = q[start:q.index("\n}", start)+2]
h = ds / "ds4_q6k.cuh"
h.write_text(replace(h.read_text(), "constexpr int kQ6kBytes", device+"\n\nconstexpr int kQ6kBytes"))
k = ds / "ds4_kernels.cu"
s = k.read_text()
for address in ["rows + (size_t) r * hd", "rows"]:
    a = s.index("    if (fmt == 1)", s.index("__global__ void engram_dequant" +
                ("_tok" if address == "rows" else "") + "_kernel"))
    block = s[a:s.index("    if (fmt == 2)", a)]
    s = s[:a] + block.replace("fmt == 1", "fmt == 4").replace("Q6", "Q5").replace("q6", "q5") + s[a:]
k.write_text(s)
