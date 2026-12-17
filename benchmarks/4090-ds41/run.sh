#!/usr/bin/env bash
# Launch from the directory containing weights, app, stock, ctx, s5, llbuild and maya.
set -euo pipefail
bench=app/benchmarks/4090-ds41
out=${1:?new results directory}
mkdir "$out"
(cd weights
 sha256sum -c "../$bench/SHA256SUMS") > "$out/verified.txt"
diff -u <(awk '{print $2}' "$bench/SHA256SUMS") <(find weights -maxdepth 1 -name '*.gguf' -printf '%f\n' | sort)
python3 maya/tools/ds4/pack_gguf.py --model weights --out pack > "$out/pack.log"
venv/bin/python "$bench/prompts.py" maya pack > prompts.json
cp prompts.json "$out"
{
    date -u
    uname -srmo
    uptime
    nproc
    lscpu | grep -E 'Model name|NUMA|Socket|Thread|Core'
    cat /sys/fs/cgroup/{memory.max,cpu.max}
    lsblk -dn -o NAME,MAJ:MIN,MODEL,SIZE,ROTA | grep nvme
    df -B1 .
    nvcc --version
    nvidia-smi --query-gpu=name,pci.bus_id,memory.total,power.limit,driver_version --format=csv
    for tree in maya llama app/build/strata-old; do git -C "$tree" rev-parse HEAD; done
    sha256sum ctx/context-ds41 stock/maya-ds4 llbuild/llama-ds41 app/build/strata-dsv41-sm89/strata-dsv41 \
        s5/strata-dsv41 maya/data/expert-profile-ds4.bin prompts.json
} > "$out/environment.txt"
sh "$bench/strata.sh" --verified --cuda weights pack > "$out/stock-strata.log" 2>&1
for engine in context maya llama strata-q5 cache; do
    echo "$engine"
    date -u
    # Remove file-cache advantage from checksum verification and previous engines.
    python3 - <<'PY'
import os, glob
for f in glob.glob('weights/*.gguf'):
    with open(f, "rb") as fp:
        os.posix_fadvise(fp.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
PY
    nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm \
        --format=csv,nounits -l 2 > "$out/$engine.gpu.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
    rc=0
    timeout 1200 python3 -u "$bench/bench.py" "$out" "$engine" || rc=$?
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" || true
    trap - EXIT
    echo "$rc" > "$out/$engine.exit"
done
python3 "$bench/compare.py" "$out"
