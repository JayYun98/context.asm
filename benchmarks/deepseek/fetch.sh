#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=${1:?pass a dedicated directory for UD-Q2_K_XL}
mkdir -p "$dir"
cd "$dir"
base=https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/d84dcdef7b153330554f89c54070152486b12b8f/UD-Q2_K_XL
while read -r hash file; do
    echo "$base/$file"
    echo "  out=$file"
    echo "  checksum=sha-256=$hash"
done < "$here/SHA256SUMS" |
    aria2c -i - -c -j 5 -s 6 -x 6 -k 16M --file-allocation=none --check-integrity=true \
        --auto-file-renaming=false --max-tries=10 --retry-wait=5 --summary-interval=30 \
        --console-log-level=warn --show-console-readout=false --download-result=full
