#!/bin/sh
set -eu
if [ ! -x ./qwen35 ] || [ ! -x ./q4trace ]; then
  echo "Run in the prepared scratch directory with qwen35 and q4trace." >&2
  exit 2
fi
if ! command -v curl >/dev/null || ! command -v python3 >/dev/null; then
 export DEBIAN_FRONTEND=noninteractive
 apt-get update -qq
 apt-get install -yqq curl ca-certificates python3
fi
get() {
 if ! test -f "$1"; then
  echo "start $1 $(date -u +%T)"
  curl --retry 3 --retry-delay 2 --connect-timeout 15 --speed-limit 100000 --speed-time 60 -fsSL -C - "$2" -o "$1.part"
  printf '%s  %s\n' "$3" "$1.part" | sha256sum -c -
  mv "$1.part" "$1"
  echo "ready $1 $(date -u +%T)"
 fi
}
hf=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS
shf=https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/7075570aadec5c33168c9295521d032bc2b83c48/Qwen4-35B-A3B
get main.gguf "$hf-00001-of-00002.gguf" 9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832 &
x=$!
get ple.gguf "$hf-00002-of-00002.gguf" 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 &
y=$!
get engine.tgz https://github.com/Niko1221/Strata/releases/download/v0.2.30/strata-q4-lite-0.1.79-linux-x86_64-cuda-cuda13.tar.gz 86058b4f6d539ec4996482e623a42451b4be27dc43c04ed0eeecd0d0033b90a6 &
z=$!
wait "$z"
mkdir -p engine
tar -xzf engine.tgz -C engine
get ultra.strata "$shf-Ultra.strata" 63c6473c4e561457590e9b209ad6b0366011a60fdec12f6d74781e2bb2205438 &
u=$!
wait "$x"
wait "$y"
get ple8.gguf "$shf-PLE-Q8_0.gguf" d40e5a44c5859d1a9c215c219feb1108d212898f8f3b74565703e3147d7bbf56
wait "$u"
echo complete
