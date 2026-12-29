#!/usr/bin/env bash
# Run in a fresh disposable source tree for ONE variant (see HOST.md).
set -euo pipefail
name=${1:?expected full, base, batch, direct, runs, prior, fill, overlap or minN}
root=${2:?absolute output directory}
here=$(cd "$(dirname "$0")" && pwd)
[[ "$root" = /* && -d llm-asm/build/upstream-prefix && ! -e build &&
    ! -e llm-asm/context.domain ]] || {
    echo "Use a new tree with only the patched prefix source installed" >&2
    exit 1
}
mkdir -p "$root"/bin/{real,mock}
python3 -c 'import hashlib;open("llm-asm/context.domain","wb").write(hashlib.sha256(open("llm-asm/prefix.patch","rb").read()+b"27dd4b6:unsloth/3260a77d6f04ad2a5b227b1915b6a1d148140fad:iq4_xs:fp16:sm86:qsa:512:4096:greedy:no-mtp:private-trial").digest())'
if [[ $name = full ]]; then
    make -s paged
    for a in 0 1;do
     suffix=""
     if [ "$a" = 1 ];then suffix=-audit;fi
     opts="Q4_PROFILE=prefix Q4_QSA=1 Q4_PAGED=1 Q4_AUDIT=$a"
     make -s -C llm-asm $opts FIXTURE=1 build/prefix-paged-fixture-2-qsa$suffix/mock
     make -s -C llm-asm $opts all
     cp llm-asm/build/prefix-paged-fixture-2-qsa$suffix/mock "$root"/bin/mock/full$suffix
     cp llm-asm/build/prefix-paged-2-qsa$suffix/qwen35 "$root"/bin/real/full$suffix
    done
    exit 0
fi
case "$name" in
    base|batch|direct|runs|prior|fill|overlap) ;;
    min*) [[ $name =~ ^min[1-9][0-9]*$ ]] || exit 2 ;;
    *) exit 2 ;;
esac
extra=""
opts="Q4_PROFILE=prefix Q4_QSA=1 Q4_PARTIAL=1"
suffix=""
if [[ $name != base && $name != batch ]];then
  opts="$opts Q4_DIRECT=1"
  suffix="-direct"
  extra="-DQ4_DIRECT -DQ4_AUDIT"
fi
if [[ $name = overlap || $name = min* ]]; then
  opts="$opts Q4_OVERLAP=1"
  suffix="$suffix-overlap"
  if [[ $name = min* ]]; then
    opts="$opts Q4_OVERLAP_MIN=${name#min}"
    suffix="$suffix-$name"
  fi
fi
cc=gcc
if [[ $name = direct ]];then cc="gcc -DPC_STAGE_WINDOW=1";fi
make -s CC="$cc" paged
for audit in 0 1;do
  tag=""
  if [ $audit = 1 ];then
    tag=-audit
    make -sB CC="$cc -include ${here}/host_profile.h" build/paged-store.o build/paged-storage.o
    make -s build/libcontext-paged.a
    obj=llm-asm/build/q4-adapter.o
    if [ -n "$suffix" ];then obj=llm-asm/build/q4-adapter-direct-audit.o;fi
    gcc -I. -D_GNU_SOURCE -ffreestanding -fno-builtin -fno-stack-protector -std=c11 -O3 -Wall -Wextra -Werror $extra -c "$here/host_adapter.c" -o "$obj"
  fi
  make -s -C llm-asm -f regions.mk $opts Q4_AUDIT=$audit FIXTURE=1 build/regions-prefix-fixture-qsa-partial$suffix$tag/mock
  make -s -C llm-asm -f regions.mk $opts Q4_AUDIT=$audit all
  cp llm-asm/build/regions-prefix-qsa-partial$suffix$tag/qwen35 "$root/bin/real/$name$tag"
  cp llm-asm/build/regions-prefix-fixture-qsa-partial$suffix$tag/mock "$root/bin/mock/$name$tag"
done
