# Local Metal replay

This optional test uses two processes. On macOS, Metal blits pages into and out of a private buffer using a shared staging buffer. On Linux x86-64, the same `cc_set_device` API used by other clients talks to it over stdin/stdout. No network listener. This checks placement and bytes, **not** device bandwidth or GPU inference.

On Linux, with the checkout and the [CPU driver](../../llama-cpp/README.md) in a running Docker container:

```sh
make paged
cc -O2 -I. -Wall -Wextra -Werror tests/metal/roundtrip.c build/libcontext-paged.a -o build/metal-roundtrip
```

On the Mac, in the same revision:

```sh
mkdir -p build/p21-local
xcrun clang -O2 -fobjc-arc -fmodules -Wall -Wextra -Werror tests/metal/blit.m \
  -framework Metal -framework Foundation -o build/p21-local/metal-blit
python3 tests/metal/replay.py --container NAME --repo /work/repo \
  build/ctx-llama /path/inside/container/to/model.gguf
```

The Linux client generates 64 greedy tokens with caching off, then captures the same prompt. It imports the complete v1 record, flushes and closes the store, reopens, then reads from file, RAM and the Metal mirror. Every export must equal the original file. A **new** process must be able to use the device export and generate all 64 reference IDs. The temporary directory is removed at exit. All binary traffic stays on the pipes; the receipt is printed to stderr.
