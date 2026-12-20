# Strata cannot read the original 1214 UD-Q2_K_XL Engram

Record **unsupported** for this comparison. Neither Strata version can
generate from these seven shards. There is no Strata throughput or parity result.

The [December 20 diagnostic](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-ds41/diagnostic-2026-12-20/checks.log) found an earlier
blocker with the original 1214 tensor metadata. Both the stock CUDA executable
and the Q5_K backport rejected layer 0's IQ2_XS gate/up and MXFP4 down
combination before serving. The isolated stock Engram check below separately
rejected Q5_K. The mixed expert error is not a Q5_K test result.

## Reproduce the loader refusal

From the context.asm root, set `MODEL` to the directory containing the seven
GGUFs and `PACK` to the same raw pack used by Maya. Use the original shard 7.
Maya's setup replaces it with Q6_K tables. The
[1214 manifest](https://github.com/mw00/project-maya/blob/e625ac9a3438a1bc647d616028f574f738eb926e/tools/ds4/download_1214.json#L283-L316)
identifies the original as Q5_K. Its seven Unsloth hashes at
`d84dcdef7b153330554f89c54070152486b12b8f` match [SHA256SUMS](SHA256SUMS).

```sh
# Once, if the pinned source is absent:
git clone --depth 1 --branch v0.2.13 https://github.com/Niko1221/Strata.git build/strata-old

# Host check. Omit "$PACK" to make a temporary index with Strata's packer.
sh benchmarks/4090-ds41/strata.sh "$MODEL" "$PACK"

# Full CUDA loader on the 4090, after the host check or run.sh verified the same files:
sh benchmarks/4090-ds41/strata.sh --verified --cuda "$MODEL" "$PACK"
```

Set `STRATA_SRC` for a checkout elsewhere. The script checks commit
`d2f096475817d4666c364c820b0ca830f751cfc5`. Use `--verified` only after
the seven checksums passed. Both modes inspect the GGUF header and check
the pack's file list and Engram rows. Neither copies nor converts weights.

- `host-guard` requires Python 3 and C++17. It compiles the unmodified
  `Pack`, `Geo` and Engram type check from the pinned CUDA source in isolation.
  It maps the files read-only and skips GPU allocation.
- `cuda-serve` requires CMake 3.24+, a CUDA development toolkit and a compatible
  C++ compiler. It builds the stock `strata-dsv41` target for SM 89 with bundled
  ggml and starts `--serve` on device 0 with context 4096, all six routed
  experts per token and no drafter.
  The CMake project reports 0.1.59. Identify the binary by its build ID.

The probe exits 0 only for this engine diagnostic with exit code 2 before
`READY`. Any other outcome, including OOM, is inconclusive.

```text
ds4: Engram layer <id>: engram.embed.weight type Q5_K is not one the Engram reader handles (MXFP8, Q6_K, IQ4_NL)
```

## Why generation cannot start

The [packer](https://github.com/Niko1221/Strata/blob/d2f096475817d4666c364c820b0ca830f751cfc5/tools/dsv41/pack_gguf.py#L311-L329)
splits `per_layer_token_embd.weight` by offset and preserves its type.
The [CUDA loader](https://github.com/Niko1221/Strata/blob/d2f096475817d4666c364c820b0ca830f751cfc5/src/dsv41/ds4_model.cu#L3447-L3472)
accepts MXFP8, Q6_K, IQ4_NL or legacy FP8 with a separate scale tensor.
Q5_K dense matrix support does not extend to this reader.
[Model loading precedes serving](https://github.com/Niko1221/Strata/blob/d2f096475817d4666c364c820b0ca830f751cfc5/src/dsv41/ds4_main.cpp#L2602-L2629),
so `--pack-info` cannot demonstrate support and no greedy `GEN` request runs.

The local host check reproduced the refusal on synthetic seven-shard GGUFs
indexed by both packers. A Q6_K control passed the isolated loader check.
This verifies the type check only. The real model and full CUDA launch require
the commands above.

The [v0.2.33 checkout](https://github.com/Niko1221/Strata/blob/4f07a6b1821ddb9f367ed113d68341d7761b1ceb/docs/DEEPSEEK41.md)
names v0.2.13 as the last release with DeepSeek support. Run
`python3 -B build/strata/terminal/setup.py --family deepseek41 --check` to
reproduce the newer version's refusal before model loading (exit 2).
