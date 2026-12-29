# Partial indexed readback on one 4090

**Less traffic, no consistent end-to-end win.** Against the default
region adapter, partial capture reduced save DMA by 19.9% on switch and
12.8% on coding. The paired differences in summed TTFT changed sign on
both traces. Keep full history comparison by default. Neither skipping
the comparison nor using streaming stores is safe to recommend as a
general latency improvement from these three rounds.

## Uninstrumented timings

All values in ms. Each round is one sum over 12 switch or 9 coding
requests. Median is across sums. The last two columns pool 36 or 27
request TTFTs; the sample is too small to estimate production tails.

| Trace / mode | R1 | R2 | R3 | Median | p50 | p95 |
|---|---:|---:|---:|---:|---:|---:|
| Switch / copy | 2144.64 | 2172.35 | 2124.16 | 2144.64 | 157.88 | 388.09 |
| Switch / partial | 2109.79 | 2156.47 | 2138.22 | 2138.22 | 155.51 | 379.01 |
| Switch / stream | 2149.48 | 2306.62 | 2068.39 | 2149.48 | 153.34 | 380.07 |
| Switch / policy | 1814.57 | 1826.39 | 1840.34 | 1826.39 | 105.28 | 385.40 |
| Coding / copy | 3372.40 | 3350.53 | 3375.03 | 3372.40 | 362.26 | 613.68 |
| Coding / partial | 3351.43 | 3379.64 | 3327.71 | 3351.43 | 358.61 | 600.83 |
| Coding / stream | 3340.52 | 3332.47 | 3345.74 | 3340.52 | 358.40 | 597.98 |

Cold sums were 2,904.06 ms on switch and 3,901.40 ms on coding.
The combined partial + stream build beat copy on coding by 18–32 ms
in all three rounds, but lost to partial alone in round three and lost to
copy on two switch rounds. Only the scripted policy consistently avoided
large costs on switch (median sum 14.8% below copy). File allocation
for copy, partial and stream was unchanged at 426.35 MiB on switch and
559.66 MiB on coding.

The 35 trials included 12 audits with 513 delivered token IDs including
the controls, and 75 full device readbacks. All ID, piece, byte, save
and hit checks passed. All three extensions on the coding trace were
appends. One short run on one host cannot establish a general speedup.

## What limited performance

One instrumented trial per cell, summed milliseconds. Capture is device
readback for saves, not the diagnostic read after a restore. Match includes
page lookup, loading and host staging. Put includes synchronous publication.
Neither host timestamps nor the 200 ms device samples are kernel timings.

| Trace / mode | Save DMA MiB | Capture | Put | Match | Restore |
|---|---:|---:|---:|---:|---:|
| Switch / copy | 523.59 | 61.68 | 470.37 | 718.24 | 89.41 |
| Switch / partial | 419.53 | 42.91 | 486.21 | 709.41 | 80.16 |
| Switch / stream | 419.53 | 58.70 | 437.68 | 684.37 | 95.50 |
| Switch / policy | 207.125 | 13.47 | 224.77 | 379.38 | 73.76 |
| Coding / copy | 632.94 | 79.45 | 607.20 | 573.29 | 60.82 |
| Coding / partial | 552.00 | 65.60 | 604.46 | 578.62 | 56.82 |
| Coding / stream | 552.00 | 67.16 | 603.99 | 615.20 | 43.92 |

Each admitted save still transfers 66,158,592 fixed bytes. Partial
skips 23,680 bytes per restored token on extension only: 4,608 tokens
across two switch extensions, 3,584 across three coding extensions.
It also avoids comparing skipped bytes on the host. The diagnostic counts
submitted payload bytes, not PCIe protocol traffic. The same number of DMA
calls still wait individually. No transfer is skipped during restore.

Match and put dominate the measured cache operations. Streaming stores
target only the staging part of match, and did not consistently lower it.
The selective rule avoids entire saves but recomputes some prefixes.
It was chosen to exercise a scripted boundary, not fitted to the coding
sessions. A useful next measurement would split loading, staging, hashing
and sync time before changing admission or the page store.

## Conditions

One RTX 4090 (24,564 MiB, driver 610.57.04), Qwen4-35B-A3B UD-IQ4_XS
plus PLE, llm.asm `27dd4b6`, FP16 KV, greedy, MTP off, 512-token chunks,
4,096 positions. Only host checkpoints are enabled. Two full states fit in
the RAM budget and eight keys on disk. Each trial uses a new store and
two engine processes. The second process reopens the store. Files may hit
the OS cache. These are not measurements of physical SSD reads.

* **Switch** uses the [12-request sequence and prices](QSA.md).
  Copy reads the full child and checks the preserved history before
  appending. Partial trusts the pinned kernel's append-only history and
  reads the new rows. Stream adds non-temporal host stores on restore.
  Policy adds selective saving to partial, without streaming stores.
* **Coding** uses [pinned public histories](../calibration/README.md#source-and-split).
  [The exporter](agent_inputs.py) preserves content and joins role and
  content with newlines, without a chat template. A, B and C use the
  first two messages of Matplotlib, Seaborn and Flask, respectively.
  X, Y and Z use the first six. This keeps entire messages including tool
  output, unlike the CPU projection. Commands are text. Recorded inputs
  are reused regardless of model output. The cross-project interleaving
  and reload are imposed, not observed. This is not a test of task success.
  The unpriced worker sees ABCXYZ, then a new worker sees XYZ.
  Prompt sizes were 1,723 / 1,485 / 1,272 / 3,118 / 3,036 / 2,386;
  hits were 0 / 0 / 0 / 1,536 / 1,024 / 1,024 then 3,072 / 2,560 / 2,048.

The audit compares every saved payload by token key after reopening to
a whole-save run. Every restore reads back all device regions, including
history. Greedy IDs and pieces must equal the cache-off control. A separate
switch audit cancels X after its first token, then completes the sequence.
Timed runs check pieces and the hit vector without instrumentation.
The sum of request TTFTs includes synchronous save work. Model load,
warmup, subsequent tokens, closing and offline comparison are excluded.
The order rotates copy/partial/stream, partial/stream/copy, stream/copy/partial.
Policy runs last on switch only. Cold runs once per trace.

## Reproduce

Follow [prefix setup](../../llm-asm/regions.md#indexed-prefix-controller)
and [the weights and domain instructions](QSA.md). From the repository
root on x86-64 Linux, set MODEL and PLE to the pinned files.

```sh
make paged
python3 -B benchmarks/calibration/agent_replay.py --fetch
python3 -B benchmarks/qwen4/agent_inputs.py >build/agent.json
for a in 0 1; do
    opts="Q4_PROFILE=prefix Q4_PAGED=1 Q4_QSA=1 Q4_AUDIT=$a"
    make -C llm-asm $opts all
    make -C llm-asm -f regions.mk $opts all
    make -C llm-asm -f regions.mk $opts Q4_PARTIAL=1 all
    make -C llm-asm -f regions.mk $opts Q4_PARTIAL=1 Q4_STREAM=1 all
done
export PYTHONPATH="$PWD/bindings/python"
export TMPDIR="$PWD/build"
python3 -B benchmarks/qwen4/partial.py build/results --model "$MODEL" --ple "$PLE" --agent build/agent.json --gpu 0
```

Use an empty destination path that does not already exist. Each JSON
has one trial. In the audit, sum `rows[].capture_bytes` to count submitted
device-to-host bytes. For timed trials sum `rows[].ttft_us` per trial,
then take the median of the three sums. Pool individual TTFTs within the
same trace and mode for nearest-rank p95. Do not include the audit.
