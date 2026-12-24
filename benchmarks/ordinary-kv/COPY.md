# Remove the extra copy on paged puts and RAM matches

A paged `cc_put` used to assemble all the bytes into a v1 record before
interning its pages. A paged `cc_match` used to assemble the payload even
when a complete run was already resident. Now a put consumes the caller's
slices before returning and a match can copy a contiguous resident span
straight to the caller. Fallible capture callbacks, portable records,
non-contiguous runs and device-backed lookups retain their validation
paths. The public ABI and the catalog format stay at v1.

## Same driver, five alternating trials

[Build the driver](README.md#build-and-run) first with the parent library
(`fb6ad19` core), then with the change. Use separate build trees. Pass
`--baseline-context /path/to/parent/ordinary --single-cut --percent 0 --catalog --trials 5`
to both the runner and reporter. Same six-vCPU Ubuntu guest under Rosetta
as the baseline. Measured through the public API with full byte checks,
including two new worker processes per case. Each table cell reports the
median [min, max] in milliseconds for 5 observations, except peak process
RSS (maximum, MiB, including generated input and caller output).

| MiB | Full write before | Full write after | Live restore before | Live restore after | Write worker peak before → after |
|---:|---:|---:|---:|---:|---:|
|128|215 [202,246]|158 [148,200]|76 [72,77]|37 [36,39]|517 → 389|
|512|775 [680,874]|522 [447,591]|302 [282,308]|148 [140,159]|2054 → 1542|
|1024|1635 [1519,1762]|1136 [949,1430]|618 [560,620]|300 [275,304]|4103 → 3079|

At 1 GiB median live CPU dropped from 618 to 300 ms, with zero block reads.
Full write CPU fell from 1,310 to 849 ms with 1,024.25 MiB written in both
cases. One state dropped out of peak RSS. The full write still pays page
interning, data I/O and catalog publication. This change alone did not
eliminate staging when a worker reopened a file.

## Separate kvpack cross-check

Three more trials of the [single-cut protocol](README.md#what-the-numbers-mean)
on this revision used the pinned kvpack plain-mode store. All 216 worker
records passed. At 1 GiB full write was 1,489 [1188,1495] vs 6,452
[6138,7174] ms, live restore 294 [280,301] vs 1,428 [1415,1496] ms.
The context.asm worker still peaked higher (3,079 vs 2,190 MiB). These
numbers compare the specific configured operations; kvpack verifies an
authenticated restore plan with four workers, while a context.asm RAM hit
copies an already resident state. They do not establish equivalent
durability, platform-independent performance or faster inference.
