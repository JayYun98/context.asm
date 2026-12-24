# Restore into free page frames

After the [RAM optimization](COPY.md), a fresh worker still assembled the
whole state in scratch, copied it into RAM for retention, then copied it out.
This path dominated the memory peak at restart.

For a single run of distinct cold pages, the page store now reads directly
into their eventual frames if they all fit in **free** RAM and no device is
attached. It checks every page before it links any frame into the LRU or
exposes a pointer. A damaged tail discards the tentative run. Entries already
in RAM remain usable. Mixed, fragmented, duplicate, over-budget and device
cases use the existing fallback. Portable exports still build a record.

## Five paired trials

Same [ordinary KV workload](README.md#build-and-run), using `--single-cut
--percent 0 --catalog --trials 5 --baseline-context /path/to/previous/ordinary`
on the run and the report. The only library delta was the new reopen path.
Elapsed ms from lookup through validation, admission and copy into an
existing output buffer; open and byte comparison are separate. Medians
[min, max]. Peak MiB is the maximum process VmHWM including input, output
and library, not a new cache capacity.

| State MiB | Warm before | Warm after | Advised before | Advised after | Peak before → after MiB |
|---:|---:|---:|---:|---:|---:|
| 128 | 130 [129,136] | 75 [73,78] | 148 [146,190] | 92 [89,97] | 517 → 389 |
| 512 | 491 [485,514] | 274 [266,284] | 570 [556,711] | 347 [334,356] | 2054 → 1542 |
| 1024 | 992 [984,1017] | 562 [542,566] | 1133 [1109,1362] | 702 [687,711] | 4103 → 3079 |

At 1 GiB, both warm cases had zero guest block reads. After per-file
eviction advice each read 1,024 MiB. Warm process CPU fell from 992 to
562 ms. The extra full buffer and copy were avoidable even with the same
read volume. Live restore varied within the same range (299 vs 294 ms
median). This is guest storage with x86-64 translation, not a physical
NVMe benchmark or a measurement of GPU prefill.

[Disk regression](../../tests/test_paged_disk.c) damages a short last page,
checks unchanged output and RAM residency, repairs it and verifies a file
borrow followed by a RAM match without another read.
