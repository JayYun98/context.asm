/* Only the probe binary wraps the real store. '!' exercises rejection
   after the controller has restored and extended a valid parent. */
#include "paged.h"
#include "paged/platform.h"

int64_t __real_cc_capture_regions(cc_cache *, cc_span, cc_span, const cc_region *, uint64_t);

int64_t __wrap_cc_capture_regions(cc_cache *cache, cc_span parent, cc_span child,
                                  const cc_region *regions, uint64_t count) {
    int64_t report[4] = {0, count, 0, 0};
    for (uint64_t i = 0; i < count; ++i) {
        if (regions[i].op != CC_REGION_APPEND) continue;
        ++report[2];
        report[3] += regions[i].bytes;
    }
    if (parent.ids[0] == '!') child.count = parent.count;
    report[0] = __real_cc_capture_regions(cache, parent, child, regions, count);
    os(__NR_write, 2, (long)report, sizeof(report), 0, 0, 0);
    return report[0];
}
