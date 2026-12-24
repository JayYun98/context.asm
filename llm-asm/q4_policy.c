/* Optional policy for one pinned, synchronous prefix worker. */
#include "paged.h"

static struct {
    cc_tier_costs read;
    uint64_t hits, write, retain;
} price;

int q4_read_costs(const char *const *argv) {
    if (price.read.token) return 0;
    uint64_t n[6] = {0};
    for (unsigned i = 0; i < 6; ++i) {
        const unsigned char *s = (const void *)argv[i];
        if (!*s) return 0;
        for (; *s; ++s) {
            unsigned digit = *s - '0';
            if (digit > 9 || (n[i] = n[i] * 10 + digit) > UINT32_MAX) return 0;
        }
    }
    if (!n[2]) return 0;
    price.read = (cc_tier_costs){n[0], 0, n[1], n[2]};
    price.hits = n[3];
    price.write = n[4];
    price.retain = n[5];
    return 1;
}

typedef struct {
    uint64_t tokens, save;
} Decision;

Decision q4_choose(cc_cache *cache, const uint32_t *ids, uint64_t limit,
                   uint64_t target, uint64_t bytes, uint64_t chunk) {
    cc_span key = {ids, target};
    cc_prefix_plan best;
    if (cc_tier_set_costs(cache, &price.read) ||
        cc_tier_plan_prefix(cache, key, limit, chunk, &best) < 0)
        return (Decision){0, 0};

    /* The suffix past target is common to every candidate. New cuts fit
       in RAM. Charge all payload pages before discovering possible sharing. */
    uint64_t pages = (bytes + 65535) / 65536;
    uint64_t restore = pages * price.read.ram;
    typedef unsigned __int128 Cost;
    /* A valid target hit goes straight to the suffix. If validation fails,
       this worker runs cold and the same bad key would win again on retry. */
    int repair = best.tokens == target;
    uint64_t baseline = repair ? best.cold : best.total;
    int save = restore < baseline &&
               (Cost)(baseline - restore) * price.hits >
               (Cost)pages * (price.write + price.retain) &&
               (repair || cc_key_size(cache, key) == 0);
    return (Decision){best.tokens, save};
}
