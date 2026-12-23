"""Deterministic pressure/restart oracle for real paged group writes."""
from collections import OrderedDict
import errno
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import sys

from context_asm import Cache, Config


def check(value, message):
    if not value:
        raise AssertionError(message)


def pages(items, unit):
    return {data[p:p + unit] for data in items.values() for p in range(0, len(data), unit)}


def exercise(path, steps, seed, slots, capacity, ram):
    rng = random.Random(seed)
    unit = 4096
    config = Config(slots, 96 * unit, unit, ram * unit, capacity * unit)
    domain = rng.randbytes(32)
    shared = [rng.randbytes(unit) for _ in range(6)]
    keys = [tuple([i] + [i % 4] * rng.choice([0, 7, 10, 50, 96])) for i in range(slots * 3)]
    live = OrderedDict()
    saved = rejected = reads = evicted = generations = opened = touches = 0
    committed_order = ()

    def payload():
        bodies = [rng.choice(shared) if rng.random() < .65 else rng.randbytes(unit)
                  for _ in range(rng.choice([0, 1, 2, 3, 6, 20, 31]))]
        tail = rng.choice([b"", rng.randbytes(7), rng.randbytes(unit - 1)])
        return b"".join(bodies) + tail or b"!"

    while saved + rejected < steps:
        with Cache(domain, path, config) as db:
            opened += 1
            previous_evictions = evicted
            for _ in range(min(17, steps - saved - rejected)):
                if live and rng.random() < .5:
                    key = rng.choice(list(live))
                    check(db.match(key, exact=True).payload == live[key], "wrong in-process bytes")
                    live.move_to_end(key)
                    touches += 1
                batch = {key: payload() for key in rng.sample(keys, rng.randint(1, min(8, slots)))}
                if len(batch) > 1 and rng.random() < .25:
                    batch[next(iter(batch))] = next(reversed(batch.values()))
                admissible = len(pages(batch, unit)) <= capacity
                try:
                    db.put_many(list(batch.items()))
                except OSError as err:
                    check(not admissible and err.errno == errno.ENOSPC,
                          f"unexpected failure: {err}, seed={seed}")
                    rejected += 1
                else:
                    check(admissible, "accepted over-budget group")
                    for key in batch:
                        live.pop(key, None)
                    live.update(batch)
                    while len(live) > slots or len(pages(live, unit)) > capacity:
                        live.popitem(last=False)
                        evicted += 1
                    saved += 1
                    generations += 1
                    committed_order = tuple(live)
                sizes = {k: len(v) for k, v in live.items()}
                check(dict(db.entries()) == sizes, f"unexpected catalog at {seed}/{saved}/{rejected}")
                m = db.metrics()
                check(m["unique_pages"] == len(pages(live, unit)), "physical page count")
                check(m["evictions"] == evicted - previous_evictions, "unexpected eviction count")
                check(m["storage_bytes"] <= capacity * unit and m["ram_bytes"] <= ram * unit,
                      "payload quota exceeded")
        if live:
            with Cache.inspect(path) as reader:
                check(reader.generation == generations, "torn or extra generation")
                check(dict(reader.entries()) == {k: len(v) for k, v in live.items()},
                      "unexpected catalog after restart")
                for key, expected in live.items():
                    hit = reader.match(key, exact=True)
                    check(hit and hit.payload == expected, "payload mismatch")
                    reads += 1
        # Recency from a lookup is only persisted by a later publication.
        live = OrderedDict((key, live[key]) for key in committed_order)
    print(json.dumps(dict(seed=seed, slots=slots, capacity=capacity, ram=ram,
                          saved=saved, rejected=rejected, reads=reads, evicted=evicted,
                          touches=touches, reopened=opened - 1)), flush=True)


if __name__ == "__main__":
    for slots, capacity in [(1, 3), (4, 8), (13, 32), (32, 72), (128, 260)]:
        for ram in (0, min(3, capacity // 2), capacity):
            with TemporaryDirectory(dir=Path(sys.argv[1])) as tmp:
                exercise(tmp, int(sys.argv[2]), 42000 + slots * 1000 + ram, slots, capacity, ram)
