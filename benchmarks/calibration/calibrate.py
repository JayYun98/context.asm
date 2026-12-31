"""Fit CPU chunk32 prices from switch trials and check an independent replay."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import ceil
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
import unicodedata
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "switch"))
import run as switch

PAGE = 65536
MIN_TRIALS = 5
COUNTERS = ("captures", "evictions", "read_bytes", "written_bytes", "reused_tokens",
            "ram_hits", "file_hits")
TRAIN = {"off", "last-cut", "one-slot", "multi", "file"}
STATIC = dict(ram=1, file=3, token=1000)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pages(size):
    return (size + PAGE - 1) // PAGE


def natural(*values):
    if any(type(n) is not int or not 0 <= n < 2**63 for n in values):
        raise ValueError("invalid counter, token or time")


def observations(workers, name, costs=None):
    for worker in workers:
        previous = Counter()
        elapsed = 0
        for r in worker["rows"]:
            n, k, src = r["prompt_tokens"], r["reused"], r["source"]
            saved, restored = r["saved_bytes"], r["restored_bytes"]
            target = (n - 1) // 32 * 32
            natural(n, k, saved, restored, r["lookup_us"], r["capture_us"], r["ttft_us"],
                    r["generation_us"], r["decode_us"], r["prefill_tokens"], *r["ids"])
            if (r["boundary"] != "chunk32" or r["target"] != target or k % 32 or
                    not 0 <= k <= target or n + switch.STEPS > 513 or
                    r["prefill_tokens"] != n - k or bool(restored) != bool(k) or
                    r["steps"] != switch.STEPS or len(r["ids"]) != switch.STEPS or
                    r["disk_status"] or r["prefetched"] or r["wait_us"] or r["submit_us"] or
                    r["ttft_us"] <= r["lookup_us"] + r["capture_us"] or
                    r["generation_us"] != r["ttft_us"] + r["decode_us"] or
                    not r["decode_us"] or r.get("synthetic") or r.get("cancelled")):
                raise ValueError(f"{name}: invalid chunk32 result or timing")
            elapsed += r["generation_us"]
            if name == "off":
                if src != "off" or k or saved or r["capture_us"] or "cache" in r:
                    raise ValueError("invalid control")
                yield r, Counter()
                continue
            cache = r["cache"]
            current = Counter({key: cache[key] for key in COUNTERS})
            delta = current.copy()
            delta.subtract(previous)
            previous = current
            natural(*current.values(), *delta.values(), cache["unique_pages"], cache["storage_bytes"])
            if (src not in ("cold", "ram", "file") or (src == "cold") != (k == 0) or
                    cache["shared_pages"] or cache["rejected"] or
                    cache["unique_pages"] * PAGE != cache["storage_bytes"] or
                    delta["evictions"] > delta["captures"] or
                    delta["reused_tokens"] != k or delta["ram_hits"] != (src == "ram") or
                    delta["file_hits"] != (src == "file") or
                    delta["read_bytes"] != (restored if src == "file" else 0) or
                    delta["written_bytes"] != saved or bool(delta["captures"]) != bool(saved) or
                    (saved and not r["capture_us"]) or (k and not r["lookup_us"])):
                raise ValueError(f"{name}: inconsistent cache counters")
            if costs:
                price = costs.get(src, 0) * pages(restored)
                plan = dict(tokens=k, restore=price, cold=n * costs["token"],
                            total=price + (n - k) * costs["token"])
                if r["plan"] != plan or (k and plan["total"] >= plan["cold"]):
                    raise ValueError(f"{name}: unexpected plan or fallback")
                offered = {cut for cut in (32, target) if k < cut <= target}
                if (sorted(r["saved_at"] + r["skipped_at"]) != sorted(offered) or
                        len(r["saved_at"]) != delta["captures"] or
                        r.get("publications", len(r["saved_at"])) != delta["captures"]):
                    raise ValueError("expected individual publications")
            elif delta["captures"] != int(k < target):
                raise ValueError("missing last cut")
            yield r, delta
        natural(worker["wall_us"])
        if elapsed > worker["wall_us"] or not elapsed:
            raise ValueError("invalid worker duration")


def spread(xs):
    return {"median": median(xs), "min": min(xs), "max": max(xs)}


def signature(control):
    return hashlib.sha256(json.dumps(control).encode()).hexdigest()


def load_json(text):
    def unique_keys(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    return json.loads(text, object_pairs_hook=unique_keys)


def fit(path, window):
    with path.open() as f:
        meta = load_json(next(f))
        records = [load_json(line) for line in f]
    if (set(meta) - {"binary", "model", "trials", "grouped"} or meta.get("grouped") or
            any(not re.fullmatch("[0-9a-f]{64}", meta[k]) for k in ("binary", "model")) or
            meta["trials"] != len(records) or len(records) < MIN_TRIALS):
        raise ValueError("need >=5 full ungrouped switch trials with engine digests")
    rates = defaultdict(list)
    lengths = defaultdict(lambda: defaultdict(list))
    controls = {}
    seen = set()
    for trial in records:
        if set(trial) != TRAIN:
            raise ValueError("incomplete switch trial")
        cold = [r for w in trial["off"] for r in w["rows"]]
        fingerprint = tuple((r["ttft_us"], r["decode_us"]) for r in cold)
        if fingerprint in seen:
            raise ValueError("duplicate trial")
        seen.add(fingerprint)
        for key, r in zip("".join(switch.PHASES), cold):
            value = r["prompt_tokens"], r["ids"]
            if controls.setdefault(key, value) != value:
                raise ValueError("unstable switch control")
        samples = defaultdict(list)
        for name, workers in trial.items():
            switch.verify(name, workers, cold)
            costs = STATIC if name in ("multi", "file") else None
            for row, delta in observations(workers, name, costs):
                n = row["prompt_tokens"]
                if not window[0] <= n <= window[1]:
                    continue
                values = {}
                if name == "off":
                    values["token"] = (row["ttft_us"] - row["lookup_us"]) / n
                if costs and row["reused"]:
                    values[row["source"]] = row["lookup_us"] / pages(row["restored_bytes"])
                if name in ("one-slot", "last-cut") and delta["captures"]:
                    write = row["capture_us"] / pages(row["saved_bytes"])
                    values["write"] = write
                    values["with_eviction" if delta["evictions"] else "without_eviction"] = write
                for key, us in values.items():
                    samples[key].append(us)
                    lengths[n][key].append(us)
        for key in ("token", "ram", "file", "write", "with_eviction", "without_eviction"):
            if not samples[key]:
                raise ValueError(f"insufficient {key} samples in selected window")
            rates[key].append(median(samples[key]))
    costs = {key: ceil(1000 * median(rates[key])) for key in ("ram", "file", "token", "write")}
    return dict(binary=meta["binary"], model=meta["model"], trials=len(records),
                training_sha256=digest(path), window=window, page_bytes=PAGE, costs_ns=costs,
                training_controls=sorted({signature(v) for v in controls.values()}),
                trial_rates_us={k: spread(v) for k, v in rates.items()},
                by_prompt_tokens_us={str(n): {k: dict(count=len(v), median=median(v))
                                              for k, v in group.items()}
                                     for n, group in sorted(lengths.items())})


def normalized(prompt):
    return " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())


def workload(path):
    spec = load_json(path.read_text())
    if set(spec) != {"origin", "prompts", "workers"} or spec["origin"] not in (
            "example", "recorded", "synthetic"):
        raise ValueError("expected example, recorded or synthetic workload")
    prompts = spec["prompts"]
    if spec["origin"] == "recorded":
        example = load_json(Path(__file__).with_name("coding.trace").read_text())
        examples = {normalized(p)[:64] for p in example["prompts"].values()}
        if any(normalized(p)[:64] in examples for p in prompts.values()):
            raise ValueError("example prompts cannot be reported as recorded")
    if len(set(prompts.values())) != len(prompts):
        raise ValueError("duplicate prompt aliases")
    for prompt in prompts.values():
        if not prompt.strip() or len(prompt.splitlines()) != 1 or "\n" in prompt or "\r" in prompt:
            raise ValueError("one nonempty line per prompt")
        text = normalized(prompt)
        for train in switch.PROMPT.values():
            prefix = normalized(train)[:64]
            if prefix in text or prefix.startswith(text):
                raise ValueError("prompt overlaps switch training family")
    used = set()
    for phase in spec["workers"]:
        if not phase or not any(e.get("cancel") != "before" for e in phase):
            raise ValueError("empty worker")
        for e in phase:
            if (set(e) - {"id", "cancel"} or e["id"] not in prompts or
                    e.get("cancel", "none") not in ("none", "before", "late")):
                raise ValueError("invalid request")
            used.add(e["id"])
    completed = [e["id"] for phase in spec["workers"] for e in phase
                 if e.get("cancel", "none") == "none"]
    if used != set(prompts) or len(completed) < 4 or len(set(completed)) < 2:
        raise ValueError("need four completed requests, two prompts and no unused aliases")
    return spec


def session_split(path):
    manifest = load_json(path.read_text())
    if set(manifest) != {"train", "eval"}:
        raise ValueError("expected train and eval session maps")
    sessions = {"train": {}, "eval": {}}
    ids, prefixes = set(), set()
    for split, group in sessions.items():
        if not isinstance(manifest[split], dict) or not manifest[split]:
            raise ValueError(f"empty or invalid {split} split")
        for sid, trace in manifest[split].items():
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", sid) or sid.casefold() in ids:
                raise ValueError("invalid or repeated session ID")
            ids.add(sid.casefold())
            spec = workload(path.parent / trace)
            if spec["origin"] != "recorded":
                raise ValueError("session splits require recorded workloads")
            keys = {normalized(p)[:64] for p in spec["prompts"].values()}
            if keys & prefixes:
                raise ValueError(f"{sid}: prompt overlaps another session")
            prefixes.update(keys)
            group[sid] = spec
    return sessions


def profiles(costs, hits, retain):
    base = [*switch.PAGED, "--slots", "3"]
    extra = [*base, "--checkpoint-at", "32", "--tier-costs"]
    return {"off": [], "last-cut": base,
            "fixed": [*extra, "1", "3", "1000", "--admit", "2", "3", "1"],
            "fitted": [*extra, *map(str, (costs["ram"], costs["file"], costs["token"])),
                       "--admit", str(hits), str(costs["write"]), str(retain)]}


def replay(driver, model, spec, name, flags, directory):
    workers = []
    with tempfile.TemporaryDirectory(dir=directory) as store:
        for phase in spec["workers"]:
            prompts = [spec["prompts"][e["id"]] for e in phase if e.get("cancel") != "before"]
            cmd = [driver, model, "-" if name == "off" else store, str(switch.STEPS),
                   "calibration", "--boundary", "chunk32", *flags]
            start = perf_counter_ns()
            result = subprocess.run(cmd, input="".join(p + "\n" for p in prompts), encoding="utf8",
                                    stdout=subprocess.PIPE, timeout=240, check=True)
            wall = (perf_counter_ns() - start) // 1000
            workers.append(dict(wall_us=wall, rows=[load_json(s) for s in result.stdout.splitlines()]))
    return workers


def score(spec, name, workers, costs, controls, window):
    events = [[e for e in phase if e.get("cancel") != "before"] for phase in spec["workers"]]
    if list(map(len, events)) != [len(w["rows"]) for w in workers]:
        raise ValueError(f"{name}: incomplete worker")
    total = Counter(wall_us=sum(w["wall_us"] for w in workers), capture_us=0,
                    generation_us=0, wasted_us=0, publications=0, skipped=0)
    latencies, errors = [], []
    requests = [e for phase in events for e in phase]
    for (r, delta), event in zip(observations(workers, name, costs), requests):
        value = r["prompt_tokens"], r["ids"]
        if controls.setdefault(event["id"], value) != value:
            raise ValueError(f"{name}: prompt length or generated IDs differ")
        if not window[0] <= r["prompt_tokens"] <= window[1]:
            raise ValueError("request outside selected length window")
        total.update(delta)
        total["generation_us"] += r["generation_us"]
        total["capture_us"] += r["capture_us"]
        total["publications"] += r.get("publications", delta["captures"])
        total["skipped"] += len(r.get("skipped_at", []))
        if event.get("cancel") == "late":
            total["wasted_us"] += r["generation_us"]
        else:
            latencies.append(r["ttft_us"])
        if name == "fitted":
            errors.append(abs(r["plan"]["total"] / 1000 - (r["ttft_us"] - r["capture_us"])))
    if errors:
        total["plan_mae_us"] = sum(errors) / len(errors)
    return total, latencies


def checked_trials(spec, trials, flags, calibration, seen, excluded):
    controls, runs = {}, []
    for trial in trials:
        if set(trial) != set(flags):
            raise ValueError("unpaired profiles")
        fingerprint = tuple(r["generation_us"] for w in trial["off"] for r in w["rows"])
        if fingerprint in seen:
            raise ValueError("duplicate evaluation trial")
        seen.add(fingerprint)
        run = {}
        for name in flags:
            costs = {"fixed": STATIC, "fitted": calibration["costs_ns"]}.get(name)
            run[name] = score(spec, name, trial[name], costs, controls, calibration["window"])
        runs.append(run)
    signatures = {signature(v) for v in controls.values()}
    if signatures & excluded:
        raise ValueError("control matches training or another session in length and output IDs")
    excluded.update(signatures)
    return controls, runs


def p95(times):
    return sorted(times)[ceil(.95 * len(times)) - 1]


def report(spec, trials, flags, calibration):
    controls, scores = checked_trials(spec, trials, flags, calibration, set(),
                                      set(calibration["training_controls"]))
    totals, ttft = defaultdict(list), defaultdict(list)
    for run in scores:
        for name, (total, latencies) in run.items():
            totals[name].append(total)
            ttft[name].extend(latencies)
    metrics = {}
    for name, runs in totals.items():
        times = ttft[name]
        metrics[name] = dict(generation_us=spread([r["generation_us"] for r in runs]),
                             wall_us=spread([r["wall_us"] for r in runs]),
                             completed=len(times), p50_us=median(times),
                             p95_us=p95(times),
                             median_per_trial={k: median(r[k] for r in runs) for k in runs[0]
                                               if k not in ("generation_us", "wall_us")})
    best = min(("off", "last-cut", "fixed"), key=lambda k: metrics[k]["generation_us"]["median"])
    events = [e for phase in spec["workers"] for e in phase]
    return dict(origin=spec["origin"], trials=len(trials), reloads_per_trial=len(spec["workers"]) - 1,
                prompt_tokens={key: value[0] for key, value in controls.items()},
                cancellations_per_trial=dict(Counter(e["cancel"] for e in events
                                                     if e.get("cancel", "none") != "none")),
                metrics=metrics, fastest_baseline=best,
                paired_generation_delta_us=spread([a["generation_us"] - b["generation_us"]
                                                    for a, b in zip(totals["fitted"], totals[best])]))


def paired(runs, baseline):
    metrics = {}
    for name in runs[0]:
        total = Counter()
        times = []
        deltas = defaultdict(list)
        for run in runs:
            counts, latencies = run[name]
            base, reference = run[baseline]
            total.update(counts)
            times.extend(latencies)
            for key in ("generation_us", "wall_us"):
                deltas[key].append(counts[key] - base[key])
            deltas["p95_us"].append(p95(latencies) - p95(reference))
        metrics[name] = dict(generation_us=total["generation_us"], wall_us=total["wall_us"],
                             completed=len(times), p95_us=p95(times), wasted_us=total["wasted_us"],
                             evictions=total["evictions"], reused_tokens=total["reused_tokens"],
                             paired_delta={key: spread(xs) for key, xs in deltas.items()})
    for row in metrics.values():
        row["delta"] = {k: row[k] - metrics[baseline][k] for k in row["paired_delta"]}
    return metrics


def fixed_limits(trials):
    caches = (row["cache"] for trial in trials for session in trial.values()
              for name in ("fixed", "fitted") for worker in session[name] for row in worker["rows"])
    limits = None
    for cache in caches:
        current = {key: cache.get(key) for key in ("ram_limit", "storage_limit", "device_limit")}
        ram, storage = cache.get("ram_bytes"), cache["storage_bytes"]
        device = cache.get("device_bytes")
        try:
            natural(*current.values(), ram, storage, device)
        except ValueError:
            return None
        if limits is not None and current != limits:
            return None
        if (not current["ram_limit"] or not current["storage_limit"] or
                current["ram_limit"] % PAGE or current["storage_limit"] % PAGE or
                current["device_limit"] or device):
            return None
        if (ram % PAGE or ram > current["ram_limit"] or
                ram > storage or storage > current["storage_limit"]):
            return None
        limits = current
    return limits


def session_report(sessions, train, trials, flags, calibration, baseline):
    if set(train) != set(sessions["train"]) or any(set(t) != set(sessions["eval"]) for t in trials):
        raise ValueError("incomplete or unexpected sessions")
    seen, excluded = set(), set(calibration["training_controls"])
    for sid, spec in sessions["train"].items():
        checked_trials(spec, [{"off": train[sid]}], ("off",), calibration, seen, excluded)
    by_session, pooled = {}, []
    for sid, spec in sessions["eval"].items():
        _, runs = checked_trials(spec, [t[sid] for t in trials], flags, calibration, seen, excluded)
        by_session[sid] = paired(runs, baseline)
        pooled.extend(runs)
    overall = paired(pooled, baseline)
    fitted, fixed = overall["fitted"], overall["fixed"]
    limits = fixed_limits(trials)
    reasons = []
    if limits is None:
        reasons.append("unverified_memory")
    if fitted["generation_us"] >= fixed["generation_us"]:
        reasons.append("generation_not_lower")
    if fitted["p95_us"] > fixed["p95_us"]:
        reasons.append("p95_regression")
    promotion = dict(candidate="fitted", baseline="fixed", pairs=len(pooled), limits=limits,
                     reused_tokens_delta=fitted["reused_tokens"] - fixed["reused_tokens"],
                     eligible=not reasons, reasons=reasons)
    return dict(by_session=by_session, overall=overall, promotion=promotion)


def evaluate(args, calibration):
    trace, results = args.sessions or args.evaluate
    flags = profiles(calibration["costs_ns"], args.hits, args.retain)
    meta = dict(fit=calibration, flags=flags, trials=args.trials)
    if args.sessions:
        sessions = session_split(trace)
        specs = sessions["eval"]
        meta.update(workload_sha256=signature(sessions), baseline="fixed",
                    sessions={k: list(v) for k, v in sessions.items()})
    else:
        specs = {None: workload(trace)}
        meta = dict(fit=calibration, workload_sha256=digest(trace), flags=flags, trials=args.trials)
    if args.run:
        if [digest(p) for p in args.run] != [calibration["binary"], calibration["model"]]:
            raise ValueError("driver or model differs from training")
        with results.open("x") as out:
            print(json.dumps(meta), file=out)
            if args.sessions:
                train = {sid: replay(*args.run, spec, "off", [], results.parent)
                         for sid, spec in sessions["train"].items()}
                print(json.dumps(train, separators=(",", ":")), file=out)
            names = list(flags)
            for i in range(args.trials):
                j = i % len(names)
                trial = {sid: {k: replay(*args.run, spec, k, flags[k], results.parent)
                               for k in names[j:] + names[:j]} for sid, spec in specs.items()}
                print(json.dumps(trial if args.sessions else trial[None], separators=(",", ":")),
                      file=out, flush=True)
    with results.open() as f:
        if load_json(next(f)) != meta:
            raise ValueError("evaluation provenance, workload or flags differ")
        if args.sessions:
            train = load_json(next(f))
        trials = [load_json(line) for line in f]
    if len(trials) != args.trials:
        raise ValueError("incomplete evaluation")
    if args.sessions:
        comparison = session_report(sessions, train, trials, flags, calibration, meta["baseline"])
    else:
        comparison = report(specs[None], trials, flags, calibration)
    return dict(meta, comparison=comparison)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("training", type=Path, nargs="?", help="full switch JSONL")
    cli.add_argument("--window", type=int, nargs=2, default=[1, 497], metavar=("MIN", "MAX"))
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check-sessions", type=Path, metavar="MANIFEST",
                      help="validate recorded train/eval traces without a model")
    mode.add_argument("--sessions", type=Path, nargs=2, metavar=("MANIFEST", "RESULTS"),
                      help="replay or verify a recorded session split against fixed prices")
    mode.add_argument("--evaluate", type=Path, nargs=2, metavar=("TRACE", "RESULTS"))
    cli.add_argument("--run", type=Path, nargs=2, metavar=("DRIVER", "MODEL"),
                     help="collect new evaluation results instead of reading them")
    cli.add_argument("--trials", type=int, default=5)
    cli.add_argument("--hits", type=int, help="expected future restores per new cut")
    cli.add_argument("--retain", type=int, help="opportunity cost per retained page in ns")
    args = cli.parse_args()
    try:
        if not 1 <= args.window[0] <= args.window[1] <= 497:
            raise ValueError("invalid prompt token window")
        if args.check_sessions:
            if args.training or args.run or args.hits is not None or args.retain is not None:
                raise ValueError("use --check-sessions with only a manifest")
            sessions = session_split(args.check_sessions)
            print(json.dumps({k: list(v) for k, v in sessions.items()}))
            return
        if not args.training:
            raise ValueError("missing switch training JSONL")
        result = fit(args.training, args.window)
        if args.evaluate or args.sessions:
            if args.trials < MIN_TRIALS or args.hits is None or args.retain is None:
                raise ValueError("evaluation requires >=5 trials, --hits and --retain")
            natural(args.hits, args.retain)
            result = evaluate(args, result)
        elif args.run or args.hits is not None or args.retain is not None:
            raise ValueError("use --evaluate or --sessions for replay options")
    except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError,
            StopIteration, subprocess.SubprocessError) as e:
        cli.error(f"invalid run: {e}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
