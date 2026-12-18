"""Run the isolated, capacity, and mixed-traffic studies for the article."""

import argparse
import csv
import functools
import gzip
import importlib.metadata
import json
import math
from pathlib import Path
import random
from threading import Event, Lock, Thread
import time

import numpy as np

from data import load
from engines import Milvus, OpenSearch
from native_http import replay_native
from protocol import Arrival, poisson_trace, quantile, recall_at_10, replay, request, summarize


ARMS = ("A", "B", "C")
EFFORTS = (16, 32, 64, 96, 128, 192, 256, 384, 512)


def save(path, data):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    staging.replace(path)


def read(path):
    return json.loads(path.read_text())


def worker_cpu(samples):
    usable = [s for s in samples if {"worker-a", "worker-b"} <= s.get("services", {}).keys()]
    if len(usable) < 2:
        return None
    first, last = usable[0], usable[-1]
    values = [(first["services"][role]["cpu_seconds"], last["services"][role]["cpu_seconds"])
              for role in ("worker-a", "worker-b")]
    if any(a is None or b is None or b < a for a, b in values) or last["t"] <= first["t"]:
        return None
    return {"seconds": sum(b - a for a, b in values), "duration": last["t"] - first["t"]}


class ProfileSampler:
    def __init__(self, engine, queries, selected):
        self.engine = engine
        self.pending = {id(queries[i]): int(i) for i in selected}
        self.profiles = []
        self.lock = Lock()

    def search(self, vector, effort, timeout):
        with self.lock:
            query = self.pending.pop(id(vector), None)
        if query is None:
            return self.engine.search(vector, effort, timeout)
        hits, profile = self.engine.profiled_search(vector, effort, timeout)
        self.profiles.append({"query_id": query, "epoch_ns": time.time_ns(), "profile": profile})
        return hits


class Study:
    def __init__(self, args):
        self.args = args
        self.out = args.out
        self.out.mkdir(parents=True, exist_ok=True)
        self.data = load(args.data, args.smoke)
        engine = Milvus if args.engine == "milvus" else OpenSearch
        endpoints = dict(pair.split("=", 1) for pair in args.metric)
        self.engine = engine(args.url, endpoints, args.smoke)
        self.n = len(self.data.vectors)
        self.arm = None
        self.placement = None
        dataset = np.random.default_rng(981).permutation(len(self.data.queries))
        split = 20 if args.smoke else 2000
        self.calibration_ids, self.measure_ids = dataset[:split], dataset[split:]
        manifest = {
            "engine": args.engine, "version": self.engine.version, "smoke": args.smoke,
            "dataset": self.data.manifest, "out": str(self.out),
            "dependencies": {key: importlib.metadata.version(key)
                             for key in ("numpy", "requests", "pymilvus")},
            "calibration_ids": self.calibration_ids.tolist(),
            "measurement_ids": self.measure_ids.tolist(),
            "index": {"M": 16, "efConstruction": 200, "metric": "L2", "k": 10},
            "configured_objective_ms": args.objective_ms if hasattr(args, "objective_ms") else None,
            "endpoints": {"metrics": sorted(endpoints), "generator_max_inflight": args.max_inflight},
            "infra": read(args.inventory) if args.inventory else None,
        }
        if args.primary_rate is not None:
            manifest["configured_primary_qps"] = args.primary_rate
        path = self.out / "manifest.json"
        if path.exists() and read(path) != manifest:
            raise RuntimeError("Run manifest changed; choose a different --out directory")
        save(path, manifest)

    def activate(self, arm):
        if arm != self.arm:
            self.placement = self.engine.activate(arm, self.n)
            self.arm = arm
            path = self.out / f"placement-{arm}.json"
            if path.exists() and self.args.engine == "milvus" and (
                    read(path)["segments"].keys() != self.placement["segments"].keys()):
                raise RuntimeError(f"Milvus sealed segment IDs changed when reloading {arm}")
            if self.args.engine == "milvus":
                other = next(self.out.glob("placement-?.json"), None)
                if other and read(other)["segments"].keys() != self.placement["segments"].keys():
                    raise RuntimeError("Milvus sealed segment IDs changed across arms")
            save(path, self.placement)
            print(f"{arm}: verified placement", flush=True)

    def routes(self):
        engine = self.engine
        ids = self.measure_ids[:10 if self.args.smoke else 200]
        if self.args.engine == "milvus" and not engine.metrics_urls:
            if not self.args.smoke:
                raise RuntimeError("Provide both QueryNode metrics endpoints with --metric")
            return {"verified": False, "samples": [], "reason": "no worker endpoints supplied for smoke"}
        samples = []
        for q in ids:
            vector = self.data.queries[q]
            if self.args.engine == "milvus":
                before = engine.counters()
                engine.search(vector, 128, 10)
                after = engine.counters()
                workers = sorted(name for name in after if after[name]["segment_searches"] >
                                 before[name]["segment_searches"])
            else:
                shards = engine.search(vector, 128, 10, profile=True)
                workers = sorted({shard.split("]")[0].lstrip("[") for shard in shards})
            samples.append({"query_id": int(q), "workers": workers})
        counts = {name: sum(name in sample["workers"] for sample in samples)
                  for name in {worker for sample in samples for worker in sample["workers"]}}
        expected_per_query = 2 if self.arm == "B" else 1
        verified = all(len(s["workers"]) == expected_per_query for s in samples) and (
            len(counts) == (1 if self.arm == "A" else 2))
        return {"verified": verified, "samples": samples, "worker_counts": counts}

    def isolated(self, effort, ids, expensive=False, count=None):
        rows = []
        for i in range(len(ids) if count is None else count):
            event = Arrival(i, 0.0, int(ids[i % len(ids)]), expensive)
            rows.append(request(self.engine, event, time.monotonic(),
                                {expensive: effort}, self.data, 10))
        errors = [row for row in rows if row["status"] != "ok"]
        if errors:
            raise RuntimeError(f"Isolated warm-up or measurement failed: {errors[0]}")
        return rows

    def calibrate(self, minimum_effort=16):
        curves = self.out / "quality-curves.json"
        settings = read(curves) if curves.exists() else self.calibration_curves()
        targets = [.95 + i / 1000 for i in range(51)]
        eligible = []
        for floor in targets:
            values = [next((point for point in settings[arm]["curve"] if point["ef"] >= minimum_effort
                            and floor <= point["recall"] <= floor + .01 + 1e-9), None) for arm in ARMS]
            if all(values):
                eligible.append(values)
        if not eligible and not self.args.smoke:
            raise RuntimeError("Recall could not be matched within one percentage point; see quality-curves.json")
        chosen = min(eligible, key=lambda match: sum(point["ef"] for point in match)) if eligible else [
            settings[arm]["curve"][-1] for arm in ARMS]
        for arm, point in zip(ARMS, chosen, strict=True):
            settings[arm]["cheap"] = point["ef"]
        return self.choose_expensive(settings, bool(eligible), minimum_effort)

    def calibration_curves(self):
        settings = {}
        for arm in ARMS:
            self.activate(arm)
            routes = self.routes()
            save(self.out / f"routing-{arm}.json", routes)
            if not routes["verified"] and not self.args.smoke:
                raise RuntimeError(f"Routing did not match arm {arm}. See routing-{arm}.json.")
            curve = []
            for effort in EFFORTS:
                rows = self.isolated(effort, self.calibration_ids)
                quality = float(np.mean([r["recall"] for r in rows]))
                curve.append({"ef": effort, "recall": quality,
                              "median_ms": quantile([(r["completed"] - r["sent"]) * 1000 for r in rows], .5)})
                if quality >= .9995:
                    break
            settings[arm] = {"curve": curve}
            print(f"{arm}: calibration reached {100 * quality:.2f}% recall at ef={effort}", flush=True)
        save(self.out / "quality-curves.json", settings)
        return settings

    def choose_expensive(self, settings, matched, minimum_effort):
        ratios = {}
        sample = self.calibration_ids[:20 if self.args.smoke else 200]
        for arm in ARMS:
            self.activate(arm)
            effort = settings[arm]["cheap"]
            baseline = self.isolated(effort, sample)
            median = quantile([(r["completed"] - r["sent"]) * 1000 for r in baseline], .5)
            ratios[arm] = {}
            for multiplier in (4, 8, 16):
                expensive = self.isolated(effort * multiplier, sample, expensive=True)
                ratios[arm][str(multiplier)] = quantile(
                    [(r["completed"] - r["sent"]) * 1000 for r in expensive], .5) / median
        multiplier = next((value for value in (4, 8, 16)
                           if min(ratios[arm][str(value)] for arm in ARMS) >= 3), 16)
        for arm in ARMS:
            settings[arm]["expensive"] = settings[arm]["cheap"] * multiplier
        config = {"arms": settings, "cheap_calibration_matched": matched, "minimum_effort": minimum_effort,
                  "fixed_effort": max(settings[a]["cheap"] for a in ARMS),
                  "expensive_multiplier": multiplier, "expensive_ratios": ratios,
                  "expensive_gap_verified": min(ratios[arm][str(multiplier)] for arm in ARMS) >= 3}
        save(self.out / "calibration.json", config)
        return config

    def counter_stream(self, stop, output, diagnostics):
        while not stop.is_set():
            started = time.monotonic()
            try:
                output.append({"t": started, "epoch_ns": time.time_ns(),
                               "services": self.engine.counters(diagnostics)})
            except Exception as exc:
                output.append({"t": started, "error": str(exc)})
            stop.wait(max(0, 1 - (time.monotonic() - started)))

    def record(self, label, rows, counters, summary, placement=None):
        if placement is None:
            placement = self.engine.placement(self.arm, self.n)
        if placement != self.placement:
            raise RuntimeError("Placement changed during a measurement")
        with gzip.open(self.out / f"{label}.requests.csv.gz", "wt", newline="") as stream:
            fieldnames = ["engine", "version", "arm", "run", *rows[0].keys()]
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows({"engine": self.args.engine, "version": self.engine.version,
                              "arm": self.arm, "run": label, **row, "hits": json.dumps(row["hits"])}
                             for row in rows)
        save(self.out / f"{label}.counters.json", counters)
        cpu = worker_cpu(counters["timed"])
        idle_path = self.out / f"idle-{self.arm}.json"
        idle = worker_cpu(read(idle_path)) if idle_path.exists() else None
        if cpu and summary["successful"]:
            summary["worker_cpu_ms_per_success"] = 1000 * cpu["seconds"] / summary["successful"]
            if idle:
                background = idle["seconds"] / idle["duration"] * cpu["duration"]
                summary["worker_cpu_idle_adjusted_ms_per_success"] = (
                    1000 * max(0, cpu["seconds"] - background) / summary["successful"])
        save(self.out / f"{label}.summary.json", {**summary, "arm": self.arm, "placement_after": placement})
        print(label, json.dumps({key: summary.get(key) for key in ("p50_ms", "p99_ms", "recall", "passed")}),
              flush=True)

    def watch(self, fn, diagnostics=False):
        output = []
        stop = Event()
        thread = Thread(target=self.counter_stream, args=(stop, output, diagnostics))
        thread.start()
        try:
            result = fn()
        finally:
            stop.set()
            thread.join()
        output.append({"t": time.monotonic(), "epoch_ns": time.time_ns(),
                       "services": self.engine.counters(diagnostics)})
        return result, output

    def warm(self, effort, rate, objective, timeout):
        seconds = 1 if self.args.smoke else 120
        trace, _ = poisson_trace(rate, seconds, 700, self.measure_ids)
        if not self.args.smoke and len(trace) < 120:
            trace, _ = poisson_trace(max(1, rate), seconds, 700, self.measure_ids)
        native = self.args.native_http
        driver = replay if native is None else functools.partial(replay_native, native)
        (origin, rows, abort), counters = self.watch(lambda: driver(
            self.engine, trace, effort, self.data, timeout, self.args.max_inflight, rate))
        if abort or not rows or any(r["status"] != "ok" for r in rows):
            raise RuntimeError("Warm-up did not complete successfully")
        if not self.args.smoke:
            medians = []
            for start in (30, 60, 90):
                values = [(r["completed"] - r["sent"]) * 1000 for r in rows
                          if start <= r["offset"] < start + 30]
                medians.append(quantile(values, .5))
            if any(x is None for x in medians) or min(medians) < .9 * max(medians):
                raise RuntimeError(f"Warm-up latency did not settle: {medians}")
        return {"seconds": seconds, "observed": len(rows), "counters": counters}

    def isolated_trials(self, config):
        for arm in ARMS:
            self.activate(arm)
            path = self.out / f"idle-{arm}.json"
            if not path.exists():
                _, idle = self.watch(lambda: time.sleep(2 if self.args.smoke else 30))
                save(path, idle)
            for kind in ("cheap", "expensive", "fixed"):
                label = f"isolated-{arm}-{kind}"
                if (self.out / f"{label}.summary.json").exists():
                    continue
                effort = config["fixed_effort"] if kind == "fixed" else config["arms"][arm][kind]
                if kind == "fixed" and effort == config["arms"][arm]["cheap"]:
                    source = f"isolated-{arm}-cheap"
                    save(self.out / f"{label}.summary.json", {
                        **read(self.out / f"{source}.summary.json"), "kind": "fixed", "identical_to": source})
                    continue
                expensive = kind == "expensive"
                warmup = self.warm({False: effort, True: effort}, 10, 100, 5)
                count = 25 if self.args.smoke else 1000 if expensive else 10000
                started = time.monotonic()
                rows, counters = self.watch(lambda: self.isolated(
                    effort, self.measure_ids, expensive=expensive, count=count))
                elapsed = time.monotonic() - started
                summary = summarize(rows, started, elapsed, 10000)
                self.record(label, rows, {"warmup": warmup, "timed": counters},
                            {**summary, "kind": kind, "ef": effort, "seconds": elapsed})
        held_out = {a: {kind: read(self.out / f"isolated-{a}-{kind}.summary.json")["recall"]
                        for kind in ("cheap", "expensive", "fixed")} for a in ARMS}
        cheap = [held_out[a]["cheap"] for a in ARMS]
        matched = min(cheap) >= .95 and max(cheap) - min(cheap) <= .01 + 1e-9
        save(self.out / "held-out-quality.json", {"recalls": held_out, "cheap_matched": matched})
        if not matched and not self.args.smoke:
            raise RuntimeError("Held-out recall did not match within one percentage point, above the 95% floor")

    def timed(self, label, config, rate, seconds, seed, objective, mode="cheap", pilot_warmup=None):
        path = self.out / f"{label}.summary.json"
        if path.exists():
            return read(path)
        effort = {False: config["arms"][self.arm]["cheap"], True: config["arms"][self.arm]["expensive"]}
        timeout = max(5, objective * .01)
        # Stable reference warm-up; never warm an arm at a candidate rate that may be overloaded.
        warmup = self.warm(effort, min(10, rate), objective, timeout) if pilot_warmup is None else pilot_warmup
        cheap, mixed = poisson_trace(rate, seconds, seed, self.measure_ids)
        held_out = {event.request_id for event in mixed if not event.expensive}
        trace = mixed if mode == "mixed" else cheap
        native = self.args.native_http
        driver = replay if native is None else functools.partial(replay_native, native)
        (origin, rows, abort), counters = self.watch(lambda: driver(
            self.engine, trace, effort, self.data, timeout, self.args.max_inflight, rate))
        summary = summarize(rows, origin, seconds, objective)
        paired = summarize([r for r in rows if r["request_id"] in held_out], origin, seconds, objective)
        expensive = [r for r in rows if r["expensive"]]
        self.record(label, rows, {"warmup": warmup, "timed": counters}, {
            **summary, "rate": rate, "seconds": seconds, "seed": seed, "mode": mode, "objective_ms": objective,
            "generator_max_inflight": self.args.max_inflight,
            "prebuilt_http_json": self.args.prebuild_http,
            "native_http_driver": self.args.native_http is not None,
            "efforts": {"cheap": effort[False], "expensive": effort[True]}, "abort": abort, "paired_cheap": paired,
            "expensive": summarize(expensive, origin, seconds, objective) if expensive else None})
        return read(path)

    def pilot(self, config):
        baseline = read(self.out / "isolated-A-cheap.summary.json")
        objective = self.args.objective_ms or math.ceil(5 * baseline["p99_ms"])
        capacities = {}
        for arm in ARMS:
            self.activate(arm)
            effort = {False: config["arms"][arm]["cheap"], True: config["arms"][arm]["expensive"]}
            warmup = self.warm(effort, 10, objective, max(5, objective * .01))
            rate, passed, failed, invalid = 10.0, 0.0, None, None
            for _ in range(24):
                point = self.timed(f"pilot-{arm}-{rate:.6f}", config, rate, 60, 831, objective,
                                   pilot_warmup=warmup)
                if point["client_limited"]:
                    invalid = rate if invalid is None else min(invalid, rate)
                elif point["passed"]:
                    passed = max(passed, rate)
                else:
                    failed = rate if failed is None else min(failed, rate)
                upper = min(x for x in (failed, invalid, math.inf) if x is not None)
                if upper == math.inf:
                    rate *= 2
                elif not passed:
                    rate /= 2
                elif upper - passed > .10 * passed:
                    rate = (passed + upper) / 2
                else:
                    break
            if not passed:
                raise RuntimeError(f"No stable passing {arm} capacity point was established")
            capacities[arm] = {"passed": passed, "failed": failed, "generator_limited_above": invalid,
                               "boundary_verified": failed is not None and failed - passed <= .10 * passed}
            save(self.out / "pilot-partial.json", {"objective_ms": objective, "capacities": capacities})
        pilot = {"objective_ms": objective, "capacities": capacities}
        save(self.out / "pilot.json", pilot)
        return pilot

    def retry_pilot(self, config, pilot):
        """Revisit dispatch-limited pilot rates without changing the original design."""
        self.engine.prepare_payloads(self.data.queries, {config["arms"][arm]["cheap"] for arm in ARMS})
        objective = pilot["objective_ms"]
        timeout = max(5, objective * .01)
        for arm in ARMS:
            upper = pilot["capacities"][arm]["failed"]
            candidates = []
            for path in self.out.glob(f"pilot-{arm}-*.summary.json"):
                point = read(path)
                if point["client_limited"] and (upper is None or point["rate"] < upper):
                    candidates.append(point["rate"])
            if not candidates:
                continue
            self.activate(arm)
            cheap = config["arms"][arm]["cheap"]
            warmup = self.warm({False: cheap, True: cheap}, 10, objective, timeout)
            for rate in sorted(candidates):
                point = self.timed(f"pilot-retry-{arm}-{rate:.6f}", config, rate, 60, 831, objective,
                                   pilot_warmup=warmup)
                if not point["passed"]:
                    break

    def plan(self, pilot):
        caps = {a: pilot["capacities"][a]["passed"] for a in ARMS}
        primary = self.args.primary_rate or .9 * caps["A"]
        rates = [primary]
        for rate in sorted(set(caps["A"] * x for x in (.25, .5, .75, .9, 1, 1.1)) | {
                caps[arm] * x for arm in ("B", "C") for x in (.75, .9, 1, 1.1)}):
            if all(abs(rate - known) / known > .03 for known in rates):
                rates.append(rate)
        timed_seconds = {
            f"{rate:.6f}": max(300, math.ceil((100_000 if rate == primary else 30_000) / rate))
            for rate in rates
        }
        mixed_rates = {arm: sorted({.5 * caps["A"], .75 * caps["A"], primary, .75 * caps[arm]})
                       for arm in ARMS}
        primary_hours = 15 * (120 + timed_seconds[f"{primary:.6f}"]) / 3600
        full_seconds = 15 * sum(120 + seconds for seconds in timed_seconds.values()) + 10 * sum(
            120 + max(300, math.ceil(30_000 / rate)) for rates in mixed_rates.values() for rate in rates)
        design = {"rates": rates, "primary_rate": primary, "pilot_capacity": caps, "blocks": 5,
                  "rate_seconds": timed_seconds, "mixed_rates": mixed_rates,
                  "primary_hours_excluding_load": primary_hours,
                  "mixed_primary_hours_excluding_load": 2 * primary_hours,
                  "full_hours_excluding_load_and_early_stop": full_seconds / 3600}
        save(self.out / "sweep-design.json", design)
        return design

    def sweep(self, config, pilot, primary_only):
        design = self.plan(pilot)
        primary = design["primary_rate"]
        objective = pilot["objective_ms"]
        mixed_limit = self.out / "mixed-generator.json"
        primary_inflight = self.args.max_inflight
        mixed_inflight = read(mixed_limit)["max_inflight"] if mixed_limit.exists() else primary_inflight
        for block in range(design["blocks"]):
            seed = 1001 + block
            rng = random.Random(seed)
            order = list(ARMS)
            rng.shuffle(order)
            for arm in order:
                self.activate(arm)
                if primary_only:
                    self.timed(f"sweep-{block}-{arm}-{primary:.6f}", config, primary,
                               design["rate_seconds"][f"{primary:.6f}"], seed, objective)
                    continue
                shuffled = sorted(design["rates"])
                rng.shuffle(shuffled)
                overloaded_from = math.inf
                for rate in shuffled:
                    if rate >= overloaded_from:
                        continue
                    seconds = design["rate_seconds"][f"{rate:.6f}"]
                    result = self.timed(f"sweep-{block}-{arm}-{rate:.6f}", config, rate, seconds, seed, objective)
                    if result["abort"] or result["backlog_growth"]:
                        overloaded_from = min(overloaded_from, rate)
                self.args.max_inflight = mixed_inflight
                try:
                    for rate in design["mixed_rates"][arm]:
                        seconds = design["rate_seconds"][f"{primary:.6f}"] if rate == primary else max(
                            300, math.ceil(30_000 / rate))
                        modes = ["cheap", "mixed"]
                        rng.shuffle(modes)
                        for mode in modes:
                            self.timed(f"paired-{block}-{arm}-{rate:.6f}-{mode}", config,
                                       rate, seconds, seed, objective, mode)
                finally:
                    self.args.max_inflight = primary_inflight

    def confirm_rate(self, config, pilot, rate):
        primary = self.plan(pilot)["primary_rate"]
        seconds = max(300, math.ceil((100_000 if rate == primary else 30_000) / rate))
        for block in range(5):
            seed = 1001 + block
            order = list(ARMS)
            random.Random(seed).shuffle(order)
            for arm in order:
                self.activate(arm)
                self.timed(f"sweep-{block}-{arm}-{rate:.6f}", config, rate, seconds, seed,
                           pilot["objective_ms"])

    def mixed_primary(self, config, pilot, stage_inflight=None, only_block=None, only_arm=None):
        if stage_inflight:
            self.args.max_inflight = stage_inflight
        path = self.out / "mixed-generator.json"
        setting = {"max_inflight": self.args.max_inflight}
        if self.args.prebuild_http:
            self.engine.prepare_payloads(self.data.queries, {
                config["arms"][arm][kind] for arm in ARMS for kind in ("cheap", "expensive")})
            setting["prebuilt_http_json"] = True
        if self.args.native_http:
            setting["native_http_driver"] = True
        if path.exists() and read(path) != setting:
            raise RuntimeError("Archive existing mixed results before changing generator capacity")
        save(path, setting)
        design = self.plan(pilot)
        rate = design["primary_rate"]
        key = f"{rate:.6f}"
        seconds = design["rate_seconds"][key]
        for block in range(design["blocks"]):
            if only_block is not None and block != only_block:
                continue
            seed = 1001 + block
            order = list(ARMS)
            rng = random.Random(seed + 10000)
            rng.shuffle(order)
            for arm in order:
                modes = ["cheap", "mixed"]
                rng.shuffle(modes)
                if only_arm and arm != only_arm:
                    continue
                pairing = f"paired-{block}-{arm}-{key}"
                self.activate(arm)
                for mode in modes:
                    self.timed(f"{pairing}-{mode}", config, rate, seconds, seed,
                               pilot["objective_ms"], mode=mode)

    def diagnose(self, config, pilot):
        rate = self.plan(pilot)["primary_rate"]
        objective = pilot["objective_ms"]
        timeout = max(5, objective * .01)
        for arm in ARMS:
            self.activate(arm)
            effort = {False: config["arms"][arm]["cheap"], True: config["arms"][arm]["expensive"]}
            warmup = self.warm(effort, 10, objective, timeout)
            trace, _ = poisson_trace(rate, 60, 757, self.measure_ids)
            # Spread profiles across the interval and select at most one per query.
            selected = list(dict.fromkeys(e.query_id for e in trace))[::max(1, len(self.measure_ids) // 200)][:200]
            engine = (ProfileSampler(self.engine, self.data.queries, selected)
                      if self.args.engine == "opensearch" else self.engine)
            (origin, rows, abort), counters = self.watch(lambda: replay(
                engine, trace, effort, self.data, timeout, self.args.max_inflight, rate), diagnostics=True)
            if isinstance(engine, ProfileSampler):
                save(self.out / f"diagnostic-{arm}.profiles.json", engine.profiles)
            self.record(f"diagnostic-{arm}", rows, {"warmup": warmup, "timed": counters}, {
                **summarize(rows, origin, 60, objective), "diagnostic": True, "rate": rate, "abort": abort,
                "coverage": "OpenSearch profiles are shard execution details" if engine is not self.engine
                else "Milvus histograms are per-worker aggregates"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "prepare", "calibrate", "pilot", "retry-pilot", "plan",
                                          "primary", "mixed-primary", "diagnose", "sweep", "confirm-rate"))
    parser.add_argument("--engine", choices=("milvus", "opensearch"), required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--metric", action="append", default=[], metavar="ROLE=URL")
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--replica-only", action="store_true",
                        help="Prepare only the OpenSearch index shared by the full-copy arms")
    parser.add_argument("--max-inflight", default=128, type=int)
    parser.add_argument("--mixed-inflight", type=int, help="Record a separate generator ceiling for mixed-primary")
    parser.add_argument("--mixed-block", type=int, choices=range(1, 6),
                        help="Replay a selected one-based block")
    parser.add_argument("--mixed-arm", choices=ARMS, help="Replay a selected arm")
    parser.add_argument("--prebuild-http", action="store_true",
                        help="Pre-serialize the OpenSearch workload bodies outside timed runs")
    parser.add_argument("--native-http", type=Path,
                        help="Use the compiled Linux Go driver to time OpenSearch requests")
    parser.add_argument("--objective-ms", type=float)
    parser.add_argument("--primary-rate", type=float,
                        help="Predeclare a common offered QPS for the primary and mixed measurements")
    parser.add_argument("--rate", type=float, help="A focused offered rate for confirm-rate")
    parser.add_argument("--minimum-cheap-effort", type=int, default=16,
                        help="Minimum previously tested effort after a held-out quality miss")
    args = parser.parse_args()
    args.smoke = args.stage == "smoke"
    if not args.smoke and not args.inventory:
        parser.error("--inventory is required for the dedicated-host protocol")
    if args.stage == "confirm-rate" and (args.rate is None or args.rate <= 0):
        parser.error("confirm-rate requires a positive --rate")
    native_stages = {"pilot", "retry-pilot", "primary", "mixed-primary", "confirm-rate"}
    if args.prebuild_http and (args.stage not in native_stages or args.engine != "opensearch"):
        parser.error("--prebuild-http requires a supported OpenSearch timing stage")
    if args.native_http and not args.prebuild_http:
        parser.error("--native-http requires --prebuild-http")
    if args.replica_only and (args.engine != "opensearch" or args.stage != "prepare"):
        parser.error("--replica-only is supported only by OpenSearch prepare")
    if args.stage == "retry-pilot" and not args.native_http:
        parser.error("retry-pilot requires the native OpenSearch driver")
    if args.primary_rate is not None and (not math.isfinite(args.primary_rate) or args.primary_rate <= 0):
        parser.error("--primary-rate requires a finite positive value")
    study = Study(args)
    if args.stage in {"smoke", "prepare"}:
        if args.replica_only:
            study.engine.prepare(study.data.vectors, include_split=False)
        else:
            study.engine.prepare(study.data.vectors)
    if args.stage == "prepare":
        return
    config_file = study.out / "calibration.json"
    config = read(config_file) if config_file.exists() else study.calibrate(args.minimum_cheap_effort)
    if args.minimum_cheap_effort > config.get("minimum_effort", 16):
        raise RuntimeError("Archive the rejected operating point before recalibrating")
    if args.prebuild_http and args.stage not in {"mixed-primary", "retry-pilot"}:
        study.engine.prepare_payloads(study.data.queries, {
            arm[kind] for arm in config["arms"].values() for kind in ("cheap", "expensive")
        } | {config["fixed_effort"]})
    if args.stage in {"smoke", "calibrate", "pilot"}:
        study.isolated_trials(config)
    if args.stage == "smoke":
        for arm in ARMS:
            study.activate(arm)
            for mode in ("cheap", "mixed"):
                study.timed(f"smoke-{arm}-{mode}", config, 20, 3, 1001, 100, mode)
    if args.stage == "pilot":
        study.pilot(config)
    if args.stage == "retry-pilot":
        study.retry_pilot(config, read(study.out / "pilot.json"))
    if args.stage == "plan":
        print(json.dumps(study.plan(read(study.out / "pilot.json")), indent=2))
    if args.stage in {"primary", "sweep"}:
        study.sweep(config, read(study.out / "pilot.json"), args.stage == "primary")
    if args.stage == "mixed-primary":
        study.mixed_primary(config, read(study.out / "pilot.json"), args.mixed_inflight,
                            None if args.mixed_block is None else args.mixed_block - 1, args.mixed_arm)
    if args.stage == "diagnose":
        study.diagnose(config, read(study.out / "pilot.json"))
    if args.stage == "confirm-rate":
        study.confirm_rate(config, read(study.out / "pilot.json"), args.rate)


if __name__ == "__main__":
    main()
