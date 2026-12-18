"""Clean 2-Proxy Milvus A/B/C capacity test with full Worker + Proxy + StreamingNode CPU attribution."""

import argparse
import csv
import gzip
import json
import math
import time
from pathlib import Path

import requests

import engines
from clean_milvus_recheck import CleanRunner, MAIN_COL, SPLIT_COL, extract_diag_deltas
from native_milvus import replay_milvus_native
from protocol import poisson_trace, summarize
from run import read, save


def scrape_cpu_seconds(url_map):
    out = {}
    for name, url in url_map.items():
        r = requests.get(url, timeout=5)
        r.raise_for_status()
        cpu = None
        rss = None
        for line in r.text.splitlines():
            if line.startswith("process_cpu_seconds_total "):
                cpu = float(line.split()[1])
            elif line.startswith("process_resident_memory_bytes "):
                rss = float(line.split()[1])
        out[name] = {"cpu_seconds": cpu, "resident_bytes": rss}
    return out


class TwoProxyRunner(CleanRunner):
    def __init__(self, args):
        super().__init__(args)
        self.proxy_urls = args.proxy_urls
        self.extra_metrics = dict(pair.split("=", 1) for pair in args.extra_metric)

    def warmup(self, col_name, effort_dict, rate, seconds=45):
        pmap = self.get_payloads(col_name, effort_dict.values())
        w_rate = min(rate, 342)
        trace, _ = poisson_trace(w_rate, seconds, 700, self.measure_ids)
        _, rows, abort = replay_milvus_native(
            self.driver, self.proxy_urls, pmap, trace, effort_dict,
            self.data, 5.0, self.max_inflight, w_rate, conns=self.conns
        )
        errs = sum(1 for r in rows if r["status"] != "ok")
        if abort or errs > 0:
            raise RuntimeError(f"Warmup failed: abort={abort} errs={errs}")

    def verify_driver_parity(self, col_name, ef=95):
        # Verify against both ProxyA and ProxyB via round-robin
        engines.NAME = col_name
        qids = [int(q) for q in self.measure_ids[:20]]
        py_res = {q: self.engine.search(self.data.queries[q], ef, 10) for q in qids}
        from protocol import Arrival
        trace = [Arrival(i, i * 0.02, q, False) for i, q in enumerate(qids)]
        pmap = self.get_payloads(col_name, [ef])
        _, rows, abort = replay_milvus_native(
            self.driver, self.proxy_urls, pmap, trace, {False: ef, True: ef},
            self.data, 10.0, 16, 50.0, conns=self.conns
        )
        assert not abort, f"Parity check aborted: {abort}"
        for row in rows:
            assert row["status"] == "ok", f"Parity check failed: {row}"
            want = py_res[row["query_id"]]
            got = row["hits"]
            assert [x[0] for x in got] == [x[0] for x in want], f"ID mismatch: {got} vs {want}"
            for (_, sg), (_, sw) in zip(got, want):
                assert math.isclose(sg, sw, rel_tol=1e-5, abs_tol=1e-5), f"Score mismatch: {sg} vs {sw}"
        print(f"Parity verified across {len(self.proxy_urls)} Proxies on 20 queries (ef={ef})", flush=True)

    def run_window(self, out_dir, label, col_name, effort_dict, rate, seconds, seed, objective_ms=28, mode="cheap"):
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{label}.summary.json"
        if path.exists():
            return read(path)
        engines.NAME = col_name
        pmap = self.get_payloads(col_name, effort_dict.values())
        cheap_trace, mixed_trace = poisson_trace(rate, seconds, seed, self.measure_ids)
        held_out = {e.request_id for e in mixed_trace if not e.expensive}
        trace = mixed_trace if mode == "mixed" else cheap_trace
        timeout = max(5.0, objective_ms * 0.01)

        t0 = time.monotonic()
        before = {"t": t0, "epoch_ns": time.time_ns(), "services": self.engine.counters(diagnostics=True)}
        extra_before = scrape_cpu_seconds(self.extra_metrics)
        origin, rows, abort = replay_milvus_native(
            self.driver, self.proxy_urls, pmap, trace, effort_dict,
            self.data, timeout, self.max_inflight, rate, conns=self.conns
        )
        extra_after = scrape_cpu_seconds(self.extra_metrics)
        t1 = time.monotonic()
        after = {"t": t1, "epoch_ns": time.time_ns(), "services": self.engine.counters(diagnostics=True)}

        placement_after = self.engine.placement(self.active_arm, self.n)
        if placement_after != self.placement:
            raise RuntimeError(f"Placement changed during {label}")

        summary = summarize(rows, origin, seconds, objective_ms)
        paired = summarize([r for r in rows if r["request_id"] in held_out], origin, seconds, objective_ms)
        diag = extract_diag_deltas(before["services"], after["services"])
        succ = max(1, summary["successful"])
        summary["worker_cpu_ms_per_success"] = 1000 * diag["total_cpu_seconds"] / succ

        comp_cores = {}
        comp_ms = {}
        # Divide CPU seconds by the timed measurement window (seconds), not dt, so
        # subprocess launch and JSON decode overhead do not dilute active-window CPU.
        for w, info in diag["workers"].items():
            comp_cores[w] = info["cpu_seconds"] / seconds
            comp_ms[w] = 1000 * info["cpu_seconds"] / succ
        for name in sorted(self.extra_metrics):
            dcpu = (extra_after[name]["cpu_seconds"] or 0) - (extra_before[name]["cpu_seconds"] or 0)
            comp_cores[name] = dcpu / seconds
            comp_ms[name] = 1000 * dcpu / succ

        summary.update({
            "collection": col_name, "arm": self.active_arm, "rate": rate, "seconds": seconds,
            "seed": seed, "mode": mode, "objective_ms": objective_ms,
            "generator_max_inflight": self.max_inflight, "driver": "native-go-grpc-2proxy",
            "conns": self.conns, "proxy_count": len(self.proxy_urls),
            "efforts": {"cheap": effort_dict[False], "expensive": effort_dict[True]},
            "abort": abort, "paired_cheap": paired,
            "vector_latency_mean_ms": diag["vector_latency_mean_ms"],
            "reduce_latency_mean_ms": diag["reduce_latency_mean_ms"],
            "worker_diagnostics": diag["workers"],
            "component_cpu_cores": comp_cores,
            "component_cpu_ms_per_success": comp_ms,
            "placement_after": placement_after,
        })

        with gzip.open(out_dir / f"{label}.requests.csv.gz", "wt", newline="") as stream:
            fieldnames = ["engine", "version", "arm", "run", *rows[0].keys()]
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows({
                "engine": "milvus", "version": self.engine.version,
                "arm": self.active_arm, "run": label, **row, "hits": json.dumps(row["hits"])
            } for row in rows)

        save(out_dir / f"{label}.counters.json", {
            "timed": [before, after],
            "extra_before": extra_before,
            "extra_after": extra_after,
        })
        save(path, summary)
        print(
            f"{label:22s}: p50={summary['p50_ms']:5.2f} p95={summary['p95_ms']:5.2f} p99={summary['p99_ms']:5.2f} "
            f"wCPU={summary['worker_cpu_ms_per_success']:.2f}ms rec={summary['recall']:.5f} "
            f"W=({comp_cores.get('worker-a',0):.2f}c,{comp_cores.get('worker-b',0):.2f}c) "
            f"P=({comp_cores.get('proxy-a',0):.2f}c,{comp_cores.get('proxy-b',0):.2f}c) "
            f"S=({comp_cores.get('streaming-a',0):.2f}c,{comp_cores.get('streaming-b',0):.2f}c) "
            f"err={summary['errors']} clim={summary['client_limited']} pass={summary['passed']}",
            flush=True,
        )
        return summary


def sweep_arm(runner, arm, col, segs, ef, rates, confirm_sec=0):
    runner.activate(col, arm, expected_segments=segs)
    eff = {False: ef, True: ef}
    runner.warmup(col, eff, 342, seconds=30)
    lo, hi = 0, None
    for rate in rates:
        r = runner.run_window(runner.out, f"pilot-{arm}-{rate}", col, eff, rate, 60, 831, 28, "cheap")
        if r["passed"]:
            lo = rate
        else:
            hi = rate
            break
    # Binary refinement up to 2 steps if gap > 120 QPS
    for _ in range(2):
        if hi is None or hi - lo <= 120:
            break
        mid = int(round((lo + hi) / 2.0 / 20.0) * 20)
        if mid <= lo or mid >= hi:
            break
        r = runner.run_window(runner.out, f"pilot-{arm}-{mid}", col, eff, mid, 60, 831, 28, "cheap")
        if r["passed"]:
            lo = mid
        else:
            hi = mid
    confirm = None
    if confirm_sec and lo > 0:
        confirm = runner.run_window(runner.out, f"confirm-{arm}-{lo}", col, eff, lo, confirm_sec, 1001, 28, "cheap")
    return {"arm": arm, "ef": ef, "last_pass": lo, "first_fail": hi, "confirm": confirm}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True, help="Primary proxy URL for admin API")
    p.add_argument("--proxy-url", dest="proxy_urls", action="append", required=True)
    p.add_argument("--metric", action="append", required=True)
    p.add_argument("--extra-metric", action="append", default=[])
    p.add_argument("--driver", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/sift-128-euclidean.hdf5"))
    p.add_argument("--inventory", type=Path, default=Path("inventory.json"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--conns", type=int, default=12)
    p.add_argument("--max-inflight", type=int, default=512)
    args = p.parse_args()

    runner = TwoProxyRunner(args)

    # Prepare both collections: 1-segment (A/C) and 2-segment (B)
    runner.ensure_collection(MAIN_COL, flush_groups=1)
    runner.ensure_collection(SPLIT_COL, flush_groups=2)

    runner.activate(MAIN_COL, "C", expected_segments=1)
    runner.verify_driver_parity(MAIN_COL, ef=95)

    res = {}
    print("\n=== ARM C (2 FULL COPIES, 1x1M EACH, ef=95, 2 PROXIES) ===", flush=True)
    res["C"] = sweep_arm(runner, "C", MAIN_COL, 1, 95, [2000, 2400, 2800, 3200, 3600, 4000, 4400], confirm_sec=180)

    print("\n=== ARM A (1 MACHINE, 1x1M, ef=95, 2 PROXIES) ===", flush=True)
    res["A"] = sweep_arm(runner, "A", MAIN_COL, 1, 95, [1600, 1800, 2000, 2200, 2400], confirm_sec=0)

    print("\n=== ARM B (SPLIT INDEX, 2x500K, ef=67, 2 PROXIES) ===", flush=True)
    res["B"] = sweep_arm(runner, "B", SPLIT_COL, 2, 67, [1400, 1600, 1800, 2000, 2200], confirm_sec=0)

    summary = {k: {fk: fv for fk, fv in v.items() if fk != "confirm"} for k, v in res.items()}
    if res["C"]["confirm"]:
        summary["C"]["confirm_passed"] = res["C"]["confirm"]["passed"]
        summary["C"]["confirm_p50_ms"] = res["C"]["confirm"]["p50_ms"]
        summary["C"]["confirm_p99_ms"] = res["C"]["confirm"]["p99_ms"]
        summary["C"]["confirm_component_cores"] = res["C"]["confirm"]["component_cpu_cores"]
    save(runner.out / "two-proxy-abc-summary.json", summary)
    print(f"\nTWO-PROXY A/B/C COMPLETE: {json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
