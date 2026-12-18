#!/usr/bin/env python3
"""Recompute all summary CSV tables directly from committed results/ JSON files."""

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"


def rj(path):
    return json.loads(path.read_text())


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def summarize_isolated():
    rows = []
    sources = (
        ("milvus", RESULTS / "milvus-1440qps-mixed/results/peak"),
        ("opensearch", RESULTS / "opensearch-342qps-layout/results"),
    )
    for engine, folder in sources:
        for kind in ("cheap", "expensive"):
            for arm in ("A", "B", "C"):
                s = rj(folder / f"isolated-{arm}-{kind}.summary.json")
                rows.append({
                    "engine": engine,
                    "kind": kind,
                    "arm": arm,
                    "ef": s["ef"],
                    "n": s["n"],
                    "p50_ms": round(s["p50_ms"], 2),
                    "p99_ms": round(s["p99_ms"], 2),
                    "worker_cpu_ms": round(s["worker_cpu_ms_per_success"], 2),
                    "recall": round(s["recall"], 5),
                })
    return rows


def summarize_mixed(folder, rate_str, engine_name, blocks=(1, 2, 3)):
    out = []
    for arm in ("A", "B", "C"):
        c_rows = [rj(folder / f"paired-{b}-{arm}-{rate_str}-cheap.summary.json") for b in blocks]
        m_rows = [rj(folder / f"paired-{b}-{arm}-{rate_str}-mixed.summary.json") for b in blocks]
        c_p99 = [r["paired_cheap"]["p99_ms"] for r in c_rows]
        m_p99 = [r["paired_cheap"]["p99_ms"] for r in m_rows]
        e_p99 = [r["expensive"]["p99_ms"] for r in m_rows]
        ratios = [m / c for m, c in zip(m_p99, c_p99)]
        out.append({
            "engine": engine_name,
            "arm": arm,
            "offered_qps": int(float(rate_str)),
            "blocks": len(blocks),
            "cheap_ef": c_rows[0]["efforts"]["cheap"],
            "expensive_ef": m_rows[0]["efforts"]["expensive"],
            "cheap_only_p99_ms": round(statistics.median(c_p99), 2),
            "mixed_cheap95_p99_ms": round(statistics.median(m_p99), 2),
            "slowdown_ratio": round(statistics.median(ratios), 2),
            "expensive_p99_ms": round(statistics.median(e_p99), 2),
            "worker_cpu_cheap_ms": round(statistics.median(r["worker_cpu_ms_per_success"] for r in c_rows), 2),
            "worker_cpu_mixed_ms": round(statistics.median(r["worker_cpu_ms_per_success"] for r in m_rows), 2),
            "cheap_recall": round(statistics.median(r["paired_cheap"]["recall"] for r in c_rows), 5),
            "expensive_recall": round(statistics.median(r["expensive"]["recall"] for r in m_rows), 5),
            "passed_cheap_blocks": sum(r["passed"] for r in c_rows),
            "passed_mixed_blocks": sum(r["passed"] for r in m_rows),
            "total_errors": sum(r["errors"] for r in c_rows + m_rows),
        })
    return out


def summarize_2proxy_capacity():
    res = RESULTS / "milvus-2proxy-capacity/results"
    rows = []
    for arm in ("A", "B", "C"):
        files = sorted(res.glob(f"pilot-{arm}-*.summary.json"), key=lambda p: int(p.stem.split("-")[2].split(".")[0]))
        files += sorted(res.glob(f"confirm-{arm}-*.summary.json"))
        for p in files:
            s = rj(p)
            sec = s["seconds"]
            succ = s["successful"]
            cm = s["component_cpu_ms_per_success"]
            # Active-window CPU cores = total CPU seconds / timed window seconds.
            # (Original component_cpu_cores in raw JSON divided by outer span dt, which included
            # driver subprocess launch and JSON decode overhead.)
            active = {k: v * succ / 1000.0 / sec for k, v in cm.items()}
            rows.append({
                "run": p.name.removesuffix(".summary.json"),
                "arm": arm,
                "ef": s["efforts"]["cheap"],
                "offered_qps": s["rate"],
                "seconds": sec,
                "p50_ms": round(s["p50_ms"], 2),
                "p95_ms": round(s["p95_ms"], 2),
                "p99_ms": round(s["p99_ms"], 2),
                "recall": round(s["recall"], 5),
                "worker_cpu_ms": round(s["worker_cpu_ms_per_success"], 2),
                "worker_a_cores": round(active["worker-a"], 2),
                "worker_b_cores": round(active["worker-b"], 2),
                "proxy_a_cores": round(active["proxy-a"], 2),
                "proxy_b_cores": round(active["proxy-b"], 2),
                "streaming_a_cores": round(active["streaming-a"], 2),
                "streaming_b_cores": round(active["streaming-b"], 2),
                "errors": s["errors"],
                "passed": s["passed"],
            })
    return rows


def summarize_os_pilot():
    res = RESULTS / "opensearch-342qps-layout/results"
    pilot = rj(res / "pilot.json")
    rows = []
    for arm in ("A", "B", "C"):
        cap = pilot["capacities"][arm]
        passed_rate = cap["passed"]
        s_pass = rj(res / f"pilot-{arm}-{passed_rate:.6f}.summary.json")
        next_rate = cap["failed"] if cap["failed"] is not None else cap["generator_limited_above"]
        next_kind = "slo_fail" if cap["failed"] is not None else "generator_limited"
        s_next = rj(res / f"pilot-{arm}-{next_rate:.6f}.summary.json") if next_rate is not None else None
        rows.append({
            "engine": "opensearch",
            "arm": arm,
            "ef": s_pass["efforts"]["cheap"],
            "highest_passing_qps": int(passed_rate),
            "passing_p99_ms": round(s_pass["p99_ms"], 2),
            "passing_worker_cpu_ms": round(s_pass["worker_cpu_ms_per_success"], 2),
            "next_tested_qps": int(next_rate) if next_rate is not None else "",
            "next_limit_type": next_kind,
            "next_p99_ms": round(s_next["p99_ms"], 2) if s_next else "",
            "boundary_verified": cap["boundary_verified"],
        })
    return rows


def summarize_os_342_layout():
    res = RESULTS / "opensearch-342qps-layout/results"
    rows = []
    for arm in ("A", "B", "C"):
        blks = [rj(res / f"sweep-{b}-{arm}-342.000000.summary.json") for b in range(5)]
        rows.append({
            "engine": "opensearch",
            "arm": arm,
            "offered_qps": 342,
            "blocks": 5,
            "ef": blks[0]["efforts"]["cheap"],
            "p50_ms": round(statistics.median(r["p50_ms"] for r in blks), 2),
            "p99_ms": round(statistics.median(r["p99_ms"] for r in blks), 2),
            "worker_cpu_ms": round(statistics.median(r["worker_cpu_ms_per_success"] for r in blks), 2),
            "recall": round(statistics.median(r["recall"] for r in blks), 5),
            "passed_blocks": sum(r["passed"] for r in blks),
        })
    return rows


def main():
    iso = summarize_isolated()
    cap = summarize_2proxy_capacity()
    os_pilot = summarize_os_pilot()
    m_mixed = summarize_mixed(RESULTS / "milvus-1440qps-mixed/results/peak", "1440", "milvus")
    o_mixed = summarize_mixed(RESULTS / "opensearch-1368qps-mixed/results/peak", "1368.000000", "opensearch")
    os342 = summarize_os_342_layout()

    write_csv(TABLES / "isolated-probes.csv", list(iso[0].keys()), iso)
    write_csv(TABLES / "milvus-2proxy-capacity.csv", list(cap[0].keys()), cap)
    write_csv(TABLES / "opensearch-pilot-capacity.csv", list(os_pilot[0].keys()), os_pilot)
    write_csv(TABLES / "milvus-1440qps-mixed.csv", list(m_mixed[0].keys()), m_mixed)
    write_csv(TABLES / "opensearch-1368qps-mixed.csv", list(o_mixed[0].keys()), o_mixed)
    write_csv(TABLES / "opensearch-342qps-layout.csv", list(os342[0].keys()), os342)

    print("=== ISOLATED PROBES ===")
    for r in iso:
        print(f"  {r['engine']:10s} {r['kind']:9s} Arm {r['arm']}: ef={r['ef']:4d} p50={r['p50_ms']:5.2f} ms p99={r['p99_ms']:5.2f} ms wCPU={r['worker_cpu_ms']:5.2f} ms rec={100*r['recall']:.2f}%")

    print("\n=== MILVUS 2-PROXY CAPACITY (28 ms SLO, ACTIVE-WINDOW CPU CORES) ===")
    for r in cap:
        if r["run"] in ("pilot-A-1800", "pilot-A-1900", "pilot-B-1900", "pilot-B-2000", "pilot-C-4000", "pilot-C-4100", "confirm-C-4000"):
            print(f"  {r['run']:16s}: p50={r['p50_ms']:5.2f} p99={r['p99_ms']:5.2f} W=({r['worker_a_cores']:.2f}c,{r['worker_b_cores']:.2f}c) P=({r['proxy_a_cores']:.2f}c,{r['proxy_b_cores']:.2f}c) S=({r['streaming_a_cores']:.2f}c,{r['streaming_b_cores']:.2f}c) pass={r['passed']}")

    print("\n=== OPENSEARCH PILOT CAPACITY (28 ms SLO, WITHIN-ENGINE BOUNDS) ===")
    for r in os_pilot:
        bound = "=" if r["boundary_verified"] else ">="
        print(f"  Arm {r['arm']}: {bound}{r['highest_passing_qps']:4d} QPS (p99={r['passing_p99_ms']:5.2f} ms, wCPU={r['passing_worker_cpu_ms']:.2f} ms) | next={r['next_tested_qps']} ({r['next_limit_type']}, p99={r['next_p99_ms']} ms)")

    print("\n=== MILVUS 1,440 QPS MIXED (3 BLOCKS) ===")
    for r in m_mixed:
        print(f"  Arm {r['arm']}: cheap95_p99 {r['cheap_only_p99_ms']:5.2f} -> {r['mixed_cheap95_p99_ms']:5.2f} ms ({r['slowdown_ratio']:.2f}x) | exp_p99={r['expensive_p99_ms']:5.2f} ms | wCPU={r['worker_cpu_mixed_ms']:.2f} ms | pass={r['passed_mixed_blocks']}/3")

    print("\n=== OPENSEARCH 1,368 QPS MIXED (3 BLOCKS) ===")
    for r in o_mixed:
        print(f"  Arm {r['arm']}: cheap95_p99 {r['cheap_only_p99_ms']:5.2f} -> {r['mixed_cheap95_p99_ms']:5.2f} ms ({r['slowdown_ratio']:.2f}x) | exp_p99={r['expensive_p99_ms']:5.2f} ms | wCPU={r['worker_cpu_mixed_ms']:.2f} ms | pass={r['passed_mixed_blocks']}/3")


if __name__ == "__main__":
    main()
