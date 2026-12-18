"""Workload generation and analysis shared by the two engine adapters."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import heapq
import math
import time

import numpy as np


@dataclass(frozen=True)
class Arrival:
    request_id: int
    offset: float
    query_id: int
    expensive: bool


def poisson_trace(rate, seconds, seed, query_ids):
    arrivals, ordering, replace = np.random.SeedSequence(seed).spawn(3)
    rng = np.random.default_rng(arrivals)
    queries = np.random.default_rng(ordering)
    trace = []
    offset = 0.0
    while (offset := offset + rng.exponential(1 / rate)) < seconds:
        i = len(trace)
        if i % len(query_ids) == 0:
            order = queries.permutation(query_ids)
        trace.append(Arrival(i, offset, int(order[i % len(order)]), False))
    selected = set(np.random.default_rng(replace).choice(len(trace), size=int(len(trace) * .05), replace=False))
    return trace, [
        Arrival(event.request_id, event.offset, event.query_id, event.request_id in selected) for event in trace
    ]


def recall_at_10(hits, truth):
    return len(set(hit[0] for hit in hits) & set(truth[:10])) / 10


def minimum_effort(probe, floor, limit=1024):
    """Bracket the calibrated recall target, then refine discrete effort to one step."""
    low, high = 9, 10
    while probe(high) < floor and high < limit:
        low, high = high, min(high * 2, limit)
    if probe(high) < floor:
        return None
    while high - low > 1:
        middle = (high + low) // 2
        if probe(middle) >= floor:
            high = middle
        else:
            low = middle
    return high


def request(engine, event, planned, effort, dataset, timeout):
    sent = time.monotonic()
    response = []
    error = None
    try:
        response = engine.search(dataset.queries[event.query_id], effort[event.expensive], timeout)
        if len(response) != 10 or len({hit[0] for hit in response}) != 10:
            raise ValueError(f"Expected ten unique IDs, received {len(response)} hits")
        status = "ok"
    except Exception as exc:
        error = str(exc)
        detail = error.lower().replace("_", " ")
        status = "timeout" if isinstance(exc, TimeoutError) or "timeout" in detail or (
            "deadline exceeded" in detail) else "error"
    return {
        **event.__dict__, "scheduled": planned, "sent": sent, "completed": time.monotonic(),
        "status": status, "error": error, "hits": response,
        "recall": recall_at_10(response, dataset.neighbors[event.query_id]) if status == "ok" else None,
    }


def replay(engine, trace, effort, dataset, timeout, max_inflight, rate):
    origin = time.monotonic() + .10
    pending, rows = set(), []
    errors = []
    abort = None
    checks_at = 1
    with ThreadPoolExecutor(max_workers=max_inflight) as executor:
        for event in trace:
            planned = origin + event.offset
            if not abort:
                remaining = planned - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
                done = {future for future in pending if future.done()}
                pending.difference_update(done)
                for future in done:
                    row = future.result()
                    rows.append(row)
                    if row["status"] != "ok":
                        heapq.heappush(errors, row["completed"])
                if len(pending) > 5 * rate:
                    abort = "backlog exceeded five seconds of offered traffic"
                if event.offset >= checks_at:
                    checks_at += 1
                    if event.offset >= 30:
                        while errors and errors[0] < planned - 30:
                            heapq.heappop(errors)
                        if len(errors) > .05 * 30 * rate:
                            abort = "over 5% errors in the last 30 seconds"
            if abort or len(pending) >= max_inflight:
                completed = max(planned, time.monotonic())
                if not abort:
                    heapq.heappush(errors, completed)
                rows.append({
                    **event.__dict__, "scheduled": planned, "sent": None,
                    "completed": completed, "status": "dropped",
                    "error": abort or "client concurrency ceiling", "hits": [], "recall": None,
                })
            else:
                pending.add(executor.submit(request, engine, event, planned, effort, dataset, timeout))
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            rows.extend(future.result() for future in done)
    return origin, sorted(rows, key=lambda row: row["request_id"]), abort


def quantile(values, q):
    """Nearest-rank quantile, including infinity for failed requests."""
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(q * len(values)) - 1)]


def summarize(rows, origin, seconds, objective_ms):
    good = [row for row in rows if row["status"] == "ok"]
    latency = [(row["completed"] - row["scheduled"]) * 1000 for row in good]
    service = [(row["completed"] - row["sent"]) * 1000 for row in good]
    dispatch = [(row["sent"] - row["scheduled"]) * 1000 for row in rows if row["sent"] is not None]
    all_request_p99 = quantile(latency + [math.inf] * (len(rows) - len(good)), .99)
    dispatch_p99 = quantile(dispatch, .99)
    backlog = []
    for t in range(10, int(seconds) + 1, 10):
        backlog.append(sum(row["scheduled"] < origin + t <= row["completed"] for row in rows))
    changes = np.diff(backlog[-7:])
    growth = bool(len(changes) == 6 and sum(changes > 0) >= 5
                  and sum(changes) > len(rows) / seconds)
    completed_on_time = sum(row["completed"] <= origin + seconds for row in good)
    client_limited = (dispatch_p99 is None or dispatch_p99 > .05 * objective_ms
                      or any(row["error"] == "client concurrency ceiling" for row in rows))
    error_rate = (len(rows) - len(good)) / len(rows) if rows else 1.0
    censored = (not latency or math.isinf(all_request_p99)
                or sum(row["status"] in {"timeout", "dropped"} for row in rows) >= .01 * len(rows))
    return {
        "n": len(rows), "successful": len(good), "offered_qps": len(rows) / seconds,
        "completed_qps": completed_on_time / seconds, "errors": len(rows) - len(good),
        "error_fraction": error_rate, "all_p99_censored": censored,
        "all_p99_ms": None if censored else all_request_p99,
        "p50_ms": quantile(latency, .5), "p95_ms": quantile(latency, .95),
        "p99_ms": quantile(latency, .99), "service_p99_ms": quantile(service, .99),
        "dispatch_p99_ms": dispatch_p99,
        "objective_misses": len(rows) - sum(value <= objective_ms for value in latency),
        "recall": float(np.mean([row["recall"] for row in good])) if good else None,
        "client_limited": client_limited, "backlog_10s": backlog, "backlog_growth": growth,
        "passed": bool(not censored and not client_limited and all_request_p99 <= objective_ms
                       and completed_on_time >= .99 * len(rows) and error_rate < .001 and not growth),
    }
