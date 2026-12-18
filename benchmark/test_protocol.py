"""Deterministic checks for workload pacing, scoring, and summary recomputation."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from native_http import replay_native
from protocol import Arrival, minimum_effort, poisson_trace, quantile, recall_at_10, replay, summarize
from run import worker_cpu

ROOT = Path(__file__).resolve().parent.parent


class Search:
    def search(self, vector, effort, timeout):
        if vector == [1]:
            raise TimeoutError("deadline exceeded")
        return [(i, 0.0) for i in range(10)]


DATA = SimpleNamespace(queries=[[0], [1]], neighbors=[list(range(10)), list(range(10))])


class ProtocolTest(unittest.TestCase):
    def test_pairing(self):
        cheap, mixed = poisson_trace(100, 2, 42, [1, 2, 3, 4])
        self.assertEqual((cheap, mixed), poisson_trace(100, 2, 42, [1, 2, 3, 4]))
        self.assertEqual([x.__dict__ | {"expensive": False} for x in mixed], [x.__dict__ for x in cheap])
        self.assertEqual(sum(x.expensive for x in mixed), int(.05 * len(cheap)))
        self.assertEqual({x.query_id for x in cheap[:4]}, {1, 2, 3, 4})
        self.assertTrue(all(a.offset < b.offset for a, b in zip(cheap, cheap[1:])))

    def test_open_loop_and_timeout(self):
        events = [Arrival(0, 0, 0, False), Arrival(1, .01, 1, True)]
        origin, rows, abort = replay(Search(), events, {False: 32, True: 512}, DATA, 5, 2, 100)
        self.assertIsNone(abort)
        self.assertEqual([r["status"] for r in rows], ["ok", "timeout"])
        self.assertGreater(rows[1]["scheduled"] - origin, .009)
        self.assertEqual(rows[0]["recall"], 1.0)
        self.assertIsNone(rows[1]["recall"])
        stats = summarize(rows, origin, .10, 100)
        self.assertEqual(stats["objective_misses"], 1)
        self.assertTrue(stats["all_p99_censored"])
        self.assertIsNone(stats["all_p99_ms"])

    def test_native_results_preserve_arrival_order_and_recall(self):
        arrivals = [Arrival(0, 0, 0, False), Arrival(1, .01, 1, True)]
        fake_engine = SimpleNamespace(url="http://fixture", index="fixture",
                                      payloads={(id(DATA.queries[0]), 32): b"{}",
                                                (id(DATA.queries[1]), 256): b"{}"})
        response = {"origin_ns": 10**9, "abort": "", "rows": [
            {"status": "ok", "sent_ns": 10**9, "completed_ns": 10**9 + 1000,
             "hits": [[i, 0] for i in range(10)]},
            {"status": "dropped", "sent_ns": 0, "completed_ns": 1010000000},
        ]}
        completed = SimpleNamespace(stdout=json.dumps(response).encode())
        with patch("native_http.subprocess.run", return_value=completed):
            origin, rows, abort = replay_native("fake", fake_engine, arrivals, {False: 32, True: 256},
                                                DATA, 5, 8, 100)
        self.assertEqual(origin, 1)
        self.assertIsNone(abort)
        self.assertEqual([row["request_id"] for row in rows], [0, 1])
        self.assertEqual(rows[0]["recall"], 1)
        self.assertIsNone(rows[1]["sent"])
        self.assertEqual(rows[1]["scheduled"], 1.01)

    def test_recall_percentiles_and_effort_bracket(self):
        self.assertEqual(recall_at_10([(i, 0) for i in range(5, 15)], list(range(10))), .5)
        self.assertEqual(quantile(list(range(1, 101)), .99), 99)
        self.assertIsNone(quantile([], .99))
        self.assertEqual(minimum_effort(lambda effort: min(effort / 32, 1), .98), 32)
        self.assertIsNone(minimum_effort(lambda effort: .97, .98, 32))

    def test_cpu(self):
        samples = [{"t": t, "services": {node: {"cpu_seconds": t * n}
                    for node, n in (("worker-a", .2), ("worker-b", .3))}} for t in (10, 20)]
        self.assertEqual(worker_cpu(samples), {"seconds": 5, "duration": 10})
        self.assertIsNone(worker_cpu(samples[:1]))

    def test_fixed_fixture_passes_and_detects_client_delay(self):
        rows = [{"scheduled": i * .1, "sent": i * .1 + .0001, "completed": i * .1 + .010,
                 "status": "ok", "error": None, "recall": 1.0} for i in range(100)]
        summary = summarize(rows, 0, 10, 25)
        self.assertTrue(summary["passed"])
        self.assertAlmostEqual(summary["all_p99_ms"], 10)
        self.assertEqual(summary["completed_qps"], 10)
        delayed = [r | {"sent": r["sent"] + .002} for r in rows]
        self.assertTrue(summarize(delayed, 0, 10, 25)["client_limited"])

    def test_summarize_recomputes_committed_tables(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import summarize as mod
            iso = mod.summarize_isolated()
            cap = mod.summarize_2proxy_capacity()
            os_pilot = mod.summarize_os_pilot()
            self.assertEqual(len(iso), 12)
            self.assertTrue(any(r["run"] == "confirm-C-4000" and r["passed"] for r in cap))
            self.assertEqual([r["arm"] for r in os_pilot], ["A", "B", "C"])
        finally:
            sys.path.pop(0)


if __name__ == "__main__":
    unittest.main()
