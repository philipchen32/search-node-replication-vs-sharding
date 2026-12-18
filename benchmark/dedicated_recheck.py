"""Dedicated SIFT1M rerun. Only use disposable, fresh clusters."""

import argparse
from pathlib import Path
import random

import numpy as np

import engines
from protocol import minimum_effort
from run import Study, read, save


def measured_recall(study, curve, effort):
    if effort not in curve:
        rows = study.isolated(effort, study.calibration_ids)
        curve[effort] = float(np.mean([row["recall"] for row in rows]))
    return curve[effort]


def setup(study, count, os_engine):
    if os_engine:
        study.engine.prepare(study.data.vectors, include_split=False)
    else:
        study.engine.prepare(study.data.vectors, flush_groups=count)
    study.activate("C")
    if not os_engine and len(study.placement["segments"]) != count:
        raise RuntimeError(f"Wrong segment count {study.placement}")
    routes = study.routes()
    save(study.out / "comparison-routing.json", routes)
    if not routes["verified"]:
        raise RuntimeError("Routing mismatch")


def compare(study, targets, floors):
    path = study.out / "efforts.json"
    prev = read(path) if path.exists() else {"curve": {}, "settings": {}}
    curve = {int(k): v for k, v in prev["curve"].items()}
    settings = {float(k): v for k, v in prev["settings"].items()}
    for target in targets:
        effort = minimum_effort(lambda ef: measured_recall(study, curve, ef), floors[target])
        if effort is None:
            if target != 0.999:
                raise RuntimeError("Unattainable calibration floor")
            effort = minimum_effort(lambda ef: measured_recall(study, curve, ef), 0.9992) or 1024
            print("Calibration margin missed, using fallback", effort, curve[effort])
            save(study.out / "margin-miss.json", {"fallback": 0.9992, "selected": effort, "curve": curve})
        settings[target] = effort
        save(study.out / "efforts.json", {"curve": curve, "settings": settings, "floors": floors})
        print("Calibrated", target, effort, curve[effort])
        config = {"arms": {"C": {"cheap": effort, "expensive": effort}}}
        for b in range(1, 4):
            study.timed(f"compare-{target}-block-{b}", config, 342, 300, 1000 + b, 28)
    return settings[0.99]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, choices=["milvus", "opensearch"])
    parser.add_argument("--url", required=True)
    parser.add_argument("--metric", action="append", default=[])
    parser.add_argument("--native-http", type=Path)
    args = parser.parse_args()

    args.data = Path("data/sift-128-euclidean.hdf5")
    args.inventory = Path("inventory.json")
    args.smoke = False
    args.max_inflight = 256
    native = args.native_http
    args.native_http = None
    args.prebuild_http = False
    args.objective_ms = 28
    args.primary_rate = 342
    args.out = Path("results")

    os_engine = args.engine == "opensearch"
    floors = {0.99: 0.992, 0.95: 0.9535, 0.98: 0.982, 0.999: 0.99945}
    study = Study(args)

    setup(study, 1, os_engine)
    ef = compare(study, list(floors), floors)
    args.native_http = native
    args.prebuild_http = bool(native)
    for rate in ([3200] if os_engine else [640, 1368, 3200]):
        cfg = {"arms": {"C": {"cheap": ef, "expensive": ef}}}
        if os_engine:
            study.engine.prepare_payloads(study.data.queries, {ef})
        result = None
        for b in range(1, 4):
            result = study.timed(f"capacity-check-0.99-{rate}-{b}", cfg, rate, 300, 1000 + b, 28)
            if not result["passed"] or result["recall"] < 0.99:
                break
        if result is None or not result["passed"] or result["recall"] < 0.99:
            break

    if not os_engine:
        study.engine.client.release_collection(engines.NAME)
        engines.NAME += "_eight"
        args.out = Path("results/eight")
        control = Study(args)
        setup(control, 8, os_engine)
        compare(control, [0.99], floors)
    else:
        args.out = Path("results/peak")
        args.primary_rate = 1368
        peak = Study(args)
        peak.engine.prepare(peak.data.vectors, include_split=True)
        config = {"arms": {k: {"cheap": v, "expensive": v * 16} for k, v in zip("ABC", [96, 64, 96])}}
        save(peak.out / "config.json", config)
        peak.engine.prepare_payloads(peak.data.queries, {64, 96, 1024, 1536})
        for b in (1, 2, 3):
            rng = random.Random(11001 + b)
            arms = list("ABC")
            rng.shuffle(arms)
            for arm in arms:
                peak.activate(arm)
                if b == 1:
                    routes = peak.routes()
                    save(peak.out / f"routing-{arm}.json", routes)
                    if not routes["verified"]:
                        raise RuntimeError("Routing mismatch")
                modes = ["cheap", "mixed"]
                rng.shuffle(modes)
                for mode in modes:
                    peak.timed(f"paired-{b}-{arm}-1368.000000-{mode}", config, 1368, 300, 1001 + b, 28, mode)


if __name__ == "__main__":
    main()
