# Methodology, Configuration, and Known Limits

This document records the exact engine settings, measurement definitions, known limits, and methodological bugs caught before the final runs reported in [README.md](README.md).

## Pinned images and cluster topologies

Pinned container images (in [infra/deploy-milvus.sh](infra/deploy-milvus.sh) and [infra/deploy-opensearch.sh](infra/deploy-opensearch.sh)):

- **Milvus 3.0.5:** `milvusdb/milvus:v3.0.5@sha256:b9b79b4a284b41cd12d60abc418310f84621fa4c977d409b38f501519a7ccf8a`
- **OpenSearch 3.6.0:** `opensearchproject/opensearch:3.6.0@sha256:b5dd1512af2a99748c942cfbbd7f32162623336b210667d0fc6333c6321f171d`

All hosts were `m7i-flex.large` instances (`us-east-2a`, Intel Xeon Platinum 8488C, 2 vCPUs / 1 physical core with 2 hyperthreads, 8 GiB RAM, 40 GiB gp3 root volume). Worker containers were capped at `--cpus 2 --memory 7g`:

- **Milvus (6 hosts for 1-Proxy mixed study; 7 hosts for 2-Proxy capacity study):** `WorkerA`, `WorkerB` (QueryNodes), `Proxy` (or `ProxyA` + `ProxyB`), `Streaming` (dedicated StreamingNode), `Support` (`etcd`, `minio`, `mixcoord`, `datanode`, second `streamingnode`), and `Generator`.
- **OpenSearch (4 hosts):** `WorkerA`, `WorkerB` (data nodes, `3 GiB` JVM heap / `4 GiB` off-heap for FAISS), `Support` (`cluster_manager` with `1 GiB` heap + `coordinator` with `2 GiB` heap), and `Generator`.

## Engine configurations

- **Dataset & index:** ANN-Benchmarks SIFT1M (`1,000,000 × 128d` float32, L2 distance, top 10). HNSW with `M=16`, `efConstruction=200`. Ground truth is checked against brute-force L2 on 16 deterministic queries in [benchmark/data.py](benchmark/data.py). Queries are split deterministically (`seed=981`) into 2,000 calibration queries and 8,000 held-out measurement queries.
- **Milvus 3.0.5 ([benchmark/engines.py](benchmark/engines.py), [infra/milvus-single-segment.yaml](infra/milvus-single-segment.yaml)):**
  - Read-only static collections with auto-compaction disabled (`collection.autocompaction.enabled=False`), `consistency_level=Eventually` (`guarantee_timestamp=1`), IDs + scores only, no scalar filter.
  - **Layout implementation:** Arms A and C use a 1-shard, 1-sealed-segment collection (`1,000,000` rows), loaded with `replica_number=1` (via a 1-node resource group) for A and `replica_number=2` for C. Arm B uses a separate collection (`num_shards=1`, flushed in two contiguous `500,000`-row segments via `flush_groups=2`) with `replica_number=1` across both QueryNodes, so every query fans out to both workers (verified in `routing-*-B.json` and `placement-*-B.json`). Because `num_shards=1`, Arm B routes through one StreamingNode delegator (`1.26c` at `1,900 QPS`, vs. two active delegators on Arm C); QueryNodes saturated well before the delegator (`87%/85%` vs. `63%`).
  - **Search auto-grouping (`nq` batching):** Under concurrency, Milvus QueryNodes automatically merge queued single-vector searches into batched Knowhere calls (`segment_searches < n` in the summary JSONs—e.g. `1.83` queries per segment search at `4,000 QPS` vs. `1.00` isolated). That amortizes per-call overhead as load rises (`wCPU` drops from `2.17 ms` isolated to `0.94 ms` at `4,000 QPS`) and explains why lightly loaded Arm C (`45%` busy, minimal grouping) uses slightly more worker CPU per query than heavily loaded Arm A (`81%` busy) at `1,440 QPS` (`1.44` vs. `1.24 ms`).
- **OpenSearch 3.6.0 ([benchmark/engines.py](benchmark/engines.py)):**
  - `knn_vector` with `engine="faiss"`, `space_type="l2"`, `m=16`, `ef_construction=200`, `refresh_interval="-1"`, `index.queries.cache.enabled=False`, force-merged to 1 segment per shard, refreshed, and write-blocked (`index.blocks.write=True`).
  - Searches set `_source=False`, `track_total_hits=False`, `request_cache=false`, `allow_partial_search_results=false`, and `adaptive_replica_selection` at its default (`true`).
  - Arms A and C share a 1-shard index (`number_of_replicas=0` pinned to `worker-a` for A; `number_of_replicas=1` across both workers for C). Arm B uses a 2-shard, 0-replica index (`499,826` and `500,174` docs by `_id` hash).

## Metric definitions

- **Latency & open-loop pacing:** Compiled Go load drivers ([benchmark/milvus-driver/](benchmark/milvus-driver/) for Milvus gRPC, [benchmark/opensearch-driver.go](benchmark/opensearch-driver.go) for OpenSearch HTTP) schedule Poisson arrivals on `CLOCK_MONOTONIC` with pre-serialized payloads. Primary latency is `completed - scheduled` (including client dispatch delay). A window is invalidated (`client_limited=True`) if dispatch p99 exceeds 5% of the 28 ms objective (`1.4 ms`) or if in-flight requests hit `max_inflight` (`512` in Milvus; `128` in the OpenSearch pilot; `256` in the OpenSearch mixed run).
- **SLO pass rule:** A window passes (`passed=True`) only if all-request p99 ≤ 28 ms, `≥99%` of arrivals finish before the window ends, error rate `<0.1%`, no sustained backlog growth, and `client_limited=False`. Note that in mixed runs, the expensive-only 5% slice can exceed 28 ms (e.g., Milvus Arm A `30.08 ms`) while all-request p99 (`25.93 ms`) still passes the 28 ms SLO.
- **Worker CPU per completed search (`wCPU`):**
  - **Milvus:** Sum of Prometheus `process_cpu_seconds_total` deltas across `worker-a` + `worker-b`, converted to milliseconds and divided by completed searches. Proxy and StreamingNode CPU deltas are recorded separately in `results/milvus-2proxy-capacity/`.
  - **OpenSearch:** Sum of `process.cpu.total_in_millis` deltas from `/_nodes/stats/process` across `worker-a` + `worker-b`, divided by completed searches.
- **Active-window CPU cores in `milvus-2proxy-capacity`:** The raw `.summary.json` field `component_cpu_cores` recorded during the run divided CPU seconds by outer wall span `dt` (which included Go driver launch and JSON decoding: `62.5–65.1 s` for 60 s runs and `194.4 s` for the 180 s run), understating active CPU by 3–7 percentage points. [scripts/summarize.py](scripts/summarize.py) and the current [benchmark/milvus_2proxy_abc.py](benchmark/milvus_2proxy_abc.py) divide by the timed window `seconds` instead.
- **Isolated probes:** Milvus ran via the Go driver at 50 QPS (ordinary, `n=1,000`, 20 ms spacing) and 25 QPS (expensive, `n=500`, 40 ms spacing) on 1 connection with start/end snapshots and no idle-CPU subtraction (subtracting idle `worker-b` CPU moves the split heavy CPU penalty from `+41%` to `+46%`). OpenSearch ran serially via Python `requests` (`10,000` ordinary, `1,000` expensive).

## Known limits and host variance

- **Small corpus & 2-vCPU workers:** `1M × 128d` fits easily in RAM on a single 2-vCPU (1 physical core) node. Sharding becomes necessary when data exceeds single-node memory, single-query latency on an idle node exceeds budget, or write throughput exceeds one node.
- **`m7i-flex.large` CPU baseline:** AWS `m7i-flex` instances provide a **40% CPU baseline** with full compute up to **95% of the time** (not guaranteed 100% dedicated compute like `m7i.large`). Across separate clusters, this contributed to `~10%–14%` single-host variance (e.g., Milvus Arm A passed `2,000 QPS` on the 1-Proxy cluster vs. `1,800 QPS` on the 2-Proxy cluster). Because every A/B/C comparison ran as randomized paired blocks within the same cluster, layout ordering (`C << B`) is unaffected by cross-cluster variance.
- **OpenSearch metrics polling:** `benchmark/run.py` and `benchmark/dedicated_recheck.py` polled `/_nodes/stats` once per second during OpenSearch timed windows (identical across OpenSearch A, B, and C), whereas Milvus runners used start/end Prometheus snapshots only.
- **Generator ceiling in OpenSearch pilot:** Only Arm B hit a clean SLO ceiling (`1,520` pass / `1,600` fail at `28.46 ms`) at `max_inflight=128`. Arm A hit `37.60 ms` p99 plus 21 `max_inflight=128` drops at `2,080 QPS`, and Arm C hit 38 `max_inflight=128` drops at `3,200 QPS` while still at `14.07 ms` p99—making `1,920` and `3,040 QPS` within-engine lower bounds.

## Methodological bugs caught and fixed before final runs

1. **OpenSearch stale search reader after force-merge:** Calling `_forcemerge?max_num_segments=1` followed by `_flush` left the primary searching 7 old segments while the newly replicated copy searched 1 merged segment. Adding an explicit `_refresh` after `_forcemerge` and verifying segment IDs across copies made both replicas identical on 400 pinned test queries.
2. **Milvus segment-count mismatch:** Initial Milvus runs used 8 sealed segments per full copy instead of 1. Matching Milvus to 1 sealed segment per full copy ([infra/milvus-single-segment.yaml](infra/milvus-single-segment.yaml)) removed unnecessary intra-worker fan-out.
3. **1-second Prometheus `/metrics` scraping on 2-vCPU Milvus QueryNodes:** Polling `/metrics` every 1.0 s caused periodic tail spikes (+~4.5 ms p99). Switching Milvus runners to start/end snapshots removed that artifact.
4. **Single-Proxy ceiling on Milvus Arm C:** A single 2-vCPU Milvus Proxy saturated around `2,300 QPS` while both replicated QueryNodes were only ~64% busy. Scaling to two stateless 2-vCPU Proxies ([benchmark/milvus_2proxy_abc.py](benchmark/milvus_2proxy_abc.py)) isolated the QueryNode ceilings (`1,800 / 1,900 / 4,000 QPS`).
