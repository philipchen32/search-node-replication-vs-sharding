# Search Node Layout Benchmark: Replication vs. Sharding

Benchmark harness, AWS templates, and results for **"I added a second database node. Why didn't my slowest searches get faster?"**

This repository measures three index-placement layouts **within Milvus 3.0.5** and **within OpenSearch 3.6.0** on SIFT1M (`1,000,000 × 128d` float32 vectors, HNSW `M=16`, `efConstruction=200`, L2, top 10, recall@10 matched at `~98.5%`):

- **A (One worker):** 1 search worker holding 1 full 1,000,000-row index.
- **B (Split):** 2 search workers sharing 1 copy split evenly into two ~500,000-row pieces (one per worker). Every query searches both workers and merges candidates.
- **C (Two full copies):** 2 search workers, each holding a full 1,000,000-row copy. Each query searches one worker.

## Scope

This is a **within-engine layout study**, not an engine-to-engine benchmark. Every layout comparison (`A` vs. `B` vs. `C`) is paired within the same engine and cluster using deterministic Poisson traces verified by SHA-256 ([results/tables/raw-traces-sha256.txt](results/tables/raw-traces-sha256.txt)).

The two stacks are not directly comparable across engines: Milvus runs in disaggregated mode across `6–7` hosts (`Client → Proxy → StreamingNode delegator → QueryNode`), whereas OpenSearch runs on `4` hosts (`Client → Coordinator → DataNode`, calling FAISS via JNI). On a small `1M × 128d` corpus where Milvus's Knowhere HNSW search itself takes `0.52 ms`, distributed RPC hops account for most of Milvus's per-query latency and control-plane CPU—the opposite of large high-dimensional workloads where graph traversal dominates. All hosts are `m7i-flex.large` instances (2 vCPUs / 1 physical Xeon core, 8 GiB RAM, 40% CPU baseline with up to 100% performance 95% of the time; 7 GiB worker container limit). See [METHODOLOGY.md](METHODOLOGY.md) for full engine settings, metric definitions, and caveats.

---

## Results

Run `python3 scripts/summarize.py` (standard library only) to recompute every CSV in [results/tables/](results/tables/) directly from the committed `.summary.json` files.

### Milvus 3.0.5

#### 1. Isolated searches ([isolated-probes.csv](results/tables/isolated-probes.csv))

| Query class | A: One worker (`p50` / `wCPU`) | B: Split (`p50` / `wCPU`) | C: Two copies (`p50` / `wCPU`) | Split vs. 1-worker CPU |
|---|---:|---:|---:|---:|
| Ordinary (`ef=95 / 67 / 95`, `~98.6%` recall) | `3.86` / `2.17 ms` | `4.35` / `3.72 ms` | `4.08` / `2.25 ms` | **+71%** |
| Expensive (`ef=1520 / 1072 / 1520`, `~99.9%` recall) | `8.20` / `5.90 ms` | **`6.71`** / `8.34 ms` | `7.89` / `5.90 ms` | **+41%** |

Splitting lowers isolated median latency on expensive queries, at the cost of `+41%` more total worker CPU. On ordinary queries, both median latency and worker CPU get worse.

#### 2. Sustainable throughput under a 28 ms p99 SLO ([milvus-2proxy-capacity.csv](results/tables/milvus-2proxy-capacity.csv))

60-second step tests on the 2-Proxy cluster (7 hosts) at `~98.5%` recall, plus a 3-minute confirmation at `4,000 QPS` (720,000 queries, zero errors). CPU shows active-window cores (`cpu_seconds / seconds`, out of 2 vCPUs per host).

| Layout | Highest passing rate | First failing rate | Workers (`W`) | Proxies (`P`) | Streaming (`S`) | Bottleneck |
|---|---:|---:|---|---|---|---|
| **A (1 worker, 1×1M)** | **1,800 QPS** (`25.43 ms`) | 1,900 (`30.47 ms`) | `1.85c` (93%) | `0.73c, 0.71c` (36%) | `0.98c` (49%) | QueryNode worker |
| **B (Split, 2×500k)** | **1,900 QPS** (`24.72 ms`) | 2,000 (`29.06 ms`) | `1.74c, 1.69c` (87%, 85%) | `0.76c, 0.72c` (37%) | `1.26c` (63%) | Both QueryNode workers |
| **C (2 full copies)** | **4,000 QPS** (`24.75 ms` pilot; `25.69 ms` 3-min) | 4,100 (`29.50 ms`) | `1.88c, 1.88c` (94% each) | `1.33c, 1.33c` (67%) | `1.00c, 1.05c` (51%) | Both QueryNode workers |

*On the separate 1-Proxy cluster (`results/milvus-1440qps-mixed/results/peak/`), Arm A passed a 60-second step at `2,000 QPS` (`26.71 ms`) while Arm B passed `1,600 QPS` and failed `2,000 QPS` (`29.97 ms`), so `4,000 QPS` on C reflects `~2×` per-worker scaling rather than superlinear speedup.*

#### 3. High-load mixed traffic at 1,440 QPS ([milvus-1440qps-mixed.csv](results/tables/milvus-1440qps-mixed.csv))

Three randomized paired 5-minute blocks with 5% expensive (`16× ef`) arrivals (`ef=95 → 1,520` for A/C; `67 → 1,072` for B), zero errors. Values are block medians; the 28 ms SLO is evaluated on all-request p99.

| Layout | Ordinary p99 (cheap only) | Ordinary p99 (mixed) | Slowdown | Expensive p99 | Worker CPU (mixed) | All-request 28 ms SLO |
|---|---:|---:|---:|---:|---:|:---:|
| A (1 worker) | `19.55 ms` | `25.65 ms` | `1.28×` | `30.08 ms` | `1.24 ms` | 3/3 |
| B (Split, 2×500k) | `20.17 ms` | `22.65 ms` | `1.12×` | `25.87 ms` | `2.19 ms` | 3/3 |
| C (2 full copies) | **`9.10 ms`** | **`10.42 ms`** | `1.17×` | **`14.97 ms`** | `1.44 ms` | 3/3 |

*Cheap-only active QueryNode utilization at `1,440 QPS`: `~81%` (A), `~72%` per worker (B), `~45%` per worker (C). At light load (`342 QPS`, `results/milvus-1440qps-mixed/results/peak/low-1-*-342-*.summary.json`), all three layouts stayed under `14 ms` p99 on both ordinary and expensive queries.*

---

### OpenSearch 3.6.0 (within-engine replication check)

To verify that the layout tradeoff is not Milvus-specific, the same A/B/C protocol ran on OpenSearch 3.6.0 (`engine=faiss`, `ef_search=96 / 64 / 96` for `~98.4%–98.6%` recall@10; `16×` for expensive). Full absolute numbers are committed in the linked CSVs and JSON summaries.

| Experiment | Layout effect observed within OpenSearch 3.6.0 | Full data |
|---|---|---|
| **Isolated probes** | Ordinary: split raises p50 (`+21%`) and worker CPU (**`+109%`**). Expensive: split lowers p50 (`-14%`) but raises worker CPU (**`+29%`**). | [isolated-probes.csv](results/tables/isolated-probes.csv) |
| **28 ms SLO capacity pilot** (`max_inflight=128`) | Split lowered passing throughput below one worker (`1,520` verified ceiling vs. `≥1,920 QPS` on A, which hit `37.60 ms` + `max_inflight=128` at `2,080 QPS`). Two full copies delivered **`≥2×` split throughput** (`≥3,040 QPS`, generator-limited at `14.07 ms` p99 on `3,200 QPS`). | [opensearch-pilot-capacity.csv](results/tables/opensearch-pilot-capacity.csv) |
| **Mixed traffic (`1,368 QPS`, 3 paired blocks)** | 1 worker (`0/3` SLO pass, `4.72×` ordinary slowdown) and Split (`0/3` pass, `2.16×` slowdown) both missed 28 ms. Two full copies passed **`3/3`**, cutting ordinary mixed p99 by **`87%`** and expensive p99 by **`3.5×`** vs. split while using **`38%` less worker CPU**. | [opensearch-1368qps-mixed.csv](results/tables/opensearch-1368qps-mixed.csv) |
| **Light load (`342 QPS`, 5 blocks)** | All three layouts passed `5/5` comfortably (`4.01 / 4.88 / 4.01 ms` p99). | [opensearch-342qps-layout.csv](results/tables/opensearch-342qps-layout.csv) |

---

## Verify and reproduce

```bash
# 1. Recompute all summary CSV tables from committed results (stdlib only)
python3 scripts/summarize.py

# 2. Install Python dependencies and run unit tests
python3.13 -m venv .venv
.venv/bin/pip install -r benchmark/requirements.lock.txt
.venv/bin/python -m unittest discover -s benchmark -v

# 3. Optional local smoke test (synthetic 16k-vector fixture via Docker Compose)
docker compose -f benchmark/compose-milvus-smoke.yaml up -d --wait
.venv/bin/python benchmark/run.py smoke --engine milvus --url http://127.0.0.1:19538 --out /tmp/milvus-smoke
docker compose -f benchmark/compose-milvus-smoke.yaml down -v

# 4. Download SIFT1M (SHA-256: dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984)
mkdir -p data
curl -fL --retry 2 -o data/sift-128-euclidean.hdf5 https://ann-benchmarks.com/sift-128-euclidean.hdf5
shasum -a 256 data/sift-128-euclidean.hdf5

# 5. Build and test the Go load drivers (on the Linux generator host)
(cd benchmark/milvus-driver && go mod tidy && go test -v ./... && go build -o ../milvus-driver-bin .)
go build -o benchmark/opensearch-driver benchmark/opensearch-driver.go
```

## Repository structure

| Path | Contents |
|---|---|
| `METHODOLOGY.md` | Engine configurations, metric definitions, known limits, and bugs caught before final runs. |
| `infra/` | Parameterized AWS CloudFormation templates (`us-east-2`), pinned Docker role launchers, and `milvus-single-segment.yaml`. |
| `benchmark/` | Harness scripts (`clean_milvus_recheck.py`, `milvus_2proxy_abc.py`, `run.py`, `dedicated_recheck.py`), compiled Go drivers (`milvus-driver/`, `opensearch-driver.go`), local Docker smoke stacks (`compose-*-smoke.yaml`), and unit tests (`test_protocol.py`). |
| `scripts/summarize.py` | Zero-dependency script that regenerates every CSV in `results/tables/`. |
| `results/` | Per-window `.summary.json` files, placement/routing snapshots, hardware inventories, manifests, and trace SHA-256 digests. Raw `.requests.csv.gz` logs (~4.1 GiB) and `.counters.json` dumps (~5.0 GiB) are omitted from Git; traces are deterministically reproducible from the seeds in `manifest.json`. |
