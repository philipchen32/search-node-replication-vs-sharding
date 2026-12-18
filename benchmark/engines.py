"""One collection across Milvus arms, and matched HNSW indexes in OpenSearch."""

from collections import Counter
import json
from threading import local
import time
from urllib.parse import urlsplit

import requests


NAME = "article_search_node"
RESHUFFLE = "article_one_worker"
DEFAULT_GROUP = "__default_resource_group"


def settle(read, timeout=180, stable_seconds=20):
    started = time.monotonic()
    last, unchanged = None, started
    while time.monotonic() - started < timeout:
        state = read()
        now = time.monotonic()
        if state is None or state != last:
            last, unchanged = state, now
        elif now - unchanged >= stable_seconds:
            return state
        time.sleep(2)
    raise RuntimeError(f"Placement did not settle. Last state: {last}")


class Milvus:
    def __init__(self, url, metrics_urls, smoke=False):
        import grpc
        from pymilvus import MilvusClient
        from pymilvus.client.prepare import Prepare
        from pymilvus.client.utils import check_status
        from pymilvus.grpc_gen import common_pb2, milvus_pb2_grpc
        self.client = MilvusClient(url)
        # Use the pinned SDK's request format with an explicitly no-retry search channel.
        channel = grpc.insecure_channel(urlsplit(url).netloc, options=(("grpc.enable_retries", 0),))
        self.search_rpc = milvus_pb2_grpc.MilvusServiceStub(channel).Search
        self.build_search_request = Prepare.search_requests_with_expr
        self.check_status = check_status
        self.consistency = common_pb2.Eventually
        self.metrics_urls = metrics_urls
        self.version = self.client.get_server_version()
        self.stable_seconds = 4 if smoke else 20

    def prepare(self, vectors, *, flush_groups=8):
        from pymilvus import DataType
        if self.client.has_collection(NAME):
            self.check_index(len(vectors))
            return
        schema = self.client.create_schema()
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=vectors.shape[1])
        self.client.create_collection(NAME, schema=schema, num_shards=1, properties={
            "collection.autocompaction.enabled": False})
        if not 1 <= flush_groups <= len(vectors):
            raise ValueError("Invalid flush group count")
        span = len(vectors) // flush_groups
        for segment in range(flush_groups):
            begin = segment * span
            end = (segment + 1) * span if segment < flush_groups - 1 else len(vectors)
            for start in range(begin, end, 2000):
                self.client.insert(NAME, [
                    {"id": start + i, "vector": vector}
                    for i, vector in enumerate(vectors[start:min(start + 2000, end)].tolist())
                ], timeout=60)
            self.client.flush(NAME, timeout=300)
            print(f"Milvus ingested and flushed {end:,} of {len(vectors):,} rows", flush=True)
        index = self.client.prepare_index_params()
        index.add_index("vector", index_type="HNSW", metric_type="L2",
                        params={"M": 16, "efConstruction": 200})
        self.client.create_index(NAME, index, timeout=3600)
        self.check_index(len(vectors))
        print(f"Milvus verified HNSW on all {len(vectors):,} rows", flush=True)

    def check_index(self, rows):
        index = self.client.describe_index(NAME, "vector")
        if (index["indexed_rows"] != rows or index["index_type"] != "HNSW"
                or index["metric_type"] != "L2" or int(index["M"]) != 16
                or int(index["efConstruction"]) != 200):
            raise RuntimeError(f"Unexpected existing HNSW index: {index}")

    def activate(self, arm, rows):
        from pymilvus.client.types import ResourceGroupConfig
        self.client.release_collection(NAME, timeout=150)
        if RESHUFFLE not in self.client.list_resource_groups():
            self.client.create_resource_group(RESHUFFLE)
        size = int(arm == "A")
        self.client.update_resource_groups({RESHUFFLE: ResourceGroupConfig(
            requests={"node_num": size}, limits={"node_num": size})})
        group = RESHUFFLE if arm == "A" else DEFAULT_GROUP
        deadline = time.monotonic() + 120
        while self.client.describe_resource_group(group).num_available_node < (1 if arm == "A" else 2):
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Insufficient QueryNodes in {group}")
            time.sleep(2)
        self.client.load_collection(NAME, replica_number=2 if arm == "C" else 1,
                                    resource_groups=[group], timeout=480)
        return settle(lambda: self.placement(arm, rows), stable_seconds=self.stable_seconds)

    def search(self, vector, effort, timeout):
        request = self.build_search_request(
            collection_name=NAME, data=[vector], anns_field="vector", limit=10,
            param={"metric_type": "L2", "params": {"ef": effort}}, expr="",
            use_default_consistency=False, consistency_level=self.consistency, guarantee_timestamp=1)
        response = self.search_rpc(request, timeout=timeout)
        self.check_status(response.status)
        return list(zip(response.results.ids.int_id.data, response.results.scores, strict=True))

    def placement(self, arm, rows):
        groups = sorted(sorted({node for shard in group.shards for node in shard.shard_nodes})
                        for group in self.client.describe_replica(NAME))
        sizes = {"A": [1], "B": [2], "C": [1, 1]}
        if list(map(len, groups)) != sizes[arm]:
            return None
        segments = {}
        for segment in self.client.list_loaded_segments(NAME):
            if str(segment.state) != "Sealed":
                return None
            entry = segments.setdefault(str(segment.segment_id), {"rows": segment.num_rows, "nodes": []})
            entry["nodes"] = sorted(set(entry["nodes"]) | set(segment.node_ids))
        if sum(s["rows"] for s in segments.values()) != rows:
            return None
        counts = Counter()
        for segment in segments.values():
            for node in segment["nodes"]:
                counts[node] += segment["rows"]
        if set(counts) != {node for group in groups for node in group}:
            return None
        if arm == "B" and not all(.45 * rows <= count <= .55 * rows for count in counts.values()):
            return None
        if arm != "B" and not all(count == rows for count in counts.values()):
            return None
        return {"groups": groups, "segments": segments, "rows_by_node": dict(counts)}

    def counters(self, diagnostics=False):
        data = {}
        prefix = 'internal_core_search_latency_count{type="vector_latency"} '
        names = ("milvus_querynode_sq_queue_latency", "milvus_querynode_sq_queue_user_latency",
                 "milvus_querynode_sq_reduce_latency", "milvus_querynode_pool_queue_depth",
                 "milvus_querynode_read_task_queue_duration", "milvus_cgo_cgo_queue_duration_seconds",
                 "internal_core_search_latency", "go_gc_duration_seconds")
        for name, url in self.metrics_urls.items():
            response = requests.get(url, timeout=3)
            response.raise_for_status()
            metrics = response.text.splitlines()
            data[name] = {
                "segment_searches": next((float(line[len(prefix):]) for line in metrics
                                          if line.startswith(prefix)), 0),
                "cpu_seconds": next((float(line.split()[1]) for line in metrics
                                     if line.startswith("process_cpu_seconds_total ")), None),
                "resident_bytes": next((float(line.split()[1]) for line in metrics
                                        if line.startswith("process_resident_memory_bytes ")), None),
            }
            if diagnostics:
                data[name]["queue_search_and_reduce"] = [
                    line for line in metrics if line.startswith(names)]
        return data


class OpenSearch:
    def __init__(self, url, metrics_urls, smoke=False):
        self.url = url.rstrip("/")
        self.local = local()
        self.payloads = {}
        self.version = self.http("GET", "/")["version"]["number"]
        self.stable_seconds = 4 if smoke else 20

    def http(self, method, path, body=None, timeout=30, ndjson=None, encoded=None):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
            self.local.session.trust_env = False
        options = {"json": body} if ndjson is None else {
            "data": ndjson, "headers": {"Content-Type": "application/x-ndjson"}}
        if encoded is not None:
            options = {"data": encoded, "headers": {"Content-Type": "application/json"}}
        result = self.local.session.request(method, self.url + path, timeout=timeout, **options)
        result.raise_for_status()
        return result.json()

    def prepare(self, vectors, *, include_split=True):
        layouts = (("a", 1), ("b", 2)) if include_split else (("a", 1),)
        for layout, shards in layouts:
            index = f"{NAME}-{layout}"
            begin = 0
            if index not in self.http("GET", "/_aliases"):
                settings = {"number_of_shards": shards, "number_of_replicas": 0, "refresh_interval": "-1",
                            "index.knn": True, "index.queries.cache.enabled": False}
                if layout == "a":
                    settings["index.routing.allocation.require._name"] = "worker-a"
                self.http("PUT", f"/{index}", {"settings": settings,
                    "mappings": {"properties": {"vector": {"type": "knn_vector",
                        "dimension": vectors.shape[1], "method": {
                            "name": "hnsw", "space_type": "l2", "engine": "faiss",
                            "parameters": {"m": 16, "ef_construction": 200}}}}}})
            else:
                settings = self.http("GET", f"/{index}/_settings?flat_settings=true")[index]["settings"]
                self.http("POST", f"/{index}/_refresh", timeout=1200)
                rows = self.http("GET", f"/{index}/_count")["count"]
                if settings.get("index.blocks.write") == "true":
                    if rows != len(vectors):
                        raise RuntimeError(f"Existing read-only index {index} has the wrong row count")
                    continue
                # Uploads are ordered and one bulk is outstanding. Replay the last two batches
                # by stable document ID so an incomplete response can be recovered safely.
                begin = rows if rows == len(vectors) else max(0, rows // 1000 * 1000 - 2000)
                print(f"Resuming {index} at document ID {begin:,}", flush=True)
            for start in range(begin, len(vectors), 1000):
                lines = []
                for row, vector in enumerate(vectors[start:start + 1000].tolist(), start):
                    lines.extend((json.dumps({"index": {"_id": str(row)}}), json.dumps({"vector": vector})))
                for attempt in range(3):
                    try:
                        result = self.http("POST", f"/{index}/_bulk",
                                           ndjson="\n".join(lines) + "\n", timeout=300)
                        break
                    except (requests.Timeout, requests.ConnectionError):
                        if attempt == 2:
                            raise
                        time.sleep(5 * (attempt + 1))
                if result["errors"]:
                    raise RuntimeError(f"Bulk failed for {index}")
                if (start + 1000) % 100_000 == 0:
                    print(f"OpenSearch {layout.upper()} indexed {start + 1000:,} rows", flush=True)
            self.http("POST", f"/{index}/_refresh", timeout=1200)
            print(f"OpenSearch {layout.upper()} is force-merging and sealing the index", flush=True)
            self.http("POST", f"/{index}/_forcemerge?max_num_segments=1", timeout=3600)
            self.http("POST", f"/{index}/_flush")
            # Committing the merge does not reopen the external search reader.
            self.http("POST", f"/{index}/_refresh", timeout=1200)
            self.http("PUT", f"/{index}/_settings", {"index.blocks.write": True})
            if self.http("GET", f"/{index}/_count")["count"] != len(vectors):
                raise RuntimeError(f"OpenSearch preparation left the wrong row count in {index}")
            print(f"OpenSearch {layout.upper()} index stopped writes after {len(vectors):,} rows", flush=True)

    def activate(self, arm, rows):
        # A and C use the same primary graph and differ only in allocation and replicas.
        self.index = f"{NAME}-{'b' if arm == 'B' else 'a'}"
        if arm != "B":
            self.http("PUT", f"/{self.index}/_settings", {
                "number_of_replicas": int(arm == "C"),
                "index.routing.allocation.require._name": None if arm == "C" else "worker-a",
            })
        return settle(lambda: self.placement(arm, rows), stable_seconds=self.stable_seconds)

    def placement(self, arm, rows):
        shards = self.http("GET", f"/_cat/shards/{self.index}?format=json&h=shard,prirep,state,docs,node")
        if any(shard["state"] != "STARTED" for shard in shards):
            return None
        primary = [shard for shard in shards if shard["prirep"] == "p"]
        if sum(int(s["docs"]) for s in primary) != rows or len(shards) != (1 if arm == "A" else 2):
            return None
        hosts = {shard["node"] for shard in shards}
        if hosts != ({"worker-a"} if arm == "A" else {"worker-a", "worker-b"}):
            return None
        if arm == "B" and (len(primary) != 2 or any(not .45 * rows <= int(s["docs"]) <= .55 * rows for s in shards)):
            return None
        if arm == "C" and (len(primary) != 1 or any(int(s["docs"]) != rows for s in shards)):
            return None
        segments = self.http("GET", f"/{self.index}/_segments")["indices"][self.index]["shards"]
        searchable = []
        for shard, copies in segments.items():
            for copy in copies:
                active = [(name, info) for name, info in copy["segments"].items() if info["search"]]
                if len(active) != 1 or not active[0][1]["committed"]:
                    return None
                name, info = active[0]
                searchable.append((copy["routing"]["node"], shard, name, info["num_docs"], info["size_in_bytes"]))
        if len(searchable) != len(shards) or sum(s[3] for s in searchable) != (2 if arm == "C" else 1) * rows:
            return None
        if arm == "C" and searchable[0][1:] != searchable[1][1:]:
            return None
        return {"shards": sorted(shards, key=lambda s: (s["shard"], s["prirep"])),
                "searchable_segments": sorted(searchable)}

    @staticmethod
    def search_body(vector, effort, profile=False):
        return {"size": 10, "_source": False, "track_total_hits": False, "profile": profile,
                "query": {"knn": {"vector": {"vector": vector, "k": 10,
                                            "method_parameters": {"ef_search": effort}}}}}

    def prepare_payloads(self, vectors, efforts):
        # Requests uses this serializer for its json= argument. Reuse those same bytes.
        dump = requests.compat.json.dumps
        self.payloads = {(id(vector), effort): dump(self.search_body(vector, effort), allow_nan=False).encode("utf-8")
                         for vector in vectors for effort in efforts}

    def search_response(self, vector, effort, timeout, profile=False):
        encoded = None if profile else self.payloads.get((id(vector), effort))
        body = self.search_body(vector, effort, profile) if encoded is None else None
        response = self.http("POST", f"/{self.index}/_search?request_cache=false&allow_partial_search_results=false",
                             body, timeout, encoded=encoded)
        if response["timed_out"]:
            raise TimeoutError("OpenSearch server timeout")
        if response["_shards"]["failed"]:
            raise RuntimeError("OpenSearch shard failure")
        return response

    def search(self, vector, effort, timeout, profile=False):
        response = self.search_response(vector, effort, timeout, profile)
        if profile:
            return [x["id"] for x in response["profile"]["shards"]]
        return [(int(hit["_id"]), float(hit["_score"])) for hit in response["hits"]["hits"]]

    def profiled_search(self, vector, effort, timeout):
        response = self.search_response(vector, effort, timeout, profile=True)
        hits = [(int(hit["_id"]), float(hit["_score"])) for hit in response["hits"]["hits"]]
        return hits, response["profile"]

    def counters(self, diagnostics=False):
        nodes = self.http("GET", "/_nodes/stats/process,indices,jvm,thread_pool,fs,transport")
        return {node["name"]: {"cpu_seconds": node["process"]["cpu"]["total_in_millis"] / 1000,
                                "rss_unsupported": True, "raw": node}
                for node in nodes["nodes"].values()}
