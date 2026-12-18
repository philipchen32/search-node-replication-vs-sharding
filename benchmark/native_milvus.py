"""Bridge prepared Milvus protobuf SearchRequests to the native Go gRPC driver."""

import base64
import json
import subprocess
from urllib.parse import urlsplit

from protocol import recall_at_10


def prepare_milvus_payloads(engine, collection_name, vectors, efforts):
    """Pre-serialize exact pymilvus SearchRequest protobuf bytes outside timed runs."""
    payloads = {}
    for qid, vector in enumerate(vectors):
        for effort in efforts:
            req = engine.build_search_request(
                collection_name=collection_name,
                data=[vector],
                anns_field="vector",
                limit=10,
                param={"metric_type": "L2", "params": {"ef": effort}},
                expr="",
                use_default_consistency=False,
                consistency_level=engine.consistency,
                guarantee_timestamp=1,
            )
            payloads[(qid, effort)] = base64.b64encode(req.SerializeToString()).decode("ascii")
    return payloads


def replay_milvus_native(binary, target_url, payloads_map, trace, effort, dataset, timeout, limit, rate, conns=8):
    cheap_map = {}
    exp_map = {}
    arrivals = []
    for event in trace:
        ef = effort[event.expensive]
        dst = exp_map if event.expensive else cheap_map
        qid_str = str(event.query_id)
        if qid_str not in dst:
            dst[qid_str] = payloads_map[(event.query_id, ef)]
        arrivals.append({
            "offset_ns": round(event.offset * 1e9),
            "query_id": event.query_id,
            "expensive": event.expensive,
        })

    if isinstance(target_url, (list, tuple)):
        targets = [urlsplit(u).netloc or u for u in target_url]
    else:
        targets = [urlsplit(u.strip()).netloc or u.strip() for u in target_url.split(",") if u.strip()]
    payload = json.dumps({
        "target": targets[0],
        "targets": targets,
        "timeout": timeout,
        "rate": rate,
        "limit": limit,
        "conns": conns,
        "trace": arrivals,
        "cheap": cheap_map,
        "expensive": exp_map,
    }).encode("utf-8")
    proc = subprocess.run([str(binary)], input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"milvus-driver failed ({proc.returncode}): {proc.stderr.decode('utf-8', 'replace')}")
    del payload, arrivals, cheap_map, exp_map
    result = json.loads(proc.stdout)
    origin_ns = result["origin_ns"]
    rows = result["rows"]
    for index, (event, response) in enumerate(zip(trace, rows, strict=True)):
        status = response["status"]
        hits = [(int(hit_id), score) for hit_id, score in response.get("hits", [])]
        rows[index] = {
            **event.__dict__,
            "scheduled": (origin_ns + round(event.offset * 1e9)) / 1e9,
            "sent": response["sent_ns"] / 1e9 if response["sent_ns"] else None,
            "completed": response["completed_ns"] / 1e9,
            "status": status,
            "error": response.get("error"),
            "hits": hits,
            "recall": recall_at_10(hits, dataset.neighbors[event.query_id]) if status == "ok" else None,
        }
    return origin_ns / 1e9, rows, result["abort"] or None
