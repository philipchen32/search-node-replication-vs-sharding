"""Bridge the prepared trace and result records to the native OpenSearch driver."""

import json
import subprocess

from protocol import recall_at_10


def replay_native(binary, engine, trace, effort, dataset, timeout, limit, rate):
    payloads = {False: {}, True: {}}
    arrivals = []
    for event in trace:
        payload = payloads[event.expensive]
        if event.query_id not in payload:
            # Preserve the literal body serialized by Requests.
            payload[event.query_id] = engine.payloads[
                (id(dataset.queries[event.query_id]), effort[event.expensive])].decode("utf-8")
        arrivals.append({"offset_ns": round(event.offset * 1e9), "query_id": event.query_id,
                         "expensive": event.expensive})

    def body_map(bodies):
        return "{" + ",".join(f'"{query}":{body}' for query, body in bodies.items()) + "}"

    configuration = json.dumps({
        "url": engine.url + f"/{engine.index}/_search?request_cache=false&allow_partial_search_results=false",
        "timeout": timeout, "rate": rate, "limit": limit, "trace": arrivals,
    })
    stdin = configuration[:-1] + ',"cheap":' + body_map(payloads[False]) + (
        ',"expensive":' + body_map(payloads[True]) + "}")
    output = subprocess.run([str(binary)], input=stdin.encode("utf-8"),
                            stdout=subprocess.PIPE, check=True).stdout
    del stdin, arrivals, payloads
    result = json.loads(output)
    del output
    origin_ns = result["origin_ns"]
    rows = result["rows"]
    for index, (event, response) in enumerate(zip(trace, rows, strict=True)):
        status = response["status"]
        hits = [(int(hit_id), score) for hit_id, score in response.get("hits", [])]
        rows[index] = {
            **event.__dict__, "scheduled": (origin_ns + round(event.offset * 1e9)) / 1e9,
            "sent": response["sent_ns"] / 1e9 if response["sent_ns"] else None,
            "completed": response["completed_ns"] / 1e9, "status": status,
            "error": response.get("error"), "hits": hits,
            "recall": recall_at_10(hits, dataset.neighbors[event.query_id]) if status == "ok" else None,
        }
    return origin_ns / 1e9, rows, result["abort"] or None
