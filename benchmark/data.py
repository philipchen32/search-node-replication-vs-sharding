"""Load ANN-Benchmarks SIFT1M or create an exact-scored synthetic smoke fixture."""

from dataclasses import dataclass
import hashlib

import numpy as np


SIFT_SHA256 = "dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984"


@dataclass
class Data:
    vectors: np.ndarray
    queries: list
    neighbors: np.ndarray
    manifest: dict


def exact(base, query):
    squared = np.linalg.norm(base.astype(np.float64) - query, axis=1) ** 2
    return np.lexsort((np.arange(len(base)), squared))[:10], squared


def load(path, smoke):
    if smoke:
        rng = np.random.default_rng(89)
        base = rng.normal(size=(16384, 32)).astype(np.float32)
        queries = rng.normal(size=(256, 32)).astype(np.float32)
        truth = np.stack([exact(base, query)[0] for query in queries])
        return Data(base, queries.tolist(), truth, {"source": "synthetic", "seed": 89,
                                                    "rows": len(base), "dimensions": base.shape[1]})
    import h5py
    if path is None:
        raise ValueError("--data must point to the ANN-Benchmarks SIFT1M HDF5 file")
    with path.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if sha256 != SIFT_SHA256:
        raise ValueError("SIFT1M checksum differs from the frozen ANN-Benchmarks artifact")
    with h5py.File(path) as file:
        base = file["train"][:].astype(np.float32, copy=False)
        queries = file["test"][:].astype(np.float32, copy=False)
        truth = file["neighbors"][:, :10]
    if base.shape != (1_000_000, 128) or queries.shape != (10_000, 128) or truth.shape != (10_000, 10):
        raise ValueError("Unexpected SIFT1M file shape")
    for query_id in np.random.default_rng(89).choice(len(queries), 16, replace=False):
        ids, scores = exact(base, queries[query_id])
        if not np.array_equal(np.sort(scores[ids]), np.sort(scores[truth[query_id]])):
            raise ValueError(f"Published ground truth failed the exact check for query {query_id}")
    return Data(base, queries.tolist(), truth, {"source": "https://ann-benchmarks.com/sift-128-euclidean.hdf5",
                                               "rows": len(base), "dimensions": 128, "sha256": sha256})
