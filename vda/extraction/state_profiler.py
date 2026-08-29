"""Per-stream state capacity/bandwidth profiles across stream counts and
KV precisions - the §3 deliverable tables."""
from __future__ import annotations

import csv
from pathlib import Path


def profile(workload_builder, chunks_ms=(80, 160, 320, 560, 1120),
            kv_bytes_options=(1.0, 0.5),
            stream_counts=(240, 500, 1000, 2000, 4000)):
    rows = []
    for chunk in chunks_ms:
        for kvb in kv_bytes_options:
            try:
                w = workload_builder(chunk_ms=chunk, kv_bytes=kvb)
            except TypeError:
                w = workload_builder(chunk_ms=chunk)
            s = w.summary()
            for n in stream_counts:
                rows.append({
                    "workload": w.name, "chunk_ms": chunk,
                    "kv_precision": "int8" if kvb == 1.0 else "int4",
                    "streams": n,
                    "state_capacity_per_stream_mb": s["state_bytes_per_stream"] / 1e6,
                    "state_read_bytes_per_tick": s["state_read_bytes_per_tick"],
                    "state_write_bytes_per_tick": s["state_write_bytes_per_tick"],
                    "state_bw_per_stream_mbps": s["state_mbps_per_stream"],
                    "total_state_capacity_gb": n * s["state_bytes_per_stream"] / 1e9,
                    "total_state_bw_gbps": n * s["state_mbps_per_stream"] / 1e3,
                    "total_gmacs_per_s": n * s["gmacs_per_s_per_stream"],
                })
    return rows


def write_csv(rows, path: str | Path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
