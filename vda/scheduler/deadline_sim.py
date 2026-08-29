"""Sweep driver around the periodic-microbatch DES."""
from __future__ import annotations

from scheduler.periodic_microbatch import ServiceModel, simulate


def sweep_batches(n_streams, period_s, service: ServiceModel,
                  batches=(8, 16, 32, 64, 128, 256),
                  policies=("immediate", "fixed", "roundrobin", "deadline"),
                  sim_s=20.0, seed=0):
    rows = []
    for policy in policies:
        bs = [1] if policy == "immediate" else batches
        for b in bs:
            r = simulate(n_streams, period_s, service, policy=policy,
                         b_max=b, sim_s=sim_s, seed=seed)
            rows.append(r.summary())
    return rows


def fill_interval_s(n_streams: int, period_s: float, batch: int) -> float:
    """Hand calculation: time to accumulate `batch` frames from n periodic
    streams (aggregate rate n/period)."""
    return batch * period_s / n_streams
