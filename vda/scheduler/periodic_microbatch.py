"""Discrete-event simulator for deadline-aware periodic microbatching.

N streams each emit one unit of GEMM work every `period_s`, with random
(realistic, non-synchronized) phases. A single batched engine serves microbatches;
service time depends on batch size (weight-streaming amortization). Policies:

  immediate    - serve each arrival alone (GEMV)
  fixed        - wait for exactly B arrivals, then launch
  deadline     - launch when batch == Bmax OR oldest-arrival slack <= threshold
  roundrobin   - launch whatever has arrived every fixed interval (Bmax cap)

Latency for one frame = completion_time - arrival_time. The deadline is the
stream period (the next chunk arrives then).
"""
from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field


@dataclass
class ServiceModel:
    """Service time for a microbatch of size B.

    t = overhead + B * work_per_stream / rate(B), where rate(B) reflects array
    utilization (rows filled by the batch dimension).
    """
    work_macs_per_stream: float
    peak_macs_per_s: float
    rows: int = 32
    mapping_eff: float = 0.85
    launch_overhead_s: float = 20e-6

    def time(self, batch: int) -> float:
        fill = min(1.0, batch / self.rows)
        eff = self.peak_macs_per_s * fill * self.mapping_eff
        return self.launch_overhead_s + batch * self.work_macs_per_stream / eff


@dataclass
class SimResult:
    policy: str
    n_streams: int
    b_max: int
    latencies: list = field(default_factory=list)
    batch_sizes: list = field(default_factory=list)
    busy_time: float = 0.0
    sim_time: float = 0.0
    deadline_misses: int = 0
    served: int = 0

    def percentile(self, p: float) -> float:
        if not self.latencies:
            return float("nan")
        s = sorted(self.latencies)
        idx = min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))
        return s[idx]

    def summary(self) -> dict:
        avg_b = (sum(self.batch_sizes) / len(self.batch_sizes)
                 if self.batch_sizes else 0)
        return {
            "policy": self.policy, "n_streams": self.n_streams,
            "b_max": self.b_max, "served_frames": self.served,
            "avg_batch": avg_b,
            "engine_util": self.busy_time / self.sim_time if self.sim_time else 0,
            "p50_ms": self.percentile(50) * 1e3,
            "p95_ms": self.percentile(95) * 1e3,
            "p99_ms": self.percentile(99) * 1e3,
            "mean_ms": (sum(self.latencies) / len(self.latencies) * 1e3
                        if self.latencies else float("nan")),
            "deadline_miss_frac": (self.deadline_misses / self.served
                                   if self.served else 0.0),
        }


def simulate(n_streams: int, period_s: float, service: ServiceModel,
             policy: str = "deadline", b_max: int = 64,
             slack_threshold_s: float = None, sim_s: float = 20.0,
             deadline_s: float = None, warmup_s: float = 2.0,
             seed: int = 0, rr_interval_s: float = None) -> SimResult:
    rng = random.Random(seed)
    deadline_s = deadline_s if deadline_s is not None else period_s
    slack_threshold_s = (slack_threshold_s if slack_threshold_s is not None
                         else 0.35 * deadline_s)
    rr_interval_s = rr_interval_s or period_s / 8

    res = SimResult(policy=policy, n_streams=n_streams, b_max=b_max)
    events = []  # (time, kind, payload)
    for i in range(n_streams):
        heapq.heappush(events, (rng.uniform(0, period_s), 0, i))  # kind 0=arrival

    queue = []              # arrival times of waiting frames
    engine_free_at = 0.0
    next_launch_check = None

    def launch(now, why):
        nonlocal engine_free_at
        b = min(len(queue), b_max)
        batch = [heapq.heappop(queue) for _ in range(b)]
        start = max(now, engine_free_at)
        t_serve = service.time(b)
        done = start + t_serve
        engine_free_at = done
        if now >= warmup_s:
            res.batch_sizes.append(b)
            res.busy_time += t_serve
            for arr in batch:
                lat = done - arr
                res.latencies.append(lat)
                res.served += 1
                if lat > deadline_s:
                    res.deadline_misses += 1
        else:
            res.served += 0
        return done

    t = 0.0
    saturated = False
    while events and t < sim_s + warmup_s:
        t, kind, payload = heapq.heappop(events)
        # overload guard: if the engine backlog exceeds 1 simulated second,
        # the config is hopelessly saturated - record and stop early
        if engine_free_at - t > 1.0 or len(queue) > 100 * max(b_max, 1):
            saturated = True
            break
        if kind == 0:  # arrival
            heapq.heappush(queue, t)
            heapq.heappush(events, (t + period_s, 0, payload))
            if policy == "immediate":
                if engine_free_at <= t:
                    launch(t, "imm")
                else:
                    heapq.heappush(events, (engine_free_at, 1, None))
            elif policy == "fixed":
                if len(queue) >= b_max and engine_free_at <= t:
                    launch(t, "fixed")
                elif len(queue) >= b_max:
                    heapq.heappush(events, (engine_free_at, 1, None))
            elif policy == "deadline":
                oldest = queue[0]
                slack_deadline = oldest + deadline_s - slack_threshold_s
                if len(queue) >= b_max and engine_free_at <= t:
                    launch(t, "full")
                else:
                    heapq.heappush(events, (max(t, min(slack_deadline,
                                                       engine_free_at)), 1, None))
            elif policy == "roundrobin":
                if next_launch_check is None:
                    next_launch_check = t + rr_interval_s
                    heapq.heappush(events, (next_launch_check, 2, None))
        elif kind == 1:  # re-check (engine freed / slack trigger)
            if not queue:
                continue
            if policy == "immediate":
                if engine_free_at <= t:
                    launch(t, "imm")
                else:
                    heapq.heappush(events, (engine_free_at, 1, None))
            elif policy == "fixed":
                if len(queue) >= b_max and engine_free_at <= t:
                    launch(t, "fixed")
                elif len(queue) >= b_max:
                    heapq.heappush(events, (engine_free_at, 1, None))
            elif policy == "deadline":
                oldest = queue[0]
                slack = oldest + deadline_s - t
                if engine_free_at <= t and (len(queue) >= b_max
                                            or slack <= slack_threshold_s):
                    launch(t, "slack")
                else:
                    nxt = max(engine_free_at,
                              oldest + deadline_s - slack_threshold_s)
                    if nxt > t:
                        heapq.heappush(events, (nxt, 1, None))
                    else:
                        launch(t, "slack")
        elif kind == 2:  # round-robin timer
            if queue and engine_free_at <= t:
                launch(t, "rr")
            heapq.heappush(events, (t + rr_interval_s, 2, None))

    res.sim_time = max(t - warmup_s, 1e-9)
    if saturated:
        res.deadline_misses = max(res.deadline_misses, res.served)
        res.latencies = res.latencies or [10 * deadline_s]
        res.served = max(res.served, 1)
    return res
