"""DES sanity: conservation, deadline behavior, batching effects."""
from scheduler.periodic_microbatch import ServiceModel, simulate


def _svc():
    # 621 MMAC of batchable GEMM per 80ms frame; 16 TMAC/s peak engine
    return ServiceModel(work_macs_per_stream=621e6, peak_macs_per_s=16.4e12,
                        rows=32, mapping_eff=0.85)


def test_throughput_conservation():
    r = simulate(200, 0.080, _svc(), policy="deadline", b_max=32, sim_s=8.0)
    expected = 200 / 0.080 * r.sim_time
    assert abs(r.served - expected) / expected < 0.05


def test_batching_beats_gemv_on_utilization():
    """Immediate GEMV fills 1/rows of the array; deadline batching must reach
    much higher average batch and lower engine occupancy per unit work."""
    gemv = simulate(400, 0.080, _svc(), policy="immediate", sim_s=8.0)
    batch = simulate(400, 0.080, _svc(), policy="deadline", b_max=64, sim_s=8.0)
    assert sum(batch.batch_sizes) / len(batch.batch_sizes) > 8
    assert batch.busy_time < gemv.busy_time * 0.6


def test_deadline_policy_meets_deadlines_at_capacity():
    r = simulate(1000, 0.080, _svc(), policy="deadline", b_max=64, sim_s=8.0)
    s = r.summary()
    assert s["deadline_miss_frac"] < 0.01
    assert s["p99_ms"] < 80.0


def test_overload_detected():
    """At stream counts beyond engine capacity, misses must appear."""
    svc = ServiceModel(work_macs_per_stream=621e6, peak_macs_per_s=2e12,
                       rows=32, mapping_eff=0.85)
    # capacity ~ 2e12*0.85/621e6*0.08 ~ 219 streams; ask for 400
    r = simulate(400, 0.080, svc, policy="deadline", b_max=64, sim_s=6.0)
    assert r.summary()["deadline_miss_frac"] > 0.2
