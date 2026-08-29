"""DES study of deadline-aware periodic microbatching (M1 §10).

Verifies the fill-interval arithmetic by simulation, compares policies, and
produces the batch-vs-latency/utilization plots.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.common import REPORTS, FIGS, write_csv
from scheduler.periodic_microbatch import ServiceModel, simulate
from scheduler.deadline_sim import sweep_batches, fill_interval_s
from workloads.nemotron.build import build as build_nemotron


def service_for_die(n_tiles=16, macs=1024, clock=1.0, rows=32, eff=0.85):
    w = build_nemotron(80)
    return ServiceModel(
        work_macs_per_stream=w.macs_per_tick("t_gemm"),
        peak_macs_per_s=n_tiles * macs * clock * 1e9,
        rows=rows, mapping_eff=eff), w


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    svc, w = service_for_die()
    period = w.tick_s

    # sanity vs hand calc at 1000 streams
    for b in (32, 64, 128):
        print(f"fill interval S=1000 B={b}: {fill_interval_s(1000, period, b)*1e3:.2f} ms")

    rows = []
    for n in (240, 500, 1000, 2000, 4000):
        pols = (("immediate", "fixed", "roundrobin", "deadline") if n <= 500
                else ("fixed", "roundrobin", "deadline"))
        sim_s = 12.0 if n <= 1000 else 6.0
        rows += [dict(r, n_streams=n) for r in
                 sweep_batches(n, period, svc, policies=pols, sim_s=sim_s)]
        # one short immediate-GEMV run at high n to document saturation
        if n > 500:
            from scheduler.periodic_microbatch import simulate
            r = simulate(n, period, svc, policy="immediate", b_max=1, sim_s=2.0)
            rows.append(dict(r.summary(), n_streams=n))
    write_csv(rows, REPORTS / "microbatch_sweep.csv")

    # plots for the deadline policy
    dl = [r for r in rows if r["policy"] == "deadline"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for n in (240, 1000, 4000):
        pts = sorted([r for r in dl if r["n_streams"] == n], key=lambda r: r["b_max"])
        axes[0].plot([r["b_max"] for r in pts], [r["engine_util"] * 100 for r in pts],
                     marker="o", label=f"{n} streams")
        axes[1].plot([r["b_max"] for r in pts], [r["p99_ms"] for r in pts],
                     marker="o", label=f"{n} streams")
        axes[2].plot([r["b_max"] for r in pts], [r["avg_batch"] for r in pts],
                     marker="o", label=f"{n} streams")
    axes[0].set_xlabel("B_max"); axes[0].set_ylabel("engine occupancy %")
    axes[1].set_xlabel("B_max"); axes[1].set_ylabel("p99 frame latency (ms)")
    axes[1].axhline(80, ls="--", c="r", lw=0.8, label="deadline 80ms")
    axes[2].set_xlabel("B_max"); axes[2].set_ylabel("achieved avg batch")
    for ax in axes:
        ax.set_xscale("log", base=2); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("Deadline-aware periodic microbatching (Nemotron 80ms, 1 die)")
    fig.tight_layout()
    fig.savefig(FIGS / "microbatch_deadline.png", dpi=130)

    # policy comparison at 1000 streams
    pol = [r for r in rows if r["n_streams"] == 1000]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for policy, marker in [("immediate", "x"), ("fixed", "s"),
                           ("roundrobin", "^"), ("deadline", "o")]:
        pts = sorted([r for r in pol if r["policy"] == policy],
                     key=lambda r: r["b_max"])
        ax.plot([r["engine_util"] * 100 for r in pts],
                [r["p99_ms"] for r in pts], marker=marker, label=policy)
    ax.set_xlabel("engine occupancy % (lower = more headroom)")
    ax.set_ylabel("p99 latency (ms)"); ax.set_yscale("log")
    ax.grid(alpha=0.3); ax.legend()
    ax.set_title("Policy comparison, 1000 Nemotron streams @80ms")
    fig.tight_layout()
    fig.savefig(FIGS / "microbatch_policies.png", dpi=130)

    best = min((r for r in dl if r["n_streams"] == 1000
                and r["deadline_miss_frac"] < 0.001),
               key=lambda r: r["p99_ms"])
    print("best deadline point @1000 streams:", best)
    return rows


if __name__ == "__main__":
    main()
