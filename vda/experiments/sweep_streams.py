"""Streams sweep: resource demand vs stream count for both workload classes,
against LPDDR/compute capacity lines (M1 report 'Memory' + 'Compute' plots)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.common import REPORTS, FIGS, make_arch, make_demands, write_csv
from model.card import CardModel

STREAMS = (240, 500, 1000, 2000, 4000)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    rows = []
    for prec in ("W4A8_KV8", "W4A8_KV4"):
        asr, tts = make_demands(precision=prec)
        for n in STREAMS:
            rows.append({
                "precision": prec, "workload": "nemotron_80ms", "streams": n,
                "state_bw_gbs": n * asr.state_bytes_per_s / 1e9,
                "state_capacity_gb": n * asr.state_capacity_bytes / 1e9,
                "tmacs_gemm": n * asr.gemm_macs_per_s / 1e12,
                "tmacs_conv": n * asr.conv_macs_per_s / 1e12,
            })
            rows.append({
                "precision": prec, "workload": "magpie+nanocodec", "streams": n,
                "state_bw_gbs": n * tts.state_bytes_per_s / 1e9,
                "state_capacity_gb": n * tts.state_capacity_bytes / 1e9,
                "tmacs_gemm": n * tts.gemm_macs_per_s / 1e12,
                "tmacs_conv": n * tts.conv_macs_per_s / 1e12,
            })
    write_csv(rows, REPORTS / "streams_sweep.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for wl, color in (("nemotron_80ms", "tab:blue"), ("magpie+nanocodec", "tab:orange")):
        for prec, ls in (("W4A8_KV8", "-"), ("W4A8_KV4", "--")):
            pts = [r for r in rows if r["workload"] == wl and r["precision"] == prec]
            axes[0].plot([r["streams"] for r in pts], [r["state_bw_gbs"] for r in pts],
                         ls, c=color, marker="o", ms=3, label=f"{wl} {prec}")
            axes[1].plot([r["streams"] for r in pts], [r["state_capacity_gb"] for r in pts],
                         ls, c=color, marker="o", ms=3, label=f"{wl} {prec}")
        pts = [r for r in rows if r["workload"] == wl and r["precision"] == "W4A8_KV8"]
        axes[2].plot([r["streams"] for r in pts],
                     [r["tmacs_gemm"] + r["tmacs_conv"] for r in pts],
                     c=color, marker="o", ms=3, label=wl)
    for gbs, name in ((51, "x64"), (102, "x128"), (205, "x256")):
        axes[0].axhline(gbs, ls=":", c="gray", lw=0.8)
        axes[0].text(250, gbs * 1.03, f"LPDDR5X {name} sustainable", fontsize=7)
    axes[0].set_ylabel("state bandwidth (GB/s)")
    axes[1].set_ylabel("state capacity (GB)")
    axes[1].axhline(32 * 0.9, ls=":", c="gray", lw=0.8)
    axes[1].text(250, 29.5, "32GB LPDDR (90%)", fontsize=7)
    axes[2].set_ylabel("required TMAC/s (effective)")
    axes[2].axhline(2 * 13.9, ls=":", c="gray", lw=0.8)
    axes[2].text(250, 28.5, "2 dies x 16x1024 @1GHz (eff)", fontsize=7)
    for ax in axes:
        ax.set_xlabel("concurrent streams"); ax.set_xscale("log")
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.suptitle("Per-resource demand vs stream count")
    fig.tight_layout()
    fig.savefig(FIGS / "streams_vs_resources.png", dpi=130)
    print("wrote", REPORTS / "streams_sweep.csv")


if __name__ == "__main__":
    main()
