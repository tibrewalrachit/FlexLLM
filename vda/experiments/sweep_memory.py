"""LPDDR sweep (M1 §11): streams supportable vs aggregate LPDDR configuration,
plus channel-count requirements per target."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.common import REPORTS, FIGS, make_demands, write_csv
from model.memory import LpddrConfig

WIDTHS = (64, 128, 256)
EFFECTIVE_GBS = (50, 75, 100, 125, 150, 200)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    asr8, tts8 = make_demands(precision="W4A8_KV8")
    asr4, tts4 = make_demands(precision="W4A8_KV4")
    rows = []
    for width in WIDTHS:
        lp = LpddrConfig(width_bits=width)
        for name, d in (("nemotron_kv8", asr8), ("nemotron_kv4", asr4),
                        ("tts_kv8", tts8)):
            rows.append({
                "config": f"x{width}", "width_bits": width,
                "theoretical_gbs": round(lp.theoretical_gbs, 1),
                "sustainable_gbs": round(lp.sustainable_gbs, 1),
                "workload": name,
                "streams_at_sustainable": round(lp.sustainable_gbs * 1e9
                                                / d.state_bytes_per_s, 0),
                "x64_groups": lp.n_x64_groups,
            })
    write_csv(rows, REPORTS / "lpddr_sweep.csv")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, d, c in (("Nemotron 80ms KV8", asr8, "tab:blue"),
                       ("Nemotron 80ms KV4", asr4, "tab:cyan"),
                       ("Magpie+NanoCodec KV8", tts8, "tab:orange")):
        xs = list(EFFECTIVE_GBS)
        ys = [g * 1e9 / d.state_bytes_per_s for g in xs]
        ax.plot(xs, ys, marker="o", c=c, label=name)
    ax.axhline(1000, ls="--", c="r", lw=0.8)
    ax.text(51, 1050, ">=1000 ASR target", fontsize=8, c="r")
    for w in WIDTHS:
        g = LpddrConfig(width_bits=w).sustainable_gbs
        ax.axvline(g, ls=":", c="gray", lw=0.8)
        ax.text(g + 1, 150, f"x{w}", fontsize=8)
    ax.set_xlabel("sustainable LPDDR bandwidth (GB/s)")
    ax.set_ylabel("streams supportable (state-BW-bound)")
    ax.set_yscale("log"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("Streams vs LPDDR state bandwidth")
    fig.tight_layout()
    fig.savefig(FIGS / "streams_vs_lpddr.png", dpi=130)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
