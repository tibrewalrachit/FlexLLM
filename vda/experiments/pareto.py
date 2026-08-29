"""M1 architecture sweep (§17) + Pareto frontiers.

Sweeps SRAM/die x dies x LPDDR x microbatch x MACs/tile x clock x precision,
evaluates the duplex deployment (ASR dies + TTS dies sharing card LPDDR), and
emits the full grid CSV + Pareto plots. TTS load is fixed at 200 streams
(the 'high-rate TTS' reference) whenever the TTS side is feasible.
"""
from __future__ import annotations

import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model.card import CardModel
from experiments.common import (REPORTS, FIGS, make_arch, make_demands,
                                evaluate_duplex, card_power, write_csv)

SRAM_OPTS = (256, 320, 384, 512)
DIE_OPTS = (1, 2, 4)
LPDDR_OPTS = (64, 128, 256)
BATCH_OPTS = (8, 16, 32, 64, 128, 256)
MACS_OPTS = (256, 512, 1024)
CLOCK_OPTS = (0.5, 0.75, 1.0, 1.25)
PRECISIONS = ("W4A8_KV8", "W4A8_KV4", "W8A8_KV8")
TTS_STREAMS = 200


def die_split(n_dies):
    if n_dies == 1:
        return 1, 0        # single die runs ASR only (no SRAM for both stacks)
    return n_dies // 2, n_dies - n_dies // 2


def evaluate(sram, dies, lpddr, macs, clock, precision, demands_cache):
    asr, tts = demands_cache[precision]
    arch, tech = make_arch(sram_mb=sram, n_dies=dies, lpddr_width=lpddr,
                           macs_per_tile=macs, clock_ghz=clock)
    card = CardModel(arch, tech)
    asr_dies, tts_dies = die_split(dies)
    best = None
    for b in BATCH_OPTS:
        r = evaluate_duplex(card, asr, tts,
                            TTS_STREAMS if tts_dies else 0, b,
                            asr_dies=asr_dies, tts_dies=tts_dies)
        if best is None or r["asr_streams_max"] > best[0]["asr_streams_max"]:
            best = (r, b)
    r, b = best
    streams = min(r["asr_streams_max"], 8000)
    p = card_power(card, asr, tts, streams, r["tts_streams"], b,
                   asr_dies=asr_dies, tts_dies=max(tts_dies, 1))
    area = card.card_area_mm2()
    # crude cost proxy: die area ^1.5 (yield) x dies + LPDDR width
    cost = dies * (card.die_areas()["total"] / 100) ** 1.5 * 100 + lpddr * 0.15
    return {
        "sram_mb_die": sram, "n_dies": dies, "card_sram_mb": sram * dies,
        "lpddr_width": lpddr, "macs_per_tile": macs, "clock_ghz": clock,
        "precision": precision, "microbatch": b,
        "asr_streams": round(streams, 0),
        "binding": r["asr_binding"], "next": r["asr_next"],
        "tts_streams": r["tts_streams"], "tts_feasible": r["tts_feasible"],
        "power_w": round(p["total_w"], 1),
        "streams_per_w": round(streams / p["total_w"], 1),
        "card_area_mm2": round(area, 1),
        "streams_per_mm2": round(streams / area, 2),
        "cost_proxy": round(cost, 1),
        "streams_per_cost": round(streams / cost, 2),
        "meets_1000_asr": bool(streams >= 1000),
        "meets_power": bool(p["total_w"] <= 150),
        # the M1 duplex criterion: the card must actually carry the TTS load
        "meets_duplex": bool(r["tts_feasible"]
                             and r["tts_streams"] >= TTS_STREAMS),
    }


def pareto_front(rows, x_key, y_key, maximize_both=True):
    pts = sorted(rows, key=lambda r: -r[x_key])
    front, best_y = [], -1e18
    for r in pts:
        if r[y_key] > best_y:
            front.append(r); best_y = r[y_key]
    return front


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    demands_cache = {p: make_demands(precision=p) for p in PRECISIONS}
    rows = []
    for sram, dies, lpddr, macs, clock, prec in itertools.product(
            SRAM_OPTS, DIE_OPTS, LPDDR_OPTS, MACS_OPTS, CLOCK_OPTS, PRECISIONS):
        rows.append(evaluate(sram, dies, lpddr, macs, clock, prec, demands_cache))
    write_csv(rows, REPORTS / "architecture_sweep.csv")

    feasible = [r for r in rows if r["meets_1000_asr"] and r["meets_power"]
                and r["meets_duplex"]]
    print(f"{len(rows)} configs swept; {len(feasible)} meet "
          f">=1000 ASR + {TTS_STREAMS} TTS + <=150W")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ok = feasible
    bad = [r for r in rows if r not in feasible]
    axes[0].scatter([r["power_w"] for r in bad], [r["asr_streams"] for r in bad],
                    s=8, c="lightgray", label="infeasible/partial")
    axes[0].scatter([r["power_w"] for r in ok], [r["asr_streams"] for r in ok],
                    s=14, c="tab:blue", label="feasible")
    axes[0].axhline(1000, ls="--", c="r", lw=0.8)
    axes[0].axvline(150, ls="--", c="r", lw=0.8)
    axes[0].set_xlabel("card power (W)"); axes[0].set_ylabel("ASR streams")
    axes[0].set_title("streams vs power (all configs)")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    front = pareto_front(feasible, "streams_per_w", "streams_per_mm2")
    axes[1].scatter([r["streams_per_w"] for r in feasible],
                    [r["streams_per_mm2"] for r in feasible], s=10, c="tab:gray")
    axes[1].plot([r["streams_per_w"] for r in front],
                 [r["streams_per_mm2"] for r in front], "o-", c="tab:red",
                 label="Pareto front")
    axes[1].set_xlabel("ASR streams / W"); axes[1].set_ylabel("ASR streams / mm2")
    axes[1].set_title("efficiency Pareto (feasible configs)")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "pareto.png", dpi=130)

    if feasible:
        best_w = max(feasible, key=lambda r: r["streams_per_w"])
        best_a = max(feasible, key=lambda r: r["streams_per_mm2"])
        best_c = max(feasible, key=lambda r: r["streams_per_cost"])
        write_csv([best_w, best_a, best_c], REPORTS / "pareto_winners.csv")
        print("best streams/W  :", {k: best_w[k] for k in
              ("sram_mb_die", "n_dies", "lpddr_width", "macs_per_tile",
               "clock_ghz", "precision", "microbatch", "asr_streams",
               "power_w", "streams_per_w", "binding")})
        print("best streams/mm2:", {k: best_a[k] for k in
              ("sram_mb_die", "n_dies", "lpddr_width", "asr_streams",
               "card_area_mm2", "streams_per_mm2", "binding")})
    return rows, feasible


if __name__ == "__main__":
    main()
