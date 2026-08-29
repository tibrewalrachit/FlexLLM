"""SRAM sweep (M1 §7): which card/die SRAM options actually fit which model
sets, at which precisions - with overheads accounted."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.common import REPORTS, FIGS, make_demands, write_csv
from model.memory import SramConfig, SramModel

CARD_OPTS = (512, 600, 640, 704, 768, 1024)
DIE_OPTS = (256, 320, 384, 448, 512)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    rows = []
    for prec in ("W4A8_KV8", "W8A8_KV8"):
        asr, tts = make_demands(precision=prec)
        m = SramModel(SramConfig(capacity_mb=0))
        req_asr = m.required_mb(asr.weight_bytes)
        req_tts = m.required_mb(tts.weight_bytes)
        for die_mb in DIE_OPTS:
            sm = SramModel(SramConfig(capacity_mb=die_mb))
            rows.append({
                "precision": prec, "die_sram_mb": die_mb,
                "asr_die_required_mb": round(req_asr, 1),
                "tts_die_required_mb": round(req_tts, 1),
                "asr_fits": sm.fits(asr.weight_bytes),
                "tts_fits": sm.fits(tts.weight_bytes),
                "duplex_min_card_mb": round(req_asr + req_tts, 1),
            })
    write_csv(rows, REPORTS / "sram_sweep.csv")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    w4 = [r for r in rows if r["precision"] == "W4A8_KV8"]
    ax.bar(["ASR die\n(Nemotron W4)", "TTS die\n(Magpie+NanoCodec W4)",
            "ASR die\n(Nemotron W8)", "TTS die\n(W8)"],
           [w4[0]["asr_die_required_mb"], w4[0]["tts_die_required_mb"],
            [r for r in rows if r["precision"] == "W8A8_KV8"][0]["asr_die_required_mb"],
            [r for r in rows if r["precision"] == "W8A8_KV8"][0]["tts_die_required_mb"]],
           color=["tab:blue", "tab:orange", "tab:blue", "tab:orange"], alpha=0.8)
    for mb in DIE_OPTS:
        ax.axhline(mb, ls=":", c="gray", lw=0.7)
        ax.text(3.55, mb + 5, f"{mb} MB die", fontsize=7)
    ax.set_ylabel("required die SRAM (MB, incl. overheads)")
    ax.set_title("Weight-residency requirement vs die SRAM options")
    fig.tight_layout()
    fig.savefig(FIGS / "sram_requirements.png", dpi=130)
    for r in rows[:len(DIE_OPTS)]:
        print(r)


if __name__ == "__main__":
    main()
