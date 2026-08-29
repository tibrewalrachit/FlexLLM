"""Precision experiments (M1 §13): SRAM cost, state bandwidth and stream
capacity for W4A8/W8A8 x KV8/KV4 recipes. Quality gates (WER, codec-token
agreement) are FPGA-track work; here we track the resource side and record the
gates as acceptance criteria in the report."""
from __future__ import annotations

from experiments.common import (REPORTS, make_arch, make_demands,
                                evaluate_duplex, write_csv)
from model.card import CardModel
from model.memory import SramConfig, SramModel

RECIPES = ("W4A8_KV8", "W4A8_KV4", "W8A8_KV8")


def main():
    m = SramModel(SramConfig(capacity_mb=0))
    rows = []
    for prec in RECIPES:
        asr, tts = make_demands(precision=prec)
        arch, tech = make_arch(sram_mb=512, n_dies=2, lpddr_width=128)
        card = CardModel(arch, tech)
        r = evaluate_duplex(card, asr, tts, 200, 64)
        rows.append({
            "recipe": prec,
            "asr_weight_mb": round(asr.weight_bytes / 1e6, 1),
            "asr_sram_required_mb": round(m.required_mb(asr.weight_bytes), 1),
            "tts_sram_required_mb": round(m.required_mb(tts.weight_bytes), 1),
            "asr_state_mb_per_stream": round(asr.state_capacity_bytes / 1e6, 2),
            "asr_state_mbps_per_stream": round(asr.state_bytes_per_s / 1e6, 1),
            "asr_streams_max_2x512_x128": round(r["asr_streams_max"], 0),
            "binding": r["asr_binding"],
            "quality_gate": ("<=0.2 abs WER degradation (target <=0.1) on "
                             "LibriSpeech/FLEURS; TTS codec-token agreement + "
                             "perceptual regression - measured on FPGA track"),
        })
    write_csv(rows, REPORTS / "precision_sweep.csv")
    for r in rows:
        print({k: r[k] for k in list(r)[:8]})


if __name__ == "__main__":
    main()
