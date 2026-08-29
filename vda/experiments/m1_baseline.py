"""M1 baseline: can ~600-750 MB card SRAM + ~100-150 GB/s LPDDR sustain
>=1,000 Nemotron 80ms streams + high-rate TTS under 150 W?

Also: workload characterization table, SRAM sizing table, TTFA critical path,
energy breakdown + sensitivity, GPU baseline comparison. Everything lands in
reports/m1/.
"""
from __future__ import annotations

import json
from pathlib import Path

from model.card import CardModel, StreamDemand
from model.memory import SramConfig, SramModel
from model.tile import TileGroup, TileConfig
from experiments.common import (REPORTS, FIGS, make_arch, make_demands,
                                evaluate_duplex, card_power, write_csv,
                                PRECISIONS)
from workloads.nemotron.build import build as build_nemotron
from workloads.parakeet.build import build as build_parakeet
from workloads.magpie.build import build as build_magpie
from workloads.nanocodec.build import build as build_nanocodec, profile_report
from extraction.state_profiler import profile as state_profile, write_csv as state_csv

TTS_TARGET_STREAMS = 200      # "high-rate TTS" reference load
ASR_TARGET_STREAMS = 1000


def workload_table():
    rows = []
    for name, w in [("nemotron_80ms", build_nemotron(80)),
                    ("nemotron_1120ms", build_nemotron(1120)),
                    ("parakeet_80ms_recompute", build_parakeet(80)),
                    ("magpie_decode", build_magpie()),
                    ("nanocodec_decoder", build_nanocodec())]:
        s = w.summary()
        seq_macs = sum(o.macs_per_tick for o in w.sequential_ops())
        rows.append({
            "model": name,
            "params_M": round(s["params_total"] / 1e6, 1),
            "weight_MB_w4s8": round(s["weight_bytes_w4_sensitive8"] / 1e6, 1),
            "gmacs_per_s_per_stream": round(s["gmacs_per_s_per_stream"], 2),
            "state_MB_per_stream": round(s["state_bytes_per_stream"] / 1e6, 3),
            "state_MBps_per_stream": round(s["state_mbps_per_stream"], 2),
            "tick_ms": round(s["tick_s"] * 1e3, 1),
            "seq_critical_macs_per_tick_M": round(seq_macs / 1e6, 1),
        })
    write_csv(rows, REPORTS / "workload_characterization.csv")
    return rows


def sram_sizing_table():
    """Why 250-500 MB was optimistic: raw INT4 floor vs realistic requirement."""
    nem = build_nemotron(); mag = build_magpie(); cod = build_nanocodec()
    m = SramModel(SramConfig(capacity_mb=0))
    rows = []
    for name, wl in [("nemotron", nem), ("magpie", mag), ("nanocodec_dec", cod)]:
        w4 = wl.weight_bytes("int4", "int8")
        w8 = wl.weight_bytes("int8", "int8")
        rows.append({"model": name,
                     "params_M": round(wl.total_params() / 1e6, 1),
                     "raw_int4_MB": round(wl.total_params() * 0.5 / 1e6, 1),
                     "w4_sensitive8_MB": round(w4 / 1e6, 1),
                     "required_sram_MB_with_overheads": round(m.required_mb(w4), 1),
                     "w8_required_MB": round(m.required_mb(w8), 1)})
    tot4 = sum(r["w4_sensitive8_MB"] for r in rows)
    totreq = sum(r["required_sram_MB_with_overheads"] for r in rows)
    rows.append({"model": "TOTAL(card, duplex)", "params_M":
                 sum(r["params_M"] for r in rows),
                 "raw_int4_MB": sum(r["raw_int4_MB"] for r in rows),
                 "w4_sensitive8_MB": round(tot4, 1),
                 "required_sram_MB_with_overheads": round(totreq, 1),
                 "w8_required_MB": sum(r["w8_required_MB"] for r in rows)})
    write_csv(rows, REPORTS / "sram_sizing.csv")
    return rows


def ttfa_model(arch=None, tech=None):
    """Accelerator TTFA: tokenized text in -> first codec frame out.
    Sequential chain: text-encoder prefill (token-parallel), cross-KV proj,
    1 base decoder step (CFG passes run on separate tiles in parallel),
    local transformer (16 sequential sub-steps), NanoCodec first frame.
    """
    if arch is None:
        arch, tech = make_arch()
    card = CardModel(arch, tech)
    die = card.dies[0]
    gemm = die.tiles["t_gemm"]; conv = die.tiles["t_conv"]

    mag = build_magpie(); cod = build_nanocodec()
    by = {o.name: o for o in mag.ops}
    text_len = mag.meta["text_len"]

    def t_gemm_macs(macs, batch_fill):
        eff = gemm.peak_macs_per_s() * min(1.0, batch_fill / gemm.cfg.rows) \
            * gemm.cfg.mapping_eff
        return macs / eff

    # 1) prefill: encoder layers, batched over text_len tokens -> full array
    prefill_macs = sum(o.macs_per_exec * (o.executions_per_tick /
                                          (mag.tick_s / mag.meta["utterance_s"]))
                       for o in mag.ops if o.component == "encoder")
    t_prefill = t_gemm_macs(prefill_macs, batch_fill=text_len)
    # 2) one decoder step: sequential GEMVs (CFG cond/uncond in parallel on
    #    different tiles); batch fill = 1 (single stream at TTFA)
    dec_macs = sum(o.macs_per_tick for o in mag.ops
                   if o.component == "decoder") / mag.meta["cfg_factor"]
    t_dec = t_gemm_macs(dec_macs, batch_fill=1)
    # 3) local transformer + heads: 16 sequential sub-steps
    lt_macs = sum(o.macs_per_tick for o in mag.ops
                  if o.component in ("local_tf", "heads"))
    t_lt = t_gemm_macs(lt_macs, batch_fill=1)
    # 4) codec first frame on T-CONV
    codec_macs = cod.macs_per_tick()
    t_codec = codec_macs / (conv.peak_macs_per_s() * conv.cfg.mapping_eff)
    # overheads: scheduling/NoC/state-init per stage
    t_overhead = 4 * 50e-6
    total = t_prefill + t_dec + t_lt + t_codec + t_overhead
    return {"t_prefill_ms": t_prefill * 1e3, "t_decoder_step_ms": t_dec * 1e3,
            "t_local_transformer_ms": t_lt * 1e3, "t_codec_frame_ms": t_codec * 1e3,
            "t_overhead_ms": t_overhead * 1e3, "ttfa_ms": total * 1e3,
            "target_ms": 30.0, "meets_target": total * 1e3 < 30.0}


def gpu_baseline():
    return {
        "reference": "Nemotron 3.5 ASR streaming, 80ms chunk on H100",
        "streams": 240,
        "source": "HF model card nvidia/nemotron-3.5-asr-streaming-0.6b (fetched 2026-08-29)",
        "software": "NeMo/Riva serving stack (version not stated on card)",
        "chunk_ms": 80, "precision": "unstated (assume FP16/BF16 serving)",
        "batching": "cross-stream batching in Riva (details unstated)",
        "power_w_assumed": 500,
        "power_note": "H100 SXM board power 350-700W; 500W assumed under load, confidence low",
        "streams_per_w": 240 / 500,
        "caveat": "vendor-reported; must be re-measured apples-to-apples before any 5x claim",
    }


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    out = {}

    print("== workload characterization ==")
    for r in workload_table():
        print(f"  {r['model']:26s} {r['params_M']:7.1f}M  "
              f"{r['gmacs_per_s_per_stream']:7.2f} GMAC/s/stream  "
              f"state {r['state_MBps_per_stream']:8.2f} MB/s")

    print("== SRAM sizing ==")
    sram_rows = sram_sizing_table()
    for r in sram_rows:
        print(f"  {r['model']:22s} raw_int4 {r['raw_int4_MB']:6.1f} MB  "
              f"-> required {r['required_sram_MB_with_overheads']:6.1f} MB")
    out["sram_sizing"] = sram_rows

    # NanoCodec profile artifacts
    cod = build_nanocodec()
    profile_report(cod, REPORTS)

    # state profiles (Nemotron across chunks/precisions/streams)
    state_csv(state_profile(build_nemotron), REPORTS / "nemotron_state_profile.csv")

    print("== M1 core question: baseline duplex card ==")
    arch, tech = make_arch(sram_mb=512, n_dies=2, lpddr_width=128)
    card = CardModel(arch, tech)
    asr, tts = make_demands()
    r = evaluate_duplex(card, asr, tts, TTS_TARGET_STREAMS, microbatch=64)
    p = card_power(card, asr, tts, min(r["asr_streams_max"], 4000),
                   r["tts_streams"], 64)
    ok = (r["asr_streams_max"] >= ASR_TARGET_STREAMS and r["tts_feasible"]
          and p["total_w"] <= 150)
    print(f"  2x512MB dies, x128 LPDDR5X ({card.lpddr.cfg.sustainable_gbs:.0f} GB/s sust.)")
    print(f"  ASR streams max: {r['asr_streams_max']:.0f}  binding: {r['asr_binding']}"
          f"  next: {r['asr_next']}")
    print(f"  TTS {TTS_TARGET_STREAMS} streams feasible: {r['tts_feasible']}"
          f"  ({r['lpddr_gbs_tts']:.1f} GB/s of state BW)")
    print(f"  card power at operating point: {p['total_w']:.1f} W  -> "
          f"{'MEETS' if ok else 'FAILS'} (>=1000 ASR + TTS, <=150 W)")
    out["baseline"] = {"arch": "2x512MB/x128", "result": r,
                       "power": {k: v for k, v in p.items() if not isinstance(v, dict)},
                       "meets_m1_target": bool(ok)}

    print("== TTFA ==")
    tt = ttfa_model(arch, tech)
    for k, v in tt.items():
        print(f"  {k:26s} {v}")
    out["ttfa"] = tt
    write_csv([tt], REPORTS / "ttfa.csv")

    out["gpu_baseline"] = gpu_baseline()
    hb = out["gpu_baseline"]["streams_per_w"]
    vda_spw = min(r["asr_streams_max"], 4000) / p["total_w"]
    out["efficiency_vs_h100_modeled"] = vda_spw / hb
    print(f"== modeled streams/W: {vda_spw:.1f} vs H100 {hb:.2f} "
          f"({vda_spw/hb:.0f}x, MODELED, unmeasured) ==")

    # energy sensitivity: +/-2x on the three least-certain energy params
    sens = []
    for pname in ("sram_read_pj_per_byte", "mac_int4_pj", "lpddr5x_pj_per_bit"):
        for mult in (0.5, 1.0, 2.0):
            a2, t2 = make_arch(sram_mb=512, n_dies=2)
            import copy as _c
            t2 = _c.deepcopy(t2)
            t2["energy"][pname]["value"] *= mult
            c2 = CardModel(a2, t2)
            p2 = card_power(c2, asr, tts, min(r["asr_streams_max"], 4000),
                            TTS_TARGET_STREAMS, 64)
            sens.append({"param": pname, "multiplier": mult,
                         "total_w": round(p2["total_w"], 2)})
    write_csv(sens, REPORTS / "energy_sensitivity.csv")
    out["energy_sensitivity"] = sens

    (REPORTS / "m1_baseline.json").write_text(
        json.dumps(out, indent=1, default=str))
    print(f"artifacts -> {REPORTS}")
    return out


if __name__ == "__main__":
    main()
