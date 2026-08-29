"""Shared experiment infrastructure: programmatic architecture construction,
demand assembly, duplex-card evaluation."""
from __future__ import annotations

import copy
import csv
from pathlib import Path

import yaml

from model.card import CardModel, StreamDemand, load_arch
from workloads.nemotron.build import build as build_nemotron
from workloads.parakeet.build import build as build_parakeet
from workloads.magpie.build import build as build_magpie
from workloads.nanocodec.build import build as build_nanocodec

REPORTS = Path(__file__).resolve().parents[1] / "reports" / "m1"
FIGS = REPORTS / "figs"

PRECISIONS = {
    #                weights  sensitive  kv_bytes  mac_int4
    "W4A8_KV8": dict(weights="int4", sensitive="int8", kv_bytes=1.0, int4=True),
    "W4A8_KV4": dict(weights="int4", sensitive="int8", kv_bytes=0.5, int4=True),
    "W8A8_KV8": dict(weights="int8", sensitive="int8", kv_bytes=1.0, int4=False),
}


def make_arch(sram_mb=320, n_dies=2, lpddr_width=128, macs_per_tile=1024,
              clock_ghz=1.0, n_gemm_tiles=16, n_conv_tiles=8,
              lpddr_efficiency=0.75) -> tuple[dict, dict]:
    arch, tech = load_arch("baseline_2die")
    arch = copy.deepcopy(arch)
    arch["card"]["n_dies"] = n_dies
    arch["card"]["lpddr"]["width_bits"] = lpddr_width
    arch["card"]["lpddr"]["efficiency"] = lpddr_efficiency
    d = arch["die"]
    d["sram_mb"] = sram_mb
    d["tiles"]["t_gemm"].update(count=n_gemm_tiles, macs=macs_per_tile,
                                clock_ghz=clock_ghz)
    d["tiles"]["t_conv"].update(clock_ghz=clock_ghz)
    d["tiles"]["t_seq"].update(clock_ghz=clock_ghz)
    d["noc"]["clock_ghz"] = clock_ghz
    return arch, tech


def make_demands(chunk_ms=80, precision="W4A8_KV8"):
    p = PRECISIONS[precision]
    asr_w = build_nemotron(chunk_ms=chunk_ms, kv_bytes=p["kv_bytes"])
    tts_w = build_magpie(kv_bytes=p["kv_bytes"])
    codec_w = build_nanocodec()
    asr = StreamDemand.from_workload(asr_w, p["weights"], p["sensitive"])
    tts = (StreamDemand.from_workload(tts_w, p["weights"], p["sensitive"])
           + StreamDemand.from_workload(codec_w, p["weights"], p["sensitive"]))
    return asr, tts


def evaluate_duplex(card: CardModel, asr: StreamDemand, tts: StreamDemand,
                    tts_streams: float, microbatch: int,
                    asr_dies: int = None, tts_dies: int = None) -> dict:
    """Duplex deployment: ASR on `asr_dies`, Magpie+NanoCodec on `tts_dies`.
    Shared LPDDR: TTS takes what it needs; ASR gets the remainder."""
    n = card.n_dies
    asr_dies = asr_dies if asr_dies is not None else max(1, n // 2)
    tts_dies = tts_dies if tts_dies is not None else n - asr_dies
    if tts_dies == 0:
        tts_streams = 0.0

    total_gbs = card.lpddr.cfg.sustainable_gbs
    tts_gbs = tts_streams * tts.state_bytes_per_s / 1e9
    asr_gbs = max(total_gbs - tts_gbs, 0.0)

    # TTS side feasibility (compute/sram on its dies)
    tts_ok, tts_binding = True, None
    if tts_dies > 0 and tts_streams > 0:
        r_tts = card.analyze(tts, microbatch, tts_dies,
                             lpddr_gbs_share=tts_gbs + 1e-9)
        # bw share exactly sized to demand; check the non-bw limits
        non_bw = {k: v for k, v in r_tts["limits"].items() if k != "lpddr_bw"}
        tts_max = min(non_bw.values())
        tts_ok = tts_max >= tts_streams and tts_gbs < total_gbs
        tts_binding = min(non_bw, key=non_bw.get)

    r_asr = card.analyze(asr, microbatch, asr_dies, lpddr_gbs_share=asr_gbs)
    asr_max = r_asr["streams_max"]

    op = card.operating_point(asr, min(asr_max, 1e7), microbatch, asr_dies) \
        if asr_max > 0 else None
    return {"asr_streams_max": asr_max, "asr_binding": r_asr["binding"],
            "asr_next": r_asr["next_constraint"],
            "asr_limits": r_asr["limits"],
            "tts_streams": tts_streams if tts_ok else 0.0,
            "tts_feasible": tts_ok, "tts_binding": tts_binding,
            "lpddr_gbs_tts": tts_gbs, "lpddr_gbs_total": total_gbs}


def card_power(card: CardModel, asr, tts, asr_streams, tts_streams,
               microbatch, asr_dies=1, tts_dies=1) -> dict:
    pa = card.operating_point(asr, asr_streams, microbatch, max(asr_dies, 1))
    out = {"asr_dynamic_w": pa["dynamic_w"], "static_w": pa["static_w"],
           "asr_util": pa["utilization"],
           "dynamic_breakdown_w": dict(pa["dynamic_breakdown_w"]),
           "static_breakdown_w": pa["static_breakdown_w"]}
    tts_dyn = 0.0
    if tts_streams > 0 and tts_dies > 0:
        pt = card.operating_point(tts, tts_streams, microbatch, tts_dies)
        tts_dyn = pt["dynamic_w"]
        out["tts_util"] = pt["utilization"]
        for k, v in pt["dynamic_breakdown_w"].items():
            out["dynamic_breakdown_w"][k] = out["dynamic_breakdown_w"].get(k, 0) + v
    out["tts_dynamic_w"] = tts_dyn
    out["total_w"] = pa["dynamic_w"] + tts_dyn + pa["static_w"]
    return out


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
