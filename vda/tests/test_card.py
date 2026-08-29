"""Card-model sanity: bottleneck identification, monotonicity, SRAM math."""
import yaml
from pathlib import Path

from model.card import CardModel, StreamDemand, load_arch
from model.memory import SramConfig, SramModel
from workloads.nemotron.build import build as nemotron


def _card():
    arch, tech = load_arch("baseline_2die")
    return CardModel(arch, tech)


def test_binding_constraint_reported():
    card = _card()
    d = StreamDemand.from_workload(nemotron())
    r = card.analyze(d, microbatch=64, n_dies_used=1)
    assert r["binding"] in r["limits"]
    assert r["streams_max"] == min(r["limits"].values())
    assert r["next_value"] >= r["binding_value"]


def test_more_lpddr_more_streams_when_bw_bound():
    card = _card()
    d = StreamDemand.from_workload(nemotron())
    lo = card.analyze(d, 64, 1, lpddr_gbs_share=40.0)
    hi = card.analyze(d, 64, 1, lpddr_gbs_share=200.0)
    assert hi["streams_max"] >= lo["streams_max"]
    if lo["binding"] == "lpddr_bw":
        assert hi["streams_max"] > lo["streams_max"]


def test_sram_overheads_inflate_requirement():
    m = SramModel(SramConfig(capacity_mb=320))
    need = m.required_mb(300e6)   # 300 MB of raw weights
    assert need > 300 * 1.15      # overheads must cost >15%


def test_microbatch_improves_gemm_limit():
    card = _card()
    d = StreamDemand.from_workload(nemotron())
    r8 = card.analyze(d, 8, 1)
    r64 = card.analyze(d, 64, 1)
    assert (r64["limits"]["compute_t_gemm"]
            > r8["limits"]["compute_t_gemm"])


def test_power_scales_with_streams():
    card = _card()
    d = StreamDemand.from_workload(nemotron())
    p1 = card.operating_point(d, 500, 64, 1)
    p2 = card.operating_point(d, 1000, 64, 1)
    assert p2["dynamic_w"] > p1["dynamic_w"]
    assert p2["total_w"] > p1["total_w"]
