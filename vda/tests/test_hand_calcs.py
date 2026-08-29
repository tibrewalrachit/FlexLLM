"""Reproduce the basic hand calculations as unit tests (M1 task 10).

Every headline number in the report must survive these checks.
"""
import math

from workloads.nemotron.build import build as nemotron
from workloads.parakeet.build import build as parakeet
from workloads.magpie.build import build as magpie
from workloads.nanocodec.build import build as nanocodec
from scheduler.deadline_sim import fill_interval_s


def test_nemotron_params_near_reported():
    w = nemotron()
    # card reports 600M; model-derived graph must land within 10%
    assert abs(w.total_params() - 600e6) / 600e6 < 0.10


def test_nemotron_kv_cache_hand_calc():
    """The prompt's '70-frame' hand calc, corrected with the card's 56 frames:
    24 layers x 56 frames x 1024 hidden x 2 (K,V) x 1 byte = 2.75 MB."""
    w = nemotron(chunk_ms=80, kv_bytes=1.0)
    kv = next(o for o in w.ops if o.name == "encoder.kv_cache")
    expected = 24 * 56 * 1024 * 2 * 1.0
    assert kv.state_bytes == expected
    assert abs(expected - 2.75e6) / 2.75e6 < 0.01
    # int4 KV halves it
    w4 = nemotron(chunk_ms=80, kv_bytes=0.5)
    kv4 = next(o for o in w4.ops if o.name == "encoder.kv_cache")
    assert kv4.state_bytes == expected / 2


def test_nemotron_state_bandwidth_order():
    """~2.95 MB read per 80 ms tick => ~37 MB/s/stream; 1000 streams ~ 37 GB/s."""
    w = nemotron(chunk_ms=80)
    bw = w.state_bw_bytes_per_s_per_stream()
    assert 25e6 < bw < 55e6
    assert 25 < 1000 * bw / 1e9 < 55


def test_parakeet_recompute_penalty():
    """Buffered/recompute streaming must cost tens of x more compute than
    cache-aware at 80 ms; that gap is the reason to build persistent-state HW."""
    a = nemotron(chunk_ms=80).macs_per_second_per_stream()
    b = parakeet(chunk_ms=80).macs_per_second_per_stream()
    assert b / a > 20


def test_magpie_params_near_reported():
    w = magpie()
    assert abs(w.total_params() - 364e6) / 364e6 < 0.15


def test_nanocodec_decoder_params_match_paper():
    """arXiv 2508.05835: decoder = 31.6M params. Modeled graph must reproduce
    it within 15% or the architecture config is wrong."""
    w = nanocodec()
    assert abs(w.total_params() - 31.6e6) / 31.6e6 < 0.15


def test_nanocodec_dominates_magpie_compute():
    """The M1 §6 question: codec vs transformer compute per TTS stream."""
    c = nanocodec().macs_per_second_per_stream()
    m = magpie().macs_per_second_per_stream()
    assert c > m, "NanoCodec should dominate TTS compute"


def test_microbatch_fill_intervals():
    """1,000 ASR streams @80ms => 12,500 frames/s;
    B=32 -> 2.56 ms, B=64 -> 5.12 ms, B=128 -> 10.24 ms."""
    assert math.isclose(1000 / 0.080, 12500)
    assert math.isclose(fill_interval_s(1000, 0.080, 32), 2.56e-3, rel_tol=1e-9)
    assert math.isclose(fill_interval_s(1000, 0.080, 64), 5.12e-3, rel_tol=1e-9)
    assert math.isclose(fill_interval_s(1000, 0.080, 128), 10.24e-3, rel_tol=1e-9)


def test_weight_sram_floor():
    """Prompt §7: Nemotron + Magpie ~ 964M params ~ 482 MB INT4 floor.
    Our graphs + NanoCodec must land in that regime (before overheads)."""
    total_params = (nemotron().total_params() + magpie().total_params()
                    + nanocodec().total_params())
    int4_mb = total_params * 0.5 / 1e6
    assert 400 < int4_mb < 560
