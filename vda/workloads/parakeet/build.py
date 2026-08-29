"""Parakeet Unified 0.6B in buffered/RECOMPUTE streaming mode.

The same FastConformer-family encoder as Nemotron, but with no cache-aware
state: every chunk re-encodes (left buffer + chunk). We build it by reusing the
Nemotron builder with Parakeet's config and then scaling encoder executions by
the recompute factor. Persistent KV cache is replaced by a raw feature buffer.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from model.workload import Workload, cfg
from workloads.nemotron.build import build as build_cache_aware

CFG_PATH = Path(__file__).resolve().parents[2] / "configs" / "workloads" / "parakeet.yaml"


def build(chunk_ms: int = 80, config_path: Path = CFG_PATH) -> Workload:
    c = yaml.safe_load(Path(config_path).read_text())
    frame_ms = cfg(c, "frame_ms")
    buffer_left_s = cfg(c["recompute"], "buffer_left_s")
    mels = cfg(c["encoder"], "n_mels")

    # window re-encoded every tick, in encoder frames
    chunk_frames = chunk_ms // frame_ms
    buffer_frames = int(round(buffer_left_s * 1000 / frame_ms))
    window_frames = buffer_frames + chunk_frames
    recompute_factor = window_frames / chunk_frames

    w = build_cache_aware(chunk_ms=chunk_ms, config_path=config_path)
    w.name = f"{c['name']}_chunk{chunk_ms}ms"
    w.kind = c["kind"]
    w.meta.update({"recompute_factor": recompute_factor,
                   "window_frames": window_frames,
                   "buffer_left_s": buffer_left_s})

    kept = []
    for o in w.ops:
        if o.name in ("encoder.kv_cache", "encoder.conv_cache"):
            continue  # no persistent per-layer state in recompute mode
        if o.component in ("encoder", "frontend"):
            o.executions_per_tick *= recompute_factor
            if o.op_type == "attention_qk":
                # full self-attention over the window instead of cached-left:
                # q_len=kv_len=window vs cached q=F,kv=left+F -> additional factor
                cached_cost = chunk_frames * (w.meta["left_context_frames"] + chunk_frames)
                full_cost = window_frames * window_frames
                o.macs_per_exec *= full_cost / (cached_cost * recompute_factor)
        kept.append(o)
    w.ops = kept

    # persistent state = mel feature buffer (re-read fully every tick, append chunk)
    from extraction import op_profiler as op
    mel_frames_window = window_frames * (frame_ms // 10)
    mel_frames_chunk = chunk_frames * (frame_ms // 10)
    buf = op.kv_cache("frontend.mel_buffer", "frontend", 1, mels,
                      mel_frames_window, mel_frames_chunk, kv_bytes=1.0,
                      notes="raw mel window re-read every tick (recompute mode)")
    w.ops.append(buf)
    return w


if __name__ == "__main__":
    w = build()
    out = Path(__file__).parent
    w.to_json(out / "parakeet_80ms.json")
    w.to_csv(out / "parakeet_80ms.csv")
    for k, v in w.summary().items():
        print(f"{k:35s} {v:,.3f}" if isinstance(v, float) else f"{k:35s} {v}")
    print("recompute_factor", w.meta["recompute_factor"])
