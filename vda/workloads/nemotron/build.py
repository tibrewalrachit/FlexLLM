"""Build the Nemotron 3.5 ASR streaming Workload from configs/workloads/nemotron.yaml.

Cache-aware streaming: per tick the accelerator processes only the NEW chunk
frames; attention reads the persistent left-context K/V cache from LPDDR.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from model.workload import Workload, cfg
from extraction import op_profiler as op

CFG_PATH = Path(__file__).resolve().parents[2] / "configs" / "workloads" / "nemotron.yaml"


def build(chunk_ms: int = 80, kv_bytes: float = 1.0,
          config_path: Path = CFG_PATH) -> Workload:
    c = yaml.safe_load(Path(config_path).read_text())
    enc, pred, joint = c["encoder"], c["prediction_network"], c["joint"]

    L = cfg(enc, "n_layers"); d = cfg(enc, "d_model"); dff = cfg(enc, "d_ff")
    heads = cfg(enc, "n_heads"); head_dim = d // heads
    k_conv = cfg(enc, "conv_kernel")
    sub = cfg(enc, "subsampling_factor"); sub_ch = cfg(enc, "subsampling_channels")
    sub_k = cfg(enc, "subsampling_conv_kernel"); mels = cfg(enc, "n_mels")
    left = cfg(enc, "att_left_context_frames")
    right = cfg(enc, "att_right_context_frames")
    lang = cfg(enc, "lang_onehot_dim")
    frame_ms = cfg(c, "frame_ms")
    vocab = cfg(c, "vocab_size")
    h = cfg(pred, "hidden"); emb = cfg(pred, "embed_dim")
    jh = cfg(joint, "hidden")
    sym_rate = cfg(c, "avg_symbols_per_frame")

    tick_s = chunk_ms / 1000.0
    F = chunk_ms // frame_ms            # new encoder frames per tick
    assert F >= 1, "chunk must cover >= 1 encoder frame"
    mel_frames = chunk_ms // 10         # 10 ms mel hop

    w = Workload(name=f"{c['name']}_chunk{chunk_ms}ms", kind=c["kind"], tick_s=tick_s,
                 meta={"chunk_ms": chunk_ms, "frames_per_tick": F,
                       "kv_bytes": kv_bytes, "left_context_frames": left,
                       "d_model": d, "n_layers": L})
    ops = w.ops

    # ---------------- frontend: dw-striding subsampling (3 stages of stride 2)
    # stage outputs (time x freq): (T/2, mels/2) -> (T/4, mels/4) -> (T/8, mels/8)
    t2, t4, t8 = mel_frames // 2, mel_frames // 4, mel_frames // 8
    f2, f4, f8 = mels // 2, mels // 4, mels // 8
    ops.append(op.conv2d("frontend.sub1", "frontend", sub_ch, 1, sub_k, sub_k, t2, f2))
    for i, (t_o, f_o) in enumerate([(t4, f4), (t8, f8)], start=2):
        ops.append(op.conv2d(f"frontend.sub{i}.dw", "frontend", sub_ch, sub_ch,
                             sub_k, sub_k, t_o, f_o, groups=sub_ch))
        ops.append(op.conv2d(f"frontend.sub{i}.pw", "frontend", sub_ch, sub_ch,
                             1, 1, t_o, f_o))
    ops.append(op.gemm("frontend.out_proj", "frontend", d, sub_ch * f8, execs=F))
    if lang:
        ops.append(op.gemm("frontend.lang_proj", "frontend", d, d + lang, execs=F,
                           notes="language one-hot concat projection (card)"))

    # ---------------- conformer stack (per layer, executed F times per tick)
    kv_len = left + F + right
    for i in range(L):
        p = f"encoder.layer{i:02d}"
        for ffn in ("ffn1", "ffn2"):
            ops.append(op.norm(f"{p}.{ffn}.ln", "encoder", d, execs=F))
            ops.append(op.gemm(f"{p}.{ffn}.up", "encoder", dff, d, execs=F))
            ops.append(op.elementwise(f"{p}.{ffn}.swish", "encoder", dff, execs=F))
            ops.append(op.gemm(f"{p}.{ffn}.down", "encoder", d, dff, execs=F))
        ops.append(op.norm(f"{p}.att.ln", "encoder", d, execs=F))
        for m in ("q", "k", "v", "o"):
            ops.append(op.gemm(f"{p}.att.{m}", "encoder", d, d, execs=F))
        ops.append(op.gemm(f"{p}.att.pos", "encoder", d, d, execs=F, bias=False,
                           notes="rel-pos embedding projection (Transformer-XL)"))
        ops.append(op.attention_scores(f"{p}.att.scores", "encoder", heads,
                                       head_dim, q_len=F, kv_len=kv_len))
        ops.append(op.elementwise(f"{p}.att.softmax", "encoder",
                                  heads * F * kv_len, op_type="softmax",
                                  macs_per_elem=4.0))
        # conv module: pw(2d) -> GLU -> dw(k) -> BN -> swish -> pw(d)
        ops.append(op.norm(f"{p}.conv.ln", "encoder", d, execs=F))
        ops.append(op.gemm(f"{p}.conv.pw1", "encoder", 2 * d, d, execs=F))
        ops.append(op.elementwise(f"{p}.conv.glu", "encoder", d, execs=F,
                                  macs_per_elem=2.0))
        ops.append(op.conv1d(f"{p}.conv.dw", "encoder", d, d, k_conv, F,
                             groups=d))
        ops.append(op.norm(f"{p}.conv.bn", "encoder", d, execs=F))
        ops.append(op.gemm(f"{p}.conv.pw2", "encoder", d, d, execs=F))

    # persistent streaming state (aggregated over layers)
    ops.append(op.kv_cache("encoder.kv_cache", "encoder", L, 2 * d, left, F,
                           kv_bytes=kv_bytes,
                           notes=f"cache-aware left context {left}fr (card)"))
    conv_hist = (k_conv - 1)
    ops.append(op.kv_cache("encoder.conv_cache", "encoder", L, d, conv_hist,
                           min(F, conv_hist), kv_bytes=1.0,
                           notes="depthwise-conv left history"))

    # ---------------- RNN-T decode (greedy)
    n_sym = sym_rate * F                        # emitted tokens per tick
    joint_evals = F * (1 + sym_rate)            # >=1 blank check per frame
    ops.append(op.embedding_table("pred.embed", "pred_net", vocab, emb,
                                  execs=n_sym, lookups=1))
    g, e = op.lstm("pred.lstm", "pred_net", h, emb, execs=n_sym)
    ops += [g, e]
    ops.append(op.gemm("joint.enc_proj", "joint", jh, d, execs=F, seq=True))
    ops.append(op.gemm("joint.pred_proj", "joint", jh, h, execs=n_sym, seq=True))
    ops.append(op.gemm("joint.out", "joint", vocab, jh, execs=joint_evals,
                       seq=True, sensitive=True))
    ops.append(op.elementwise("joint.argmax", "joint", vocab, execs=joint_evals,
                              op_type="sampling", seq=True, macs_per_elem=1.0))
    return w


if __name__ == "__main__":
    w = build()
    out = Path(__file__).parent
    w.to_json(out / "nemotron_80ms.json")
    w.to_csv(out / "nemotron_80ms.csv")
    for k, v in w.summary().items():
        print(f"{k:35s} {v:,.3f}" if isinstance(v, float) else f"{k:35s} {v}")
