"""Magpie TTS v2607 decode-side Workload + prefill (TTFA) op list.

Tick = one BASE DECODER step. With NanoCodec at 21.5 fps and frame stacking x2,
the base decoder runs at 21.5/2 = 10.75 steps/s; each step emits 2 codec frames
x 8 codebooks via the local transformer.

CFG doubles all decoder-stack compute (conditional + unconditional pass).
The text-encoder prefill is a per-UTTERANCE cost: it is returned as a separate
op list (for the TTFA critical path) and amortized into the per-tick workload
with executions scaled by tick_s / utterance_s.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from model.workload import Workload, cfg
from extraction import op_profiler as op

CFG_PATH = Path(__file__).resolve().parents[2] / "configs" / "workloads" / "magpie.yaml"


def _decoder_layer_ops(prefix, d, heads, dff, ctx_len, text_len, execs, kv_bytes,
                       new_pos=1):
    """One decoder layer executed `execs` times per tick (CFG folded into execs)."""
    head_dim = d // heads
    ops = []
    ops.append(op.norm(f"{prefix}.ln_self", "decoder", d, execs=execs, seq=True))
    for m in ("q", "k", "v", "o"):
        ops.append(op.gemm(f"{prefix}.self.{m}", "decoder", d, d, execs=execs, seq=True))
    ops.append(op.attention_scores(f"{prefix}.self.scores", "decoder", heads,
                                   head_dim, q_len=new_pos, kv_len=ctx_len,
                                   execs=execs, seq=True))
    ops.append(op.norm(f"{prefix}.ln_cross", "decoder", d, execs=execs, seq=True))
    for m in ("q", "o"):
        ops.append(op.gemm(f"{prefix}.cross.{m}", "decoder", d, d, execs=execs, seq=True))
    ops.append(op.attention_scores(f"{prefix}.cross.scores", "decoder", heads,
                                   head_dim, q_len=new_pos, kv_len=text_len,
                                   execs=execs, seq=True))
    ops.append(op.norm(f"{prefix}.ln_ffn", "decoder", d, execs=execs, seq=True))
    ops.append(op.gemm(f"{prefix}.ffn.up", "decoder", dff, d, execs=execs, seq=True))
    ops.append(op.elementwise(f"{prefix}.ffn.act", "decoder", dff, execs=execs, seq=True))
    ops.append(op.gemm(f"{prefix}.ffn.down", "decoder", d, dff, execs=execs, seq=True))
    return ops


def build(kv_bytes: float = 1.0, utterance_s: float = 20.0,
          config_path: Path = CFG_PATH) -> Workload:
    c = yaml.safe_load(Path(config_path).read_text())
    enc, dec, lt = c["encoder"], c["decoder"], c["local_transformer"]
    ci, inf, text = c["codec_interface"], c["inference"], c["text"]

    d = cfg(dec, "d_model"); heads = cfg(dec, "n_heads"); dff = cfg(dec, "d_ff")
    Ld = cfg(dec, "n_layers")
    de = cfg(enc, "d_model"); Le = cfg(enc, "n_layers"); dffe = cfg(enc, "d_ff")
    heads_e = cfg(enc, "n_heads")
    dl = cfg(lt, "d_model"); Ll = cfg(lt, "n_layers"); dffl = cfg(lt, "d_ff")
    heads_l = cfg(lt, "n_heads")
    n_cb = cfg(ci, "n_codebooks"); cb_size = cfg(ci, "codebook_size")
    fps = cfg(ci, "frame_rate_hz"); stack = cfg(ci, "frame_stacking")
    cfg_factor = cfg(inf, "cfg_compute_factor") if cfg(inf, "cfg_enabled") else 1
    text_len = cfg(text, "typical_prompt_tokens")
    text_vocab = cfg(text, "vocab_size")
    ctx_len = cfg(inf, "typical_context_len") // 2   # average AR context over an utterance
    max_pos = cfg(dec, "max_pos")

    tick_s = stack / fps                             # base decoder period (~93 ms)
    frames_per_tick = stack

    w = Workload(name=c["name"], kind=c["kind"], tick_s=tick_s,
                 meta={"fps": fps, "stack": stack, "cfg_factor": cfg_factor,
                       "d_model": d, "text_len": text_len, "ctx_len_avg": ctx_len,
                       "utterance_s": utterance_s, "kv_bytes": kv_bytes})
    ops = w.ops

    # ---- per-tick decoder stack (x CFG) ----
    ops.append(op.embedding_table("dec.codec_embed", "decoder",
                                  n_cb * cb_size, d, execs=cfg_factor,
                                  lookups=n_cb * stack,
                                  notes="summed multi-codebook embeddings"))
    for i in range(Ld):
        ops += _decoder_layer_ops(f"dec.layer{i:02d}", d, heads, dff,
                                  ctx_len, text_len, execs=cfg_factor,
                                  kv_bytes=kv_bytes)
    ops.append(op.norm("dec.final_ln", "decoder", d, execs=cfg_factor, seq=True))
    # CFG combine: (1+s)*cond - s*uncond on the hidden/logits
    ops.append(op.elementwise("dec.cfg_mix", "decoder", d, execs=1.0, seq=True,
                              macs_per_elem=3.0))

    # persistent decode state: self-attn KV for both CFG passes + cross K/V (static)
    ops.append(op.kv_cache("dec.self_kv", "decoder", Ld * cfg_factor, 2 * d,
                           ctx_len, 1, kv_bytes=kv_bytes,
                           notes="AR self-attention cache (avg ctx), cond+uncond"))
    ops.append(op.kv_cache("dec.cross_kv", "decoder", Ld, 2 * d, text_len, 0,
                           kv_bytes=kv_bytes,
                           notes="static encoder memory, read-only per tick"))

    # ---- local transformer: refines stack*n_cb tokens sequentially per tick ----
    lt_steps = frames_per_tick * n_cb
    ops.append(op.gemm("lt.in_proj", "local_tf", dl, d, execs=1, seq=True))
    for i in range(Ll):
        p = f"lt.layer{i}"
        ops.append(op.norm(f"{p}.ln", "local_tf", dl, execs=lt_steps, seq=True))
        for m in ("q", "k", "v", "o"):
            ops.append(op.gemm(f"{p}.{m}", "local_tf", dl, dl, execs=lt_steps, seq=True))
        ops.append(op.attention_scores(f"{p}.scores", "local_tf", heads_l,
                                       dl // heads_l, q_len=1, kv_len=lt_steps // 2,
                                       execs=lt_steps, seq=True))
        ops.append(op.gemm(f"{p}.ffn.up", "local_tf", dffl, dl, execs=lt_steps, seq=True))
        ops.append(op.gemm(f"{p}.ffn.down", "local_tf", dl, dffl, execs=lt_steps, seq=True))

    # codebook heads + sampling (one head eval per LT step; 8 distinct weight
    # tensors, each evaluated stack times per tick)
    head = op.gemm("heads.codebook", "heads", cb_size, dl, execs=lt_steps,
                   seq=True, sensitive=True,
                   notes="8 distinct heads x stack evals (params x8, execs total)")
    head.weight_params *= n_cb
    ops.append(head)
    ops.append(op.elementwise("heads.sample", "heads", cb_size, execs=lt_steps,
                              op_type="sampling", seq=True, macs_per_elem=2.0))

    # ---- text-encoder prefill, amortized per utterance ----
    prefill_execs = tick_s / utterance_s
    ops.append(op.embedding_table("enc.text_embed", "encoder", text_vocab, de,
                                  execs=prefill_execs, lookups=text_len))
    for i in range(Le):
        p = f"enc.layer{i}"
        ops.append(op.norm(f"{p}.ln1", "encoder", de, execs=prefill_execs * text_len))
        for m in ("q", "k", "v", "o"):
            ops.append(op.gemm(f"{p}.{m}", "encoder", de, de,
                               execs=prefill_execs * text_len))
        ops.append(op.attention_scores(f"{p}.scores", "encoder", heads_e,
                                       de // heads_e, q_len=text_len,
                                       kv_len=text_len, execs=prefill_execs))
        ops.append(op.gemm(f"{p}.ffn.up", "encoder", dffe, de,
                           execs=prefill_execs * text_len))
        ops.append(op.gemm(f"{p}.ffn.down", "encoder", de, dffe,
                           execs=prefill_execs * text_len))
    # learned positional embeddings (enc + dec) - parameters only
    ops.append(op.embedding_table("enc.pos_embed", "encoder", cfg(enc, "max_pos"),
                                  de, execs=0, lookups=0))
    ops.append(op.embedding_table("dec.pos_embed", "decoder", max_pos, d,
                                  execs=0, lookups=0))
    # cross-KV projection of encoder output for all decoder layers (per utterance)
    ops.append(op.gemm("enc.cross_kv_proj", "encoder", 2 * d * Ld, de,
                       execs=prefill_execs * text_len,
                       notes="per-decoder-layer cross K/V projections"))
    return w


if __name__ == "__main__":
    w = build()
    out = Path(__file__).parent
    w.to_json(out / "magpie_decode.json")
    w.to_csv(out / "magpie_decode.csv")
    for k, v in w.summary().items():
        print(f"{k:35s} {v:,.3f}" if isinstance(v, float) else f"{k:35s} {v}")
