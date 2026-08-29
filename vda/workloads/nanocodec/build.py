"""NanoCodec 22.05kHz/21.5fps CAUSAL DECODER-ONLY Workload.

Tick = one codec frame (1/21.5 s -> 1025.6 audio samples). Encoder and
discriminators are deliberately excluded (training / not on the TTS path).

The modeled graph must reproduce the paper's 31.6M decoder parameters
(arXiv 2508.05835) - enforced by tests/test_hand_calcs.py.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from model.workload import Workload, cfg
from extraction import op_profiler as op

CFG_PATH = Path(__file__).resolve().parents[2] / "configs" / "workloads" / "nanocodec.yaml"


def build(config_path: Path = CFG_PATH) -> Workload:
    c = yaml.safe_load(Path(config_path).read_text())
    dec, fsq = c["decoder"], c["fsq"]

    sr = cfg(c, "sample_rate_hz"); fps = cfg(c, "frame_rate_hz")
    ch0 = cfg(dec, "initial_channels")
    rates = cfg(dec, "upsample_rates")
    kf = cfg(dec, "upsample_kernel_factor")
    mrf_k = cfg(dec, "mrf_kernels")
    mrf_layers = cfg(dec, "mrf_layers_per_branch")
    mrf_convs = cfg(dec, "mrf_convs_per_layer")
    pre_k = cfg(dec, "pre_conv_kernel"); post_k = cfg(dec, "post_conv_kernel")
    emb = cfg(fsq, "embedding_dim")

    tick_s = 1.0 / fps
    # internal consistency: total upsampling = prod(rates); the true frame rate
    # is sr/prod(rates) = 21.53 Hz for [8,8,4,2,2] at 22050 Hz
    samples_per_frame = 1
    for r in rates:
        samples_per_frame *= r

    w = Workload(name=c["name"], kind=c["kind"], tick_s=tick_s,
                 meta={"sample_rate": sr, "fps": fps,
                       "samples_per_frame": samples_per_frame,
                       "upsample_rates": rates, "initial_channels": ch0})
    ops = w.ops

    # FSQ dequant: codebook indices -> embedding vectors (gather, no MACs)
    ops.append(op.elementwise("fsq.dequant", "codec", emb, op_type="embedding",
                              macs_per_elem=0.0, notes="FSQ index -> levels"))

    # pre-conv: emb -> ch0 at frame rate (1 output sample/frame)
    ops.append(op.conv1d("dec.pre_conv", "codec", ch0, emb, pre_k, out_len=1))

    ch = ch0
    out_len = 1.0
    for s, r in enumerate(rates):
        c_in, c_out = ch, ch // 2
        out_len *= r
        ops.append(op.convtranspose1d(f"dec.up{s}.convt", "codec", c_out, c_in,
                                      kf * r, out_len=out_len, stride=r))
        # MRF: parallel kernel branches, each mrf_layers dilated layers of
        # mrf_convs convs (HiFi-GAN ResBlock1: dilated + undilated pair).
        # Each of the layers*convs positions has its OWN weight tensor.
        for k in mrf_k:
            mrf = op.conv1d(
                f"dec.up{s}.mrf_k{k}", "codec", c_out, c_out, k,
                out_len=out_len * mrf_layers * mrf_convs,
                notes=f"{mrf_layers} layers x {mrf_convs} convs, dilations 1/3/5")
            mrf.weight_params *= mrf_layers * mrf_convs
            ops.append(mrf)
        # Snake activations (x + sin^2(ax)/a): count as vector work
        ops.append(op.elementwise(f"dec.up{s}.snake", "codec",
                                  c_out * out_len * mrf_layers, macs_per_elem=4.0))
        ch = c_out

    ops.append(op.conv1d("dec.post_conv", "codec", 1, ch, post_k,
                         out_len=samples_per_frame))
    ops.append(op.elementwise("dec.tanh", "codec", samples_per_frame,
                              macs_per_elem=2.0))
    # causal conv state: per conv, (k-1)*dilation history at its rate.
    # Aggregate: dominated by the last stages; computed exactly:
    state = 0.0
    out_len = 1.0
    ch = ch0
    state += (pre_k - 1) * emb
    for s, r in enumerate(rates):
        c_out = ch // 2
        out_len *= r
        for k in mrf_k:
            for dil in cfg(dec, "mrf_dilations"):
                state += (k - 1) * dil * c_out * mrf_convs
        ch = c_out
    state += (post_k - 1) * ch
    ops.append(op.kv_cache("dec.conv_state", "codec", 1, 1, state, state,
                           kv_bytes=1.0,
                           notes="causal conv histories (kept on-die if resident)"))
    return w


def profile_report(w: Workload, out_dir: Path):
    """nanocodec_profile.csv/md: layer breakdown + op-class shares."""
    import csv as _csv
    rows = []
    total_macs = w.macs_per_tick()
    for o in w.ops:
        rows.append({
            "name": o.name, "op_type": o.op_type,
            "params": o.weight_params,
            "macs_per_frame": o.macs_per_tick,
            "gmacs_per_audio_s": o.macs_per_tick / w.tick_s / 1e9,
            "share_pct": 100.0 * o.macs_per_tick / total_macs,
        })
    with open(out_dir / "nanocodec_profile.csv", "w", newline="") as f:
        wr = _csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader(); wr.writerows(rows)

    by_class = {}
    for o in w.ops:
        key = {"convtranspose1d": "transposed_conv",
               "conv1d": "dilated_residual_conv",
               "elementwise": "nonlinearity",
               "embedding": "dequant/state"}.get(o.op_type, o.op_type)
        by_class[key] = by_class.get(key, 0.0) + o.macs_per_tick
    s = w.summary()
    md = ["# NanoCodec 21.5 fps decoder profile (modeled)\n",
          f"- decoder params (modeled): **{s['params_total']/1e6:.1f} M** "
          f"(paper: 31.6 M)",
          f"- MACs per output audio second: **{s['gmacs_per_s_per_stream']:.1f} GMAC/s** "
          f"per real-time stream",
          f"- activation traffic: {w.activation_bytes_per_tick()/1e6:.2f} MB/frame "
          f"({w.activation_bytes_per_tick()/w.tick_s/1e9:.2f} GB/s per stream, "
          "int8, kept on-die)",
          f"- causal conv state: {s['state_bytes_per_stream']/1e3:.1f} KB/stream\n",
          "## Compute by operator class (share of MACs)\n"]
    for k, v in sorted(by_class.items(), key=lambda kv: -kv[1]):
        md.append(f"- {k}: {100*v/total_macs:.1f}%  ({v/w.tick_s/1e9:.2f} GMAC/s)")
    md.append("\n## Per-layer breakdown: see nanocodec_profile.csv")
    (out_dir / "nanocodec_profile.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    w = build()
    out = Path(__file__).parent
    w.to_json(out / "nanocodec_decoder.json")
    w.to_csv(out / "nanocodec_decoder.csv")
    profile_report(w, out)
    for k, v in w.summary().items():
        print(f"{k:35s} {v:,.3f}" if isinstance(v, float) else f"{k:35s} {v}")
