# NanoCodec 21.5 fps decoder profile (modeled)

- decoder params (modeled): **30.3 M** (paper: 31.6 M)
- MACs per output audio second: **19.6 GMAC/s** per real-time stream
- activation traffic: 4.41 MB/frame (0.09 GB/s per stream, int8, kept on-die)
- causal conv state: 181.1 KB/stream

## Compute by operator class (share of MACs)

- dilated_residual_conv: 95.6%  (18.79 GMAC/s)
- transposed_conv: 4.2%  (0.83 GMAC/s)
- nonlinearity: 0.1%  (0.03 GMAC/s)
- dequant/state: 0.0%  (0.00 GMAC/s)

## Per-layer breakdown: see nanocodec_profile.csv
