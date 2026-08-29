"""Compute-tile families: T-GEMM, T-CONV, T-SEQ.

Utilization model: a tile is an array with `rows` result lanes; a microbatch of
B streams fills min(B, rows)/rows of the array on GEMV-shaped work (weights
streamed once per microbatch). mapping_eff covers pipeline fill, edge tiles and
scheduling gaps. CONV work is inherently batched along time within one stream,
so its utilization uses the mapping efficiency directly.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TileConfig:
    count: int
    macs: int              # MACs per cycle per tile
    clock_ghz: float
    rows: int = 32         # result lanes filled by the microbatch dimension
    mapping_eff: float = 0.85


class TileGroup:
    def __init__(self, cfg: TileConfig, family: str):
        self.cfg = cfg
        self.family = family

    def peak_macs_per_s(self) -> float:
        return self.cfg.count * self.cfg.macs * self.cfg.clock_ghz * 1e9

    def utilization(self, microbatch: int) -> float:
        c = self.cfg
        if self.family == "t_conv":
            return c.mapping_eff
        if self.family == "t_seq":
            return c.mapping_eff  # scalar/sequence engines: modeled efficiency
        batch_fill = min(1.0, microbatch / c.rows)
        return batch_fill * c.mapping_eff

    def effective_macs_per_s(self, microbatch: int) -> float:
        return self.peak_macs_per_s() * self.utilization(microbatch)
