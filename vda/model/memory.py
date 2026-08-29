"""SRAM (weight residency) and LPDDR (per-stream state) models."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SramConfig:
    capacity_mb: float
    banking_utilization: float = 0.90   # achievable macro fill
    ecc_frac: float = 0.08
    scratch_frac: float = 0.06          # activation scratch / microbatch staging
    metadata_frac: float = 0.02         # scales, zero points, row sums, schedules
    double_buffer_mb: float = 8.0


class SramModel:
    def __init__(self, cfg: SramConfig):
        self.cfg = cfg

    def required_mb(self, weight_bytes: float) -> float:
        """Card/die SRAM needed to host `weight_bytes` of model weights."""
        c = self.cfg
        mb = weight_bytes / 1e6
        mb *= (1 + c.ecc_frac + c.metadata_frac)
        mb /= c.banking_utilization
        mb *= (1 + c.scratch_frac)
        return mb + c.double_buffer_mb

    def usable_weight_bytes(self) -> float:
        c = self.cfg
        mb = (self.cfg.capacity_mb - c.double_buffer_mb)
        mb /= (1 + c.scratch_frac)
        mb *= c.banking_utilization
        mb /= (1 + c.ecc_frac + c.metadata_frac)
        return max(mb, 0.0) * 1e6

    def fits(self, weight_bytes: float) -> bool:
        return weight_bytes <= self.usable_weight_bytes()


@dataclass
class LpddrConfig:
    width_bits: int = 128
    data_rate_mtps: float = 8533.0
    efficiency: float = 0.75            # sustainable / theoretical
    capacity_gb: float = 32.0
    energy_pj_per_bit: float = 6.0

    @property
    def theoretical_gbs(self) -> float:
        return self.width_bits * self.data_rate_mtps * 1e6 / 8 / 1e9

    @property
    def sustainable_gbs(self) -> float:
        return self.theoretical_gbs * self.efficiency

    @property
    def n_x64_groups(self) -> float:
        return self.width_bits / 64.0


class LpddrModel:
    """Sustainable-bandwidth model. `efficiency` folds together transaction
    efficiency, bank conflicts and read/write turnaround for a streaming,
    large-burst access pattern (state blocks are 10s-100s of KB, sequential).
    A finer DRAM sim is future work; sensitivity is swept instead."""

    def __init__(self, cfg: LpddrConfig):
        self.cfg = cfg

    def max_streams_bw(self, state_bytes_per_s_per_stream: float) -> float:
        if state_bytes_per_s_per_stream <= 0:
            return float("inf")
        return self.cfg.sustainable_gbs * 1e9 / state_bytes_per_s_per_stream

    def max_streams_capacity(self, state_bytes_per_stream: float,
                             reserve_frac: float = 0.10) -> float:
        if state_bytes_per_stream <= 0:
            return float("inf")
        usable = self.cfg.capacity_gb * 1e9 * (1 - reserve_frac)
        return usable / state_bytes_per_stream

    def power_w(self, achieved_gbs: float) -> float:
        return achieved_gbs * 1e9 * 8 * self.cfg.energy_pj_per_bit * 1e-12
