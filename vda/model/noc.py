"""First-order mesh NoC model (FlooNoC-inspired).

Traffic per tick = activation bytes moved between pipeline stages + state
injection/ejection (LPDDR <-> tiles). With a static spatial schedule, traffic
is spread over the tick; congestion is approximated by an average-hops x
bisection-capacity check. This is deliberately first-order: the M1 question is
whether the NoC is ever within an order of magnitude of being the bottleneck.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class NocConfig:
    mesh: tuple = (4, 4)
    link_bytes_per_cycle: int = 64
    clock_ghz: float = 1.0
    avg_hops: float = 3.0
    energy_pj_per_byte_hop: float = 0.10


class NocModel:
    def __init__(self, cfg: NocConfig):
        self.cfg = cfg

    @property
    def n_links(self) -> int:
        x, y = self.cfg.mesh
        return 2 * (x * (y - 1) + y * (x - 1))   # bidirectional mesh links

    def aggregate_bytes_per_s(self) -> float:
        return (self.n_links * self.cfg.link_bytes_per_cycle
                * self.cfg.clock_ghz * 1e9)

    def max_streams(self, traffic_bytes_per_s_per_stream: float) -> float:
        if traffic_bytes_per_s_per_stream <= 0:
            return float("inf")
        # effective capacity = link capacity / average path length, 70% routable
        cap = self.aggregate_bytes_per_s() / self.cfg.avg_hops * 0.70
        return cap / traffic_bytes_per_s_per_stream

    def energy_j_per_byte(self) -> float:
        return self.cfg.avg_hops * self.cfg.energy_pj_per_byte_hop * 1e-12
