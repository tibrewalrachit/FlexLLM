"""Card-level architecture model: composes dies, tiles, SRAM, LPDDR, NoC,
energy and area into the M1 bottleneck solver:

    streams_max = min(compute, state_bw, state_capacity, sram_fit,
                      scheduler_deadline, noc)

Nothing is reported without its binding constraint and the runner-up.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from model.memory import SramConfig, SramModel, LpddrConfig, LpddrModel
from model.tile import TileConfig, TileGroup
from model.noc import NocConfig, NocModel
from model.energy import TechEnergy, stream_tick_energy_j, card_static_w
from model.area import TechArea, die_area_mm2
from model.workload import Workload, cfg

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@dataclass
class StreamDemand:
    """Per-stream, per-second resource demand (workload-agnostic form).
    Composite streams (Magpie + NanoCodec) sum their demands."""
    name: str
    gemm_macs_per_s: float
    conv_macs_per_s: float
    seq_macs_per_s: float
    state_bytes_per_s: float
    state_capacity_bytes: float
    activation_bytes_per_s: float
    weight_bytes: float                 # model instance footprint (shared, not per stream)
    tick_s: float                       # scheduling period (dominant)
    batchable_macs_per_tick: float      # GEMM work that microbatching amortizes
    workloads: list = field(default_factory=list)

    @classmethod
    def from_workload(cls, w: Workload, weight_precision="int4",
                      sensitive_precision="int8") -> "StreamDemand":
        return cls(
            name=w.name,
            gemm_macs_per_s=w.macs_per_tick("t_gemm") / w.tick_s,
            conv_macs_per_s=w.macs_per_tick("t_conv") / w.tick_s,
            seq_macs_per_s=w.macs_per_tick("t_seq") / w.tick_s,
            state_bytes_per_s=w.state_bw_bytes_per_s_per_stream(),
            state_capacity_bytes=w.state_bytes_per_stream(),
            activation_bytes_per_s=w.activation_bytes_per_tick() / w.tick_s,
            weight_bytes=w.weight_bytes(weight_precision, sensitive_precision),
            tick_s=w.tick_s,
            batchable_macs_per_tick=w.macs_per_tick("t_gemm"),
            workloads=[w])

    def __add__(self, other: "StreamDemand") -> "StreamDemand":
        return StreamDemand(
            name=f"{self.name}+{other.name}",
            gemm_macs_per_s=self.gemm_macs_per_s + other.gemm_macs_per_s,
            conv_macs_per_s=self.conv_macs_per_s + other.conv_macs_per_s,
            seq_macs_per_s=self.seq_macs_per_s + other.seq_macs_per_s,
            state_bytes_per_s=self.state_bytes_per_s + other.state_bytes_per_s,
            state_capacity_bytes=self.state_capacity_bytes + other.state_capacity_bytes,
            activation_bytes_per_s=self.activation_bytes_per_s + other.activation_bytes_per_s,
            weight_bytes=self.weight_bytes + other.weight_bytes,
            tick_s=min(self.tick_s, other.tick_s),
            batchable_macs_per_tick=self.batchable_macs_per_tick,
            workloads=self.workloads + other.workloads)


class Die:
    def __init__(self, die_cfg: dict):
        so = die_cfg["sram_overheads"]
        self.sram = SramModel(SramConfig(
            capacity_mb=die_cfg["sram_mb"],
            banking_utilization=so["banking_utilization"],
            ecc_frac=so["ecc_frac"], scratch_frac=so["scratch_frac"],
            metadata_frac=so["metadata_frac"],
            double_buffer_mb=so["double_buffer_mb"]))
        self.tiles = {fam: TileGroup(TileConfig(**t), fam)
                      for fam, t in die_cfg["tiles"].items()}
        n = die_cfg["noc"]
        self.noc = NocModel(NocConfig(mesh=tuple(n["mesh"]),
                                      link_bytes_per_cycle=n["link_bytes_per_cycle"],
                                      clock_ghz=n["clock_ghz"],
                                      avg_hops=n["avg_hops"]))
        self.cfg = die_cfg


class CardModel:
    def __init__(self, arch: dict, tech: dict):
        self.arch = arch
        self.tech = tech
        self.energy = TechEnergy.from_yaml(tech)
        self.area = TechArea.from_yaml(tech)
        self.n_dies = arch["card"]["n_dies"]
        self.dies = [Die(arch["die"]) for _ in range(self.n_dies)]
        lp = arch["card"]["lpddr"]
        self.lpddr = LpddrModel(LpddrConfig(
            width_bits=lp["width_bits"], data_rate_mtps=lp["data_rate_mtps"],
            efficiency=lp["efficiency"], capacity_gb=lp["capacity_gb"],
            energy_pj_per_bit=self.energy.lpddr5x_pj_per_bit))

    # -------------------------------------------------- per-die stream limits
    def die_limits(self, die: Die, demand: StreamDemand, microbatch: int,
                   deadline_frac: float = 1.0, lpddr_gbs_share: float | None = None
                   ) -> dict:
        limits = {}
        # compute, per tile family
        for fam, need in (("t_gemm", demand.gemm_macs_per_s),
                          ("t_conv", demand.conv_macs_per_s),
                          ("t_seq", demand.seq_macs_per_s)):
            if need > 0 and fam in die.tiles:
                limits[f"compute_{fam}"] = \
                    die.tiles[fam].effective_macs_per_s(microbatch) / need
        # SRAM weight fit (per die): binary
        need_sram = demand.weight_bytes
        limits["sram_weight_fit"] = float("inf") if die.sram.fits(need_sram) else 0.0
        # LPDDR (share allocated to this die's workload)
        share = (lpddr_gbs_share if lpddr_gbs_share is not None
                 else self.lpddr.cfg.sustainable_gbs / self.n_dies)
        if demand.state_bytes_per_s > 0:
            limits["lpddr_bw"] = share * 1e9 / demand.state_bytes_per_s
        cap_share = self.lpddr.cfg.capacity_gb * 1e9 * 0.9 / self.n_dies
        if demand.state_capacity_bytes > 0:
            limits["lpddr_capacity"] = cap_share / demand.state_capacity_bytes
        # NoC: activation + state traffic through the mesh
        traffic = demand.activation_bytes_per_s + demand.state_bytes_per_s
        limits["noc"] = die.noc.max_streams(traffic)
        # scheduler deadline (analytic; the DES cross-checks percentiles).
        # Occupancy: arrival rate S/T frames/s, each microbatch serves B frames
        # in serve(B)  =>  S_max = B * T / serve(B).
        # Latency feasibility: serve(B) itself must fit inside the deadline
        # (otherwise even an empty queue misses); the batch-fill wait B*T/S
        # only shrinks as S grows, so it never caps S from above.
        T = demand.tick_s
        gemm = die.tiles.get("t_gemm")
        if gemm is not None and demand.batchable_macs_per_tick > 0:
            serve = (demand.batchable_macs_per_tick * microbatch
                     / gemm.effective_macs_per_s(microbatch))
            if serve >= deadline_frac * T:
                limits["scheduler_deadline"] = 0.0
            else:
                limits["scheduler_deadline"] = microbatch * T / serve
        return limits

    # -------------------------------------------------- card-level analysis
    def analyze(self, demand: StreamDemand, microbatch: int, n_dies_used: int,
                deadline_frac: float = 1.0,
                lpddr_gbs_share: float | None = None) -> dict:
        die = self.dies[0]
        share = (lpddr_gbs_share if lpddr_gbs_share is not None
                 else self.lpddr.cfg.sustainable_gbs * n_dies_used / self.n_dies)
        lim1 = self.die_limits(die, demand, microbatch, deadline_frac,
                               lpddr_gbs_share=share / n_dies_used)
        # scale per-die limits by dies used (weights replicated per die)
        scaled = {}
        for k, v in lim1.items():
            if k == "sram_weight_fit":
                scaled[k] = v
            else:
                scaled[k] = v * n_dies_used
        streams = min(scaled.values())
        ranked = sorted(scaled.items(), key=lambda kv: kv[1])
        binding = ranked[0]
        runner = ranked[1] if len(ranked) > 1 else (None, float("inf"))
        return {"streams_max": streams, "limits": scaled,
                "binding": binding[0], "binding_value": binding[1],
                "next_constraint": runner[0], "next_value": runner[1],
                "microbatch": microbatch, "n_dies_used": n_dies_used}

    def best_microbatch(self, demand: StreamDemand, n_dies_used: int,
                        batches=(8, 16, 32, 64, 128, 256),
                        deadline_frac: float = 1.0,
                        lpddr_gbs_share: float | None = None) -> dict:
        best = None
        for b in batches:
            r = self.analyze(demand, b, n_dies_used, deadline_frac,
                             lpddr_gbs_share)
            if best is None or r["streams_max"] > best["streams_max"]:
                best = r
        return best

    # -------------------------------------------------- operating point
    def operating_point(self, demand: StreamDemand, streams: float,
                        microbatch: int, n_dies_used: int) -> dict:
        die = self.dies[0]
        per_die_streams = streams / n_dies_used
        util = {}
        for fam, need in (("t_gemm", demand.gemm_macs_per_s),
                          ("t_conv", demand.conv_macs_per_s),
                          ("t_seq", demand.seq_macs_per_s)):
            if fam in die.tiles:
                peak = die.tiles[fam].peak_macs_per_s()
                util[fam] = per_die_streams * need / peak if peak else 0.0
        lpddr_gbs = streams * demand.state_bytes_per_s / 1e9
        util["lpddr"] = lpddr_gbs / self.lpddr.cfg.sustainable_gbs
        traffic = (demand.activation_bytes_per_s + demand.state_bytes_per_s)
        util["noc"] = (per_die_streams * traffic
                       / (die.noc.aggregate_bytes_per_s() / die.noc.cfg.avg_hops * 0.7))

        # energy: sum tick energies across the demand's member workloads
        e_stream_per_s = 0.0
        breakdown = {}
        for w in demand.workloads:
            wb = w.weight_bytes("int4", "int8")
            e = stream_tick_energy_j(w, self.energy, microbatch, wb,
                                     die.noc.cfg.avg_hops)
            for k, v in e.items():
                if k != "total":
                    breakdown[k] = breakdown.get(k, 0.0) + v / w.tick_s
            e_stream_per_s += e["total"] / w.tick_s
        dyn_w = streams * e_stream_per_s

        a = self.die_areas()
        static = card_static_w(self.energy,
                               total_sram_mb=self.n_dies * die.sram.cfg.capacity_mb,
                               logic_mm2=self.n_dies * a["logic_total"],
                               n_x64_groups=self.lpddr.cfg.n_x64_groups)
        return {"utilization": util, "dynamic_w": dyn_w,
                "dynamic_breakdown_w": {k: v * streams for k, v in breakdown.items()},
                "static_w": static["total"], "static_breakdown_w": static,
                "total_w": dyn_w + static["total"],
                "lpddr_gbs": lpddr_gbs}

    def die_areas(self) -> dict:
        die = self.dies[0]
        return die_area_mm2(
            self.area, die.sram.cfg.capacity_mb,
            {f: t.cfg for f, t in die.tiles.items()},
            die.noc.cfg.mesh,
            n_d2d_links=max(self.n_dies - 1, 1),
            has_phy_frac=1.0 / self.n_dies,
            lpddr_x64_groups=self.lpddr.cfg.n_x64_groups,
            has_pcie=True)

    def card_area_mm2(self) -> float:
        return self.n_dies * self.die_areas()["total"]


def load_arch(name: str = "baseline_2die") -> tuple[dict, dict]:
    arch = yaml.safe_load((CONFIG_DIR / "architectures" / f"{name}.yaml").read_text())
    tech = yaml.safe_load((CONFIG_DIR / "technology" / f"{arch['technology']}.yaml").read_text())
    return arch, tech
