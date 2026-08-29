"""Energy model: per-stream per-tick dynamic energy + card static power.

Central microbatching effect: SRAM weight reads are amortized across the
microbatch (each weight byte is read once per microbatch, serving B streams).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TechEnergy:
    sram_read_pj_per_byte: float
    sram_write_pj_per_byte: float
    mac_int4_pj: float
    mac_int8_pj: float
    datapath_overhead_factor: float
    vector_op_pj: float
    noc_pj_per_byte_hop: float
    lpddr5x_pj_per_bit: float
    d2d_pj_per_bit: float
    sram_leak_mw_per_mb: float
    logic_leak_mw_per_mm2: float
    lpddr_phy_ctrl_mw_per_x64: float
    pcie_mw: float
    misc_control_mw: float

    @classmethod
    def from_yaml(cls, tech: dict) -> "TechEnergy":
        from model.workload import cfg
        e, l, s = tech["energy"], tech["leakage"], tech["static_power"]
        return cls(
            sram_read_pj_per_byte=cfg(e, "sram_read_pj_per_byte"),
            sram_write_pj_per_byte=cfg(e, "sram_write_pj_per_byte"),
            mac_int4_pj=cfg(e, "mac_int4_pj"),
            datapath_overhead_factor=cfg(e, "datapath_overhead_factor"),
            mac_int8_pj=cfg(e, "mac_int8_pj"),
            vector_op_pj=cfg(e, "vector_op_pj"),
            noc_pj_per_byte_hop=cfg(e, "noc_pj_per_byte_hop"),
            lpddr5x_pj_per_bit=cfg(e, "lpddr5x_pj_per_bit"),
            d2d_pj_per_bit=cfg(e, "d2d_pj_per_bit"),
            sram_leak_mw_per_mb=cfg(l, "sram_mw_per_mb"),
            logic_leak_mw_per_mm2=cfg(l, "logic_mw_per_mm2"),
            lpddr_phy_ctrl_mw_per_x64=cfg(s, "lpddr_phy_ctrl_mw_per_x64"),
            pcie_mw=cfg(s, "pcie_mw"),
            misc_control_mw=cfg(s, "misc_control_mw"),
        )


def stream_tick_energy_j(workload, tech: TechEnergy, microbatch: int,
                         weight_bytes: float, avg_hops: float,
                         weight_precision_int4: bool = True) -> dict:
    """Dynamic energy per stream per tick, split by component."""
    macs = workload.macs_per_tick()
    mac_pj = tech.mac_int4_pj if weight_precision_int4 else tech.mac_int8_pj
    e_mac = macs * mac_pj * tech.datapath_overhead_factor * 1e-12

    # weights: read once per microbatch launch, amortized over B streams
    e_wread = (weight_bytes / max(microbatch, 1)) * tech.sram_read_pj_per_byte * 1e-12

    act = workload.activation_bytes_per_tick()
    e_act = act * (tech.sram_read_pj_per_byte + tech.sram_write_pj_per_byte) * 1e-12
    e_noc = act * avg_hops * tech.noc_pj_per_byte_hop * 1e-12

    rd, wr = workload.state_rw_bytes_per_tick()
    e_state = (rd + wr) * 8 * tech.lpddr5x_pj_per_bit * 1e-12

    return {"mac": e_mac, "sram_weight_read": e_wread, "sram_activation": e_act,
            "noc": e_noc, "lpddr_state": e_state,
            "total": e_mac + e_wread + e_act + e_noc + e_state}


def card_static_w(tech: TechEnergy, total_sram_mb: float, logic_mm2: float,
                  n_x64_groups: float) -> dict:
    leak_sram = tech.sram_leak_mw_per_mb * total_sram_mb / 1e3
    leak_logic = tech.logic_leak_mw_per_mm2 * logic_mm2 / 1e3
    phy = tech.lpddr_phy_ctrl_mw_per_x64 * n_x64_groups / 1e3
    pcie = tech.pcie_mw / 1e3
    misc = tech.misc_control_mw / 1e3
    return {"sram_leakage": leak_sram, "logic_leakage": leak_logic,
            "lpddr_phy": phy, "pcie": pcie, "misc": misc,
            "total": leak_sram + leak_logic + phy + pcie + misc}
