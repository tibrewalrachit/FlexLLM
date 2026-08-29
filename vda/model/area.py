"""First-order die/card area model. SRAM density is an independent technology
parameter (SRAM does not scale like logic across nodes)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TechArea:
    sram_mb_per_mm2: float
    int4_mac_um2: float
    int8_mac_um2: float
    noc_router_mm2: float
    riscv_seq_mm2: float
    lpddr_phy_ctrl_mm2_per_x64: float
    pcie_mm2: float
    d2d_mm2_per_link: float
    misc_overhead_frac: float

    @classmethod
    def from_yaml(cls, tech: dict) -> "TechArea":
        from model.workload import cfg
        a = tech["area"]
        return cls(
            sram_mb_per_mm2=cfg(a, "sram_mb_per_mm2"),
            int4_mac_um2=cfg(a, "int4_mac_um2"),
            int8_mac_um2=cfg(a, "int8_mac_um2"),
            noc_router_mm2=cfg(a, "noc_router_mm2"),
            riscv_seq_mm2=cfg(a, "riscv_seq_mm2"),
            pcie_mm2=cfg(a, "pcie_mm2"),
            lpddr_phy_ctrl_mm2_per_x64=cfg(a, "lpddr_phy_ctrl_mm2_per_x64"),
            d2d_mm2_per_link=cfg(a, "d2d_mm2_per_link"),
            misc_overhead_frac=cfg(a, "misc_overhead_frac"),
        )


def die_area_mm2(tech: TechArea, sram_mb: float, tiles: dict, mesh: tuple,
                 n_d2d_links: int = 1, has_phy_frac: float = 0.5,
                 lpddr_x64_groups: float = 2.0, has_pcie: bool = False) -> dict:
    a_sram = sram_mb / tech.sram_mb_per_mm2
    a_mac = 0.0
    n_seq = 0
    for fam, t in tiles.items():
        per_mac = tech.int4_mac_um2 if fam != "t_seq" else tech.int8_mac_um2
        a_mac += t.count * t.macs * per_mac * 1e-6
        if fam == "t_seq":
            n_seq = t.count
    a_seq = n_seq * tech.riscv_seq_mm2
    a_noc = mesh[0] * mesh[1] * tech.noc_router_mm2
    a_phy = has_phy_frac * lpddr_x64_groups * tech.lpddr_phy_ctrl_mm2_per_x64
    a_d2d = n_d2d_links * tech.d2d_mm2_per_link
    a_pcie = tech.pcie_mm2 if has_pcie else 0.0
    subtotal = a_sram + a_mac + a_seq + a_noc + a_phy + a_d2d + a_pcie
    total = subtotal * (1 + tech.misc_overhead_frac)
    return {"sram": a_sram, "mac_arrays": a_mac, "seq_cores": a_seq,
            "noc": a_noc, "lpddr_phy": a_phy, "d2d": a_d2d, "pcie": a_pcie,
            "overhead": total - subtotal, "total": total,
            "logic_total": total - a_sram}
