"""Common Workload/Operator intermediate representation.

Every workload (Nemotron, Parakeet, Magpie, NanoCodec decoder) is expressed as a
list of Operators with per-tick execution counts, so the architecture model never
touches model-specific code. A "tick" is the workload's natural real-time period
(ASR chunk, TTS base-decoder step, codec frame).
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

BYTES_PER_VALUE = {
    "int4": 0.5,
    "int8": 1.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp32": 4.0,
    "int32": 4.0,
}

# op_type -> which tile family executes it
TILE_FAMILY = {
    "gemm": "t_gemm",
    "attention_qk": "t_gemm",
    "attention_av": "t_gemm",
    "conv1d": "t_conv",
    "dwconv1d": "t_conv",
    "convtranspose1d": "t_conv",
    "conv2d": "t_conv",
    "lstm_gates": "t_gemm",     # 4-gate projection is a GEMM
    "lstm_elem": "t_seq",
    "elementwise": "t_seq",
    "norm": "t_seq",
    "softmax": "t_seq",
    "sampling": "t_seq",
    "embedding": "t_seq",       # gather; bandwidth not MACs
}


@dataclass
class Operator:
    name: str
    op_type: str
    component: str = ""                 # e.g. "encoder", "pred_net", "codec"
    weight_shape: tuple = ()            # logical (out, in[, k...])
    weight_params: int = 0              # parameter count (weights + bias)
    macs_per_exec: float = 0.0          # multiply-accumulates per execution
    activation_bytes_per_exec: float = 0.0   # intermediate activation traffic (int8)
    executions_per_tick: float = 1.0
    weight_precision: str = "int4"
    activation_precision: str = "int8"
    accum_precision: str = "int32"
    # per-stream persistent state (KV cache, conv history, LSTM h/c)
    state_bytes: float = 0.0            # persistent capacity per stream
    state_read_bytes_per_tick: float = 0.0
    state_write_bytes_per_tick: float = 0.0
    sequential: bool = False            # on the strictly serial critical path
    batchable: bool = True              # can be microbatched across streams
    precision_sensitive: bool = False   # keep at >= int8 weights
    notes: str = ""

    @property
    def tile_family(self) -> str:
        return TILE_FAMILY.get(self.op_type, "t_seq")

    def weight_bytes(self, precision: str | None = None) -> float:
        p = precision or self.weight_precision
        return self.weight_params * BYTES_PER_VALUE[p]

    @property
    def macs_per_tick(self) -> float:
        return self.macs_per_exec * self.executions_per_tick


@dataclass
class Workload:
    name: str
    kind: str
    tick_s: float                        # real-time period of one tick
    ops: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    # ---------------- aggregates ----------------
    def total_params(self) -> float:
        return sum(o.weight_params for o in self.ops)

    def weight_bytes(self, default_precision: str = "int4",
                     sensitive_precision: str = "int8") -> float:
        total = 0.0
        for o in self.ops:
            p = sensitive_precision if o.precision_sensitive else default_precision
            # ops that declare an explicit high precision keep it
            if BYTES_PER_VALUE[o.weight_precision] > BYTES_PER_VALUE[p]:
                p = o.weight_precision
            total += o.weight_bytes(p)
        return total

    def macs_per_tick(self, family: str | None = None) -> float:
        return sum(o.macs_per_tick for o in self.ops
                   if family is None or o.tile_family == family)

    def macs_per_second_per_stream(self, family: str | None = None) -> float:
        return self.macs_per_tick(family) / self.tick_s

    def state_bytes_per_stream(self) -> float:
        return sum(o.state_bytes for o in self.ops)

    def state_rw_bytes_per_tick(self) -> tuple[float, float]:
        rd = sum(o.state_read_bytes_per_tick for o in self.ops)
        wr = sum(o.state_write_bytes_per_tick for o in self.ops)
        return rd, wr

    def state_bw_bytes_per_s_per_stream(self) -> float:
        rd, wr = self.state_rw_bytes_per_tick()
        return (rd + wr) / self.tick_s

    def activation_bytes_per_tick(self) -> float:
        return sum(o.activation_bytes_per_exec * o.executions_per_tick for o in self.ops)

    def sequential_ops(self) -> list:
        return [o for o in self.ops if o.sequential]

    # ---------------- serialization ----------------
    def to_json(self, path: str | Path):
        payload = {
            "name": self.name, "kind": self.kind, "tick_s": self.tick_s,
            "meta": self.meta,
            "summary": self.summary(),
            "ops": [asdict(o) for o in self.ops],
        }
        Path(path).write_text(json.dumps(payload, indent=1, default=str))

    def to_csv(self, path: str | Path):
        cols = ["name", "op_type", "component", "tile_family", "weight_params",
                "macs_per_exec", "executions_per_tick", "macs_per_tick",
                "weight_precision", "state_bytes",
                "state_read_bytes_per_tick", "state_write_bytes_per_tick",
                "activation_bytes_per_exec", "sequential", "batchable",
                "precision_sensitive"]
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for o in self.ops:
                w.writerow([o.name, o.op_type, o.component, o.tile_family,
                            o.weight_params, o.macs_per_exec,
                            o.executions_per_tick, o.macs_per_tick,
                            o.weight_precision, o.state_bytes,
                            o.state_read_bytes_per_tick,
                            o.state_write_bytes_per_tick,
                            o.activation_bytes_per_exec, o.sequential,
                            o.batchable, o.precision_sensitive])

    def summary(self) -> dict:
        rd, wr = self.state_rw_bytes_per_tick()
        return {
            "params_total": self.total_params(),
            "weight_bytes_w4_sensitive8": self.weight_bytes("int4", "int8"),
            "weight_bytes_w8": self.weight_bytes("int8", "int8"),
            "macs_per_tick_total": self.macs_per_tick(),
            "macs_per_tick_t_gemm": self.macs_per_tick("t_gemm"),
            "macs_per_tick_t_conv": self.macs_per_tick("t_conv"),
            "macs_per_tick_t_seq": self.macs_per_tick("t_seq"),
            "gmacs_per_s_per_stream": self.macs_per_second_per_stream() / 1e9,
            "state_bytes_per_stream": self.state_bytes_per_stream(),
            "state_read_bytes_per_tick": rd,
            "state_write_bytes_per_tick": wr,
            "state_mbps_per_stream": self.state_bw_bytes_per_s_per_stream() / 1e6,
            "tick_s": self.tick_s,
        }


def load_yaml_value(node):
    """configs use {value, source, confidence} dicts; unwrap transparently."""
    if isinstance(node, dict) and "value" in node:
        return node["value"]
    return node


def cfg(tree: dict, *path):
    node = tree
    for key in path:
        node = node[key]
    return load_yaml_value(node)
