"""Operator-level MAC/param/byte calculators used by the workload builders.

Each helper returns a model.workload.Operator with parameters and MACs computed
from tensor shapes - no magic constants. All calculators assume inference only.
"""
from __future__ import annotations

from model.workload import Operator


def gemm(name, component, out_dim, in_dim, *, execs=1.0, seq=False, batchable=True,
         sensitive=False, bias=True, act_bytes=None, notes="") -> Operator:
    params = out_dim * in_dim + (out_dim if bias else 0)
    return Operator(
        name=name, op_type="gemm", component=component,
        weight_shape=(out_dim, in_dim),
        weight_params=params,
        macs_per_exec=float(out_dim) * in_dim,
        activation_bytes_per_exec=float(act_bytes if act_bytes is not None
                                        else in_dim + out_dim),
        executions_per_tick=execs, sequential=seq, batchable=batchable,
        precision_sensitive=sensitive, notes=notes)


def conv1d(name, component, c_out, c_in, kernel, out_len, *, execs=1.0,
           groups=1, seq=False, sensitive=False, notes="") -> Operator:
    """Dense (or grouped) 1-D conv producing out_len output samples per exec."""
    params = (c_out * c_in // groups) * kernel + c_out
    macs = float(c_out) * (c_in // groups) * kernel * out_len
    op_type = "dwconv1d" if groups == c_in and groups == c_out else "conv1d"
    return Operator(
        name=name, op_type=op_type, component=component,
        weight_shape=(c_out, c_in // groups, kernel),
        weight_params=params, macs_per_exec=macs,
        activation_bytes_per_exec=float(out_len) * (c_in + c_out),
        executions_per_tick=execs, sequential=seq,
        precision_sensitive=sensitive, notes=notes)


def convtranspose1d(name, component, c_out, c_in, kernel, out_len, stride, *,
                    execs=1.0, seq=False, notes="") -> Operator:
    """Transposed conv; MACs counted at the *input* rate: each input sample
    contributes c_out*c_in*kernel MACs, i.e. out_len/stride inputs per exec."""
    params = c_out * c_in * kernel + c_out
    in_len = out_len / stride
    macs = float(c_out) * c_in * kernel * in_len
    return Operator(
        name=name, op_type="convtranspose1d", component=component,
        weight_shape=(c_out, c_in, kernel), weight_params=params,
        macs_per_exec=macs,
        activation_bytes_per_exec=float(in_len) * c_in + float(out_len) * c_out,
        executions_per_tick=execs, sequential=seq, notes=notes)


def conv2d(name, component, c_out, c_in, kh, kw, out_h, out_w, *, execs=1.0,
           groups=1, notes="") -> Operator:
    params = (c_out * c_in // groups) * kh * kw + c_out
    macs = float(c_out) * (c_in // groups) * kh * kw * out_h * out_w
    return Operator(
        name=name, op_type="conv2d", component=component,
        weight_shape=(c_out, c_in // groups, kh, kw), weight_params=params,
        macs_per_exec=macs,
        activation_bytes_per_exec=float(out_h) * out_w * (c_in + c_out),
        executions_per_tick=execs, notes=notes)


def attention_scores(name, component, n_heads, head_dim, q_len, kv_len, *,
                     execs=1.0, seq=False, notes="") -> Operator:
    """QK^T + AV MACs (no weights). State handled separately by kv_cache()."""
    macs = 2.0 * n_heads * head_dim * q_len * kv_len   # QK and AV
    return Operator(
        name=name, op_type="attention_qk", component=component,
        weight_params=0, macs_per_exec=macs,
        activation_bytes_per_exec=float(n_heads) * q_len * kv_len,  # score matrix int8
        executions_per_tick=execs, sequential=seq, batchable=True, notes=notes)


def kv_cache(name, component, n_layers_repr, d_kv, cache_frames, new_frames, *,
             execs=1.0, kv_bytes=1.0, notes="") -> Operator:
    """Persistent KV state for one (or n_layers_repr merged) layer(s).

    Per tick: read the whole left-context cache, write the new frames' K/V.
    d_kv counts K and V concatenated (2 * d_model for standard MHA).
    """
    cap = n_layers_repr * cache_frames * d_kv * kv_bytes
    rd = n_layers_repr * cache_frames * d_kv * kv_bytes * execs
    wr = n_layers_repr * new_frames * d_kv * kv_bytes * execs
    return Operator(
        name=name, op_type="embedding", component=component,   # pure state op
        weight_params=0, macs_per_exec=0,
        state_bytes=cap, state_read_bytes_per_tick=rd,
        state_write_bytes_per_tick=wr,
        executions_per_tick=execs, batchable=True, notes=notes)


def lstm(name, component, hidden, in_dim, *, execs=1.0, state_bytes_per_val=2.0,
         seq=True, notes="") -> tuple[Operator, Operator]:
    """LSTM cell as (4-gate GEMM, elementwise+state) pair."""
    gates = gemm(f"{name}.gates", component, 4 * hidden, in_dim + hidden,
                 execs=execs, seq=seq, sensitive=True,
                 notes="4-gate projection " + notes)
    gates.op_type = "lstm_gates"
    elem = Operator(
        name=f"{name}.elem", op_type="lstm_elem", component=component,
        weight_params=0, macs_per_exec=8.0 * hidden,
        activation_bytes_per_exec=8.0 * hidden,
        executions_per_tick=execs, sequential=seq, batchable=True,
        state_bytes=2.0 * hidden * state_bytes_per_val,
        state_read_bytes_per_tick=2.0 * hidden * state_bytes_per_val * execs,
        state_write_bytes_per_tick=2.0 * hidden * state_bytes_per_val * execs,
        notes="h/c state + gate nonlinearities")
    return gates, elem


def elementwise(name, component, n_elems, *, execs=1.0, op_type="elementwise",
                seq=False, macs_per_elem=1.0, notes="") -> Operator:
    return Operator(
        name=name, op_type=op_type, component=component, weight_params=0,
        macs_per_exec=float(n_elems) * macs_per_elem,
        activation_bytes_per_exec=2.0 * n_elems,
        executions_per_tick=execs, sequential=seq, notes=notes)


def norm(name, component, dim, *, execs=1.0, seq=False, affine=True) -> Operator:
    op = elementwise(name, component, dim, execs=execs, op_type="norm",
                     seq=seq, macs_per_elem=4.0)
    if affine:
        op.weight_params = 2 * dim
        op.weight_precision = "fp16"
        op.precision_sensitive = True
    return op


def embedding_table(name, component, vocab, dim, *, execs=1.0, lookups=1.0,
                    sensitive=True, notes="") -> Operator:
    return Operator(
        name=name, op_type="embedding", component=component,
        weight_shape=(vocab, dim), weight_params=vocab * dim,
        macs_per_exec=0.0,
        activation_bytes_per_exec=float(dim) * lookups,
        executions_per_tick=execs, precision_sensitive=sensitive, notes=notes)
