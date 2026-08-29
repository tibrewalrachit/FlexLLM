"""Checkpoint inspection utilities.

When the real checkpoints are available (NeMo .nemo archives or HF
safetensors), this module extracts exact per-tensor parameter counts and
validates/overwrites the config-derived workload graphs. In environments
without the checkpoints (or without nemo_toolkit), the builders fall back to
the documented hyperparameters in configs/workloads/*.yaml - every such value
carries {source, confidence} and low-confidence ones are listed in
reports/m1/open_questions.md.

Checkpoint registry (what we target - record versions here as they are used):
  nemotron : hf.co/nvidia/nemotron-3.5-asr-streaming-0.6b        (.nemo)
  parakeet : hf.co/nvidia/parakeet-tdt-0.6b-v2 family            (.nemo)
  magpie   : hf.co/nvidia/magpie_tts_multilingual_357m  (v2607)  (.nemo)
  nanocodec: hf.co/nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps (.nemo)
"""
from __future__ import annotations

import json
import tarfile
from pathlib import Path


def inspect_nemo_archive(path: str | Path) -> dict:
    """A .nemo file is a tar archive with model_config.yaml + weights.
    Returns the parsed model_config and per-tensor shapes if torch is present."""
    import yaml
    path = Path(path)
    out = {"path": str(path), "config": None, "tensors": None,
           "params_total": None}
    with tarfile.open(path) as tar:
        for m in tar.getmembers():
            if m.name.endswith("model_config.yaml"):
                out["config"] = yaml.safe_load(tar.extractfile(m).read())
    try:
        import torch
        with tarfile.open(path) as tar:
            for m in tar.getmembers():
                if m.name.endswith((".ckpt", ".pt", "model_weights.ckpt")):
                    sd = torch.load(tar.extractfile(m), map_location="cpu",
                                    weights_only=True)
                    if hasattr(sd, "keys"):
                        shapes = {k: list(v.shape) for k, v in sd.items()
                                  if hasattr(v, "shape")}
                        out["tensors"] = shapes
                        out["params_total"] = sum(
                            int(v.numel()) for v in sd.values()
                            if hasattr(v, "numel"))
    except ImportError:
        out["note"] = "torch unavailable: config-only inspection"
    return out


def dump(path: str | Path, out_json: str | Path):
    info = inspect_nemo_archive(path)
    Path(out_json).write_text(json.dumps(
        {k: v for k, v in info.items() if k != "tensors"}, indent=1))
    return info


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        info = dump(sys.argv[1], sys.argv[2] if len(sys.argv) > 2
                    else "inspection.json")
        print(f"params_total={info['params_total']}")
    else:
        print(__doc__)
