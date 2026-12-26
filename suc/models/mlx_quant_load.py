"""Load an MLX affine-quantized qwen4_moe folder (LM Studio / mlx-vlm layout) into SUC's model class.

The folder's exact stored arrays are used (no requantization): `language_model.` is stripped, the per-module
quantization entries of config.json are applied to the modules that carry `.scales`, and the 4-bit n-gram table
shards are dequantized per gathered row. The vision tower is skipped; any other unconsumed tensor, or a model
parameter without a stored value, is an error.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from suc.models import mlx_qwen4_exp as q4

_SHARD = re.compile(r"^model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shards\.(\d+)\.(weight|scales|biases)$")
_BUFFER = re.compile(r"^model\.layers\.(\d+)\.ple\.ple_embedding\.(%s)$" % "|".join(q4._BUFFERS))
_PREFIX, _SKIP = "language_model.", ("vision_tower.",)


class MlxAffineShard(q4.RowAffineShard):
    """One n-gram shard in MLX affine packing; take(rows) = mx.dequantize of the requested rows (float32)."""

    def __init__(self, words: mx.array, scales: mx.array, biases: mx.array, *, bits: int, group_size: int):
        self.words, self.scales, self.biases = words, scales, biases
        self.bits, self.group_size = bits, group_size
        self.shape = (int(words.shape[0]), int(words.shape[1]) * 32 // bits)
        self.dtype = np.dtype(np.float32)

    def take(self, rows: np.ndarray) -> np.ndarray:
        r = mx.array(np.asarray(rows, np.int32))
        d = mx.dequantize(self.words[r], self.scales[r], self.biases[r], group_size=self.group_size, bits=self.bits)
        return np.array(d.astype(mx.float32))


def load_mlx_quantized(model_dir: str | Path) -> tuple[nn.Module, dict]:
    """(model, record of what was consumed / skipped)."""
    d = Path(model_dir).expanduser()
    config = json.loads((d / "config.json").read_text())
    quant = config["quantization"]
    default = {"bits": quant["bits"], "group_size": quant["group_size"]}
    args = q4.ModelArgs.from_dict(config)
    model = q4.Model(args)

    stored: dict[str, mx.array] = {}
    for f in sorted(d.glob("*.safetensors")):
        part = mx.load(str(f))
        if dup := stored.keys() & part.keys():
            raise ValueError(f"tensors stored twice: {sorted(dup)[:3]}")
        stored.update(part)

    weights, shards, buffers, skipped = {}, {}, {}, []
    for k, v in stored.items():
        if k.startswith(_SKIP):
            skipped.append(k)
            continue
        if not k.startswith(_PREFIX):
            raise ValueError(f"unexpected tensor {k}")
        n = k[len(_PREFIX):]
        if m := _SHARD.match(n):
            shards.setdefault((int(m[1]), int(m[2])), {})[m[3]] = v
        elif m := _BUFFER.match(n):
            buffers[(int(m[1]), m[2])] = v
        elif n.endswith(".conv1d.weight") and v.ndim == 3 and v.shape[2] == 1:
            weights[n] = v.transpose(0, 2, 1)      # mlx-vlm depthwise layout [C, K, 1] -> the class's [C, 1, K]
        else:
            weights[n] = v

    # hash buffers: must equal what the model class computes (it does not read them)
    a = args.text
    for (layer, name), v in buffers.items():
        ple = a.ple_index(layer)
        sizes, offsets, _ = q4.ngram_head_sizes(a, ple)
        want = {"layer_multipliers": q4.layer_multipliers(a.vocab_size, a.ngram_size, ple, a.seed),
                "ngram_heads_vocab_sizes": sizes, "ngram_heads_offsets": offsets}[name]
        if np.array(v).tolist() != [int(x) for x in want]:
            raise ValueError(f"layer {layer} {name}: stored values differ from the model's")

    quantized = {n[: -len(".scales")] for n in weights if n.endswith(".scales")}
    applied: dict[str, dict] = {}

    def predicate(path: str, module: nn.Module):
        if path not in quantized or not hasattr(module, "to_quantized"):
            return False
        e = quant.get(_PREFIX + path, default)
        applied[path] = {"bits": e["bits"], "group_size": e["group_size"]}
        return applied[path]

    nn.quantize(model, group_size=default["group_size"], bits=default["bits"], class_predicate=predicate)
    if set(applied) != quantized:
        raise ValueError(f"quantized tensors without a module: {sorted(quantized - set(applied))[:5]}")
    model.load_weights(list(weights.items()), strict=True)

    for i in model.ple_layers():
        js = sorted(j for layer, j in shards if layer == i)
        if js != list(range(a.split_ngram_parts)):
            raise ValueError(f"layer {i}: {len(js)} n-gram shards, expected {a.split_ngram_parts}")
    if {layer for layer, _ in shards} != set(model.ple_layers()):
        raise ValueError("n-gram shards for a layer without PLE")

    def get(name: str):
        m = re.match(r"model\.layers\.(\d+)\..*shard_(\d+)\.weight", name)
        s = shards[(int(m[1]), int(m[2]))]
        e = quant.get(f"{_PREFIX}model.layers.{m[1]}.ple.ple_embedding.ngram_embedding.shards.{m[2]}", default)
        return MlxAffineShard(s["weight"], s["scales"], s["biases"], bits=e["bits"], group_size=e["group_size"])

    model.attach_tables(get)
    model.eval()
    bits: dict[str, int] = {}
    for c in applied.values():
        bits[str(c["bits"])] = bits.get(str(c["bits"]), 0) + 1
    return model, {"tensors_stored": len(stored), "parameters_loaded": len(weights), "ngram_shards": len(shards),
                   "hash_buffers_checked": len(buffers), "vision_tensors_skipped": len(skipped),
                   "quantized_modules_by_bits": bits, "quantization_default": default}
