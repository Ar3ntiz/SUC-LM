import json

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from suc.models import mlx_qwen4_exp as q4
from suc.models.mlx_quant_load import load_mlx_quantized
from tiny_models import tiny_qwen4_moe_config


def test_loads_exact_stored_weights(tmp_path):
    import numpy as np

    mx.random.seed(0)
    cfg = tiny_qwen4_moe_config(heads_per_ngram=2, ple_embed_dim=256, hidden_size=64)
    model = q4.Model(q4.ModelArgs.from_dict(cfg))
    nn.quantize(model, group_size=64, bits=4,
                class_predicate=lambda p, m: hasattr(m, "to_quantized") and m.weight.shape[-1] % 64 == 0)
    stored = {"language_model." + k: v for k, v in tree_flatten(model.parameters())}
    a = model.args.text
    tables = {}
    for i in model.ple_layers():
        rows = q4.ngram_head_sizes(a, a.ple_index(i))[2] // a.split_ngram_parts
        for j in range(a.split_ngram_parts):
            x = mx.random.normal((rows, a.ple_embed_dim // a.ngram_heads))
            w, s, b = mx.quantize(x, group_size=64, bits=4)
            tables[(i, j)] = mx.dequantize(w, s, b, group_size=64, bits=4)
            n = f"language_model.model.layers.{i}.ple.ple_embedding.ngram_embedding.shards.{j}."
            stored.update({n + "weight": w, n + "scales": s, n + "biases": b})
    for k in [k for k in stored if k.endswith(".conv1d.weight")]:      # as mlx-vlm stores them: [C, K, 1]
        stored[k] = stored[k].transpose(0, 2, 1)
    stored["vision_tower.x.weight"] = mx.zeros((2, 2))
    cfg["quantization"] = {"bits": 4, "group_size": 64, "mode": "affine"}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), stored)

    def get(name):
        i, j = int(name.split(".")[2]), int(name.split("shard_")[1].split(".")[0])
        return np.array(tables[(i, j)].astype(mx.float32))

    model.attach_tables(get)
    loaded, rec = load_mlx_quantized(tmp_path)
    assert rec["vision_tensors_skipped"] == 1
    tok = mx.array([list(range(2, 22))])
    assert mx.allclose(loaded(tok), model(tok), atol=1e-5).item()
