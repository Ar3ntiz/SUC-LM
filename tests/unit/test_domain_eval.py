"""suc eval-domains (suc.evaluation.domain_eval): tiny models on the CPU device (no GPU use)."""
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import yaml
from mlx.utils import tree_flatten

from suc.evaluation import domain_eval as de
from tests.unit.tiny_models import tiny_qwen3

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


def _save_qwen3(d: Path) -> Path:
    m = tiny_qwen3(seed=1, tie=False)
    d.mkdir(parents=True)
    mx.save_safetensors(str(d / "model.safetensors"), dict(tree_flatten(m.parameters())))
    cfg = json.loads((FIX / "qwen3_0.6b_config.json").read_text())
    cfg.update(num_hidden_layers=2, hidden_size=64, intermediate_size=128, num_attention_heads=4,
               num_key_value_heads=2, head_dim=16, vocab_size=128, tie_word_embeddings=False,
               rope_theta=10000.0, max_position_embeddings=512)
    (d / "config.json").write_text(json.dumps(cfg))
    return d


def _eval_dir(d: Path, vocab: int = 128) -> Path:
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    doms = {"english": (3, 24), "long_context": (2, 48)}
    man = {"domains": {}, "dataset_hash": "toy"}
    for k, (n, T) in doms.items():
        np.save(d / f"{k}.npy", rng.integers(1, vocab, (n, T)).astype(np.int32))
        man["domains"][k] = {"file": f"{k}.npy", "rows": n, "row_len": T}
    (d / "manifest.json").write_text(json.dumps(man))
    return d


def _model_dir(kind, tmp_path):
    if kind == "qwen3":
        return _save_qwen3(tmp_path / "m")
    from tests.unit.tiny_models import write_tiny_qwen4_exp
    return write_tiny_qwen4_exp(tmp_path / "m", seed=3, family="qwen4_moe")


@pytest.mark.parametrize("kind", ["qwen3", "qwen4_moe"])
def test_token_chunked_forward_matches_blockwise(tmp_path, kind):
    from suc.models.streaming import load_lazy
    model, _ = load_lazy(_model_dir(kind, tmp_path))
    vocab = model.args.vocab_size if hasattr(model.args, "vocab_size") else model.text.vocab_size
    tok = mx.array(np.random.default_rng(1).integers(0, vocab, (1, 40)).astype(np.int32))
    full = de.ChunkedForward(model, 0).logits(tok)
    chunked = de.ChunkedForward(model, 16).logits(tok)
    assert chunked.shape == full.shape
    assert mx.allclose(chunked.astype(mx.float32), full.astype(mx.float32), atol=2e-4, rtol=1e-3).item()


def _cfg(tmp_path, model_dir, eval_dir, student, **kw):
    p = tmp_path / f"cfg_{student['kind']}.yaml"
    p.write_text(yaml.safe_dump({"name": f"de_{student['kind']}", "model": {"id": "toy", "local_path": str(model_dir)},
                                 "domain_eval": {"eval_dir": str(eval_dir), "student": student, "device": "cpu",
                                                 "top_k": 16, "token_chunk": 32, **kw},
                                 "output_dir": str(tmp_path / "results")}))
    return p


def test_reference_student_is_exact_and_affine_degrades(tmp_path, monkeypatch):
    monkeypatch.setattr(de, "HEAD_CHUNK", 7)               # several LM-head chunks per row
    md, ed = _save_qwen3(tmp_path / "m"), _eval_dir(tmp_path / "ev")
    r = json.loads(de.run_domain_eval(_cfg(tmp_path, md, ed, {"kind": "reference"}, exact_kl_rows=1)).read_text())
    for d in ("english", "long_context"):
        v = r["domains"][d]
        assert v["kl_topk_mean"] < 1e-4 and v["top1_agreement"] == 1.0
        assert v["ppl"] == pytest.approx(v["ref_ppl"], rel=1e-4) and abs(v["delta_ce"]) < 1e-4
    assert r["eval_set"]["tokens"] == {"english": 72, "long_context": 96}
    a = json.loads(de.run_domain_eval(_cfg(tmp_path, md, ed, {"kind": "affine", "bits": 2, "group_size": 32},
                                           exact_kl_rows=1)).read_text())
    assert a["reference_pass"] == r["reference_pass"]          # reference records reused from disk
    assert all(a["domains"][d]["kl_topk_mean"] > 1e-3 for d in ("english", "long_context"))
    chk = a["topk_kl_check"][0]                               # top-k KL is a lower bound of the full KL
    assert 0 < chk["kl_topk_mean"] <= chk["kl_full_mean"] + 1e-4


def test_tokenizer_mismatch_is_refused(tmp_path):
    md, ed = _save_qwen3(tmp_path / "m"), _eval_dir(tmp_path / "corpus" / "domain_eval")
    (ed.parent / "manifest.json").write_text(json.dumps({"tokenizer": {"sha256": "0" * 64}}))
    with pytest.raises(ValueError, match="tokenized"):
        de.run_domain_eval(_cfg(tmp_path, md, ed, {"kind": "reference"}))
