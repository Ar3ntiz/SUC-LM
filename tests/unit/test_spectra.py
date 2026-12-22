"""LittleBit L0 spectral survey: math (gamma, bits, lambda, ITQ) and the runner on tiny models."""
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import yaml
from mlx.utils import tree_flatten

from suc.analysis import lowrank_math as lm
from suc.analysis.spectra import crossing, run_spectra, synthetic_point
from suc.config import spectra_config_from_dict
from suc.models.adapters import LlamaAdapter, get_adapter
from suc.provenance import REQUIRED_METADATA_KEYS
from tiny_models import tiny_qwen3, tiny_qwen3_moe

FIX = Path(__file__).parent / "fixtures"


def _power_law_matrix(m, n, gamma, seed=0):
    rng = np.random.default_rng(seed)
    s = min(m, n)
    u = np.linalg.qr(rng.standard_normal((m, s)))[0]
    v = np.linalg.qr(rng.standard_normal((n, s)))[0]
    sig = np.arange(1, s + 1, dtype=np.float64) ** -gamma
    return (u * sig) @ v.T, sig


@pytest.mark.parametrize("gamma", [0.2, 0.36, 0.6])
def test_fit_gamma_recovers_power_law(gamma):
    w, _ = _power_law_matrix(256, 384, gamma)
    sig = np.linalg.svd(w, compute_uv=False)
    for mode in ("full", "half", "logbins"):
        assert lm.fit_gamma(sig, mode) == pytest.approx(gamma, abs=1e-6)


def test_gram_path_matches_svd():
    w, sig = _power_law_matrix(96, 160, 0.3, seed=1)
    from concurrent.futures import ThreadPoolExecutor

    from suc.analysis.spectra import gram_eigs_batch
    with ThreadPoolExecutor(1) as pool:
        got = gram_eigs_batch([mx.array(w.astype(np.float32))] * 2, pool).result()
        got_t = gram_eigs_batch([mx.array(w.T.astype(np.float32))], pool).result()
    np.testing.assert_allclose(got[0], sig, rtol=1e-4)
    np.testing.assert_allclose(got[1], sig, rtol=1e-4)
    np.testing.assert_allclose(got_t[0], sig, rtol=1e-4)


def test_bits_and_ranks_match_paper_examples():
    # LittleBit plan §1.1: 4096x4096 at 0.55 bpw -> r = 546; 4096x11008 at 0.1 bpw -> r = 133 (per path, Eq. 26)
    assert lm.littlebit_rank(4096, 4096, 0.55) == 546
    assert lm.littlebit_rank(11008, 4096, 0.1) == 133
    r = lm.littlebit_rank(4096, 4096, 1.0)
    assert lm.littlebit_bits(4096, 4096, r) <= 4096 * 4096 < lm.littlebit_bits(4096, 4096, r + 1)
    ra = lm.fp16_rank(4096, 4096, 1.0)
    assert 16 * ra * 8192 <= 4096 * 4096 < 16 * (ra + 1) * 8192
    rk = lm.budget_ranks(4096, 4096, 0.1)
    assert 14 < rk["r_binary"] / rk["r_fp16"] < 17          # the ~16x rank expansion of Prop. 4.1


def test_lambda_limits_and_gaussian_value():
    r = 64
    assert lm.lam(np.eye(r)[:1])[0] == pytest.approx(1 - 1 / r)          # coordinate-aligned: worst case
    assert lm.lam(np.ones((1, r)))[0] == pytest.approx(0.0, abs=1e-12)    # on a hypercube vertex: zero
    g = np.random.default_rng(0).standard_normal((4000, 256))
    assert lm.lam(g).mean() == pytest.approx(1 - 2 / np.pi, abs=0.01)    # Theorem 4.4 Gaussian limit
    assert lm.big_lambda(0.0, 0.0) == 0.0 and lm.big_lambda(1.0, 0.2) == 1.0


def test_rotation_invariance_and_itq_monotone():
    w, _ = _power_law_matrix(128, 192, 0.3, seed=2)
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    r = 32
    uh, vh = u[:, :r] * np.sqrt(s[:r]), vt[:r].T * np.sqrt(s[:r])
    rng = np.random.default_rng(0)
    rot = lm.haar_orthogonal(r, rng)
    np.testing.assert_allclose((uh @ rot) @ (vh @ rot).T, uh @ vh.T, atol=1e-10)
    R, trace = lm.joint_itq(uh, vh, 30, rng, track=True)
    np.testing.assert_allclose(R @ R.T, np.eye(r), atol=1e-4)
    assert all(b <= a * (1 + 1e-5) for a, b in zip(trace, trace[1:]))      # alternating minimization never rises
    z = np.concatenate([uh, vh])
    lam_raw = lm.lam(z).mean()
    lam_itq = lm.lam(z @ R).mean()
    assert lam_itq < lam_raw


def test_fast_itq_matches_reference():
    from suc.analysis.spectra import joint_itq_fast
    w, _ = _power_law_matrix(128, 192, 0.3, seed=4)
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    r = 24
    uh, vh = (u[:, :r] * np.sqrt(s[:r])).astype(np.float32), (vt[:r].T * np.sqrt(s[:r])).astype(np.float32)
    r_ref, t_ref = lm.joint_itq(uh, vh, 20, np.random.default_rng(5), track=True)
    r_fast, t_fast = joint_itq_fast(uh, vh, 20, np.random.default_rng(5), track=True)
    np.testing.assert_allclose(r_fast @ r_fast.T, np.eye(r), atol=1e-3)
    np.testing.assert_allclose(t_fast, t_ref, rtol=1e-3)


def test_break_even_and_dual_svid():
    w, sig = _power_law_matrix(128, 128, 0.2, seed=3)
    be = lm.break_even(sig, 2, 32, 0.0)
    assert be["binary_wins"] and be["err_binary"] < be["err_fp16"]
    assert not lm.break_even(sig, 2, 32, 1.0)["binary_wins"]
    u, s, vt = np.linalg.svd(w.astype(np.float32), full_matrices=False)
    r = 32
    err = lm.dual_svid_error(w, u[:, :r] * np.sqrt(s[:r]), vt[:r].T * np.sqrt(s[:r]))
    assert 0 < err < 1.5


def test_synthetic_point_and_crossing():
    p = synthetic_point(128, 0.2, (1.0,), itq_iters=5, seed=0)
    rec = p["budgets"]["1"]
    assert p["gamma_fit_full"] == pytest.approx(0.2, abs=1e-6)
    assert rec["itq"]["Lambda"] <= rec["raw"]["Lambda"] + 0.05
    assert crossing([0.1, 0.2, 0.3], [-1, -0.5, 0.5], [0, 0, 0]) == pytest.approx(0.25)
    assert crossing([0.1, 0.2], [1, 1], [0, 0]) is None


def test_spearman():
    assert lm.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert lm.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_llama_adapter_validates_llama2_names():
    cfg = {"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 64, "tie_word_embeddings": False}
    names = ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"]
    for i in range(2):
        names += [f"model.layers.{i}.self_attn.{p}_proj.weight" for p in "qkvo"]
        names += [f"model.layers.{i}.mlp.{p}_proj.weight" for p in ("gate", "up", "down")]
        names += [f"model.layers.{i}.{n}.weight" for n in ("input_layernorm", "post_attention_layernorm")]
    a = get_adapter(cfg)
    assert isinstance(a, LlamaAdapter) and a.family == "llama"
    a.validate(names)
    assert len([s for s in a.linears(names) if s.eligible]) == 14


def _save(model, d: Path, cfg: dict) -> Path:
    d.mkdir()
    mx.save_safetensors(str(d / "model.safetensors"), dict(tree_flatten(model.parameters())))
    (d / "config.json").write_text(json.dumps(cfg))
    return d


def test_run_spectra_tiny_qwen3(tmp_path):
    cfg = json.loads((FIX / "qwen3_0.6b_config.json").read_text())
    cfg.update(num_hidden_layers=2, hidden_size=64, intermediate_size=128, num_attention_heads=4,
               num_key_value_heads=2, head_dim=16, vocab_size=128, tie_word_embeddings=True)
    d = _save(tiny_qwen3(), tmp_path / "model", cfg)
    conf = {"name": "l0_tiny", "output_dir": str(tmp_path / "res"),
            "model": {"id": "tiny/qwen3", "local_path": str(d)},
            "spectra": {"sample_per_role": 1, "itq_iters": 3, "artifact_dir": str(tmp_path / "art"),
                        "budgets_bpw": [0.55, 1.5]}}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(conf))
    res = json.loads(run_spectra(p).read_text())
    assert set(REQUIRED_METADATA_KEYS) <= set(res["metadata"])
    assert len(res["tensors"]) == 14 and len(res["geometry"]) == 7
    art = np.load(res["artifact"]["path"])
    assert len(art.files) == 14
    t = res["tensors"][0]
    assert set(t["budgets"]["0.55"]["binary_wins_pred"]) == {"raw", "rot", "itq"}
    for g in res["geometry"].values():
        assert g["gram_vs_svd_max_rel_dev"] < 1e-3
    assert res["summary"]["all"]["tensors"] == 14


def test_run_spectra_tiny_moe_sampled_experts(tmp_path):
    cfg = json.loads((FIX / "qwen3_0.6b_config.json").read_text())
    cfg.update(model_type="qwen3_moe", num_hidden_layers=2, hidden_size=64, intermediate_size=128,
               num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=128, tie_word_embeddings=True,
               num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64, decoder_sparse_step=1,
               mlp_only_layers=[])
    model = tiny_qwen3_moe()
    # HF layout: per-expert tensors (mlx-lm stacks them in switch_mlp)
    flat = dict(tree_flatten(model.parameters()))
    hf = {}
    for k, v in flat.items():
        if ".switch_mlp." in k:
            pre, rest = k.split(".switch_mlp.")
            proj = rest.split(".")[0]
            for e in range(v.shape[0]):
                hf[f"{pre}.experts.{e}.{proj}.weight"] = v[e]
        else:
            hf[k] = v
    d = tmp_path / "moe"
    d.mkdir()
    mx.save_safetensors(str(d / "model.safetensors"), hf)
    (d / "config.json").write_text(json.dumps(cfg))
    conf = {"name": "l0_tiny_moe", "output_dir": str(tmp_path / "res"),
            "model": {"id": "tiny/moe", "local_path": str(d)},
            "spectra": {"experts_per_layer": 3, "expert_batch": 2, "sample_per_role": 1, "itq_iters": 2,
                        "artifact_dir": str(tmp_path / "art")}}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(conf))
    res = json.loads(run_spectra(p).read_text())
    experts = [t for t in res["tensors"] if t["expert"] is not None]
    assert len(experts) == 2 * 3 * 3
    assert {t["role"] for t in experts} == {"expert_gate", "expert_up", "expert_down"}


def test_config_rejects_bad_keys():
    with pytest.raises(ValueError):
        spectra_config_from_dict({"name": "x", "model": {"id": "a"}, "spectra": {"nope": 1}})
    with pytest.raises(ValueError):
        spectra_config_from_dict({"name": "x"})
    c = spectra_config_from_dict({"name": "x", "synthetic": {"dim": 64, "gammas": [0.2, 0.4]}})
    assert c.synthetic.dim == 64 and c.model is None


def test_cached_model_hash_matches_model_hash(tmp_path, monkeypatch):
    from suc.analysis import spectra
    from suc.io.hashing import model_hash
    monkeypatch.setattr(spectra, "_L0_HASH_CACHE", tmp_path / "cache.json")
    d = tmp_path / "m"
    d.mkdir()
    (d / "model.safetensors").write_bytes(b"abc")
    (d / "config.json").write_text("{}")
    h1, src1 = spectra.cached_model_hash(d)
    h2, src2 = spectra.cached_model_hash(d)
    assert h1 == h2 == model_hash(d) and src1 == "full_hash" and src2 == "stat_cache"
