"""`suc qat <config>`: LittleBit L2 latent-QAT run with evaluation, cost measurement and a provenance result JSON.

Order: reference (unquantized) WikiText-2 PPL + logits -> untrained codec init and baseline codecs (no training) ->
block-streamed KD (suc.quant.qat_engine.BlockQat) -> optional e2e KL -> final evaluation with the decoded encodings.
Every stage is resumable from `qat.work_dir` (block results / checkpoints / evaluation JSONs are reused).

Bits: actual Encoded.bits() of the trained block linears ("block_linear_bpw", the papers' accounting) and the
whole-model bpp with every other parameter (embedding, head, norms) at 16 bits.
Cost: measured training seconds per (token x block-linear parameter) on this machine, extrapolated to `cost_models`
(active block-linear parameters per token from their config.json; MoE: attention + top-k routed + shared experts).
"""
from __future__ import annotations

import json
import shutil
import time
import zlib
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np


def _log(msg: str) -> None:
    print(f"[qat] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def _seed_of(seed: int, name: str) -> int:
    return (seed + zlib.crc32(name.encode())) % (2 ** 31)


def active_linear_params(cfg: dict) -> dict:
    """Block-linear parameters per layer (total and active per token) from an HF config.json."""
    c = cfg.get("text_config", cfg)
    h, L = int(c["hidden_size"]), int(c["num_hidden_layers"])
    nq = int(c["num_attention_heads"])
    nkv = int(c.get("num_key_value_heads") or nq)
    hd = int(c.get("head_dim") or h // nq)
    attn = h * nq * hd * 2 + 2 * h * nkv * hd
    types = c.get("layer_types")
    if types and c.get("linear_num_value_heads"):      # hybrid linear / full attention (qwen3_5 / qwen4_exp / _moe)
        gate = 2 if c.get("output_gate_type") or c.get("attn_output_gate") else 1
        full = h * nq * hd * (1 + gate) + 2 * h * nkv * hd
        lk = int(c["linear_num_key_heads"]) * int(c["linear_key_head_dim"])
        lv = int(c["linear_num_value_heads"]) * int(c["linear_value_head_dim"])
        lin = h * (2 * lk + lv) + h * lv + lv * h
        attn = sum(full if t == "full_attention" else lin for t in types) / len(types)
    ne = int(c.get("num_experts") or c.get("n_routed_experts") or 0)
    if ne:
        mi = int(c.get("moe_intermediate_size"))
        k = int(c.get("num_experts_per_tok"))
        sh = int(c.get("shared_expert_intermediate_size") or 0) + int(c.get("n_shared_experts") or 0) * mi
        total = attn + 3 * h * (ne * mi + sh)
        active = attn + 3 * h * (k * mi + sh)
    else:
        total = active = attn + 3 * h * int(c["intermediate_size"])
    return {"layers": L, "per_layer_total": int(total), "per_layer_active": int(active),
            "total": int(total * L), "active": int(active * L), "moe": bool(ne)}


def _select(adapter, store, roles: tuple) -> dict[int, list[str]]:
    by_layer: dict[int, list[str]] = defaultdict(list)
    for s in adapter.linears(store.names()):
        if not s.eligible or s.layer is None or s.role in ("embed", "lm_head"):
            continue
        if roles and s.role not in roles:
            continue
        by_layer[s.layer].append(s.name)       # MoE expert rows: trained as TrainableSwitch stacks (all experts)
    return dict(by_layer)


def suc1_scales_trainable(sm, name: str, w: mx.array, bias, compute_dtype=mx.float32, precompute: bool = True):
    """Block-stage module of tensor `name` of a SUC1 student (init_suc1): tcq -> ScalesTcqLinear (packed streams
    fixed, row scales trainable), anything else -> FrozenLinear at its decoded weight in w's dtype (the dtype the model
    runs it in)."""
    from suc.quant.tcq_scales import FrozenLinear, ScalesTcqLinear
    if sm.descriptor(name)["representation_type"] == "tcq":
        return ScalesTcqLinear(sm.encoded_packed(name), bias, compute_dtype=compute_dtype, precompute=precompute)
    wd = sm.decode_tensor(name).astype(w.dtype)
    mx.eval(wd)
    return FrozenLinear(wd, bias)


def _select_suc1(adapter, store, sm) -> dict[int, list[str]]:
    """Encoded block tensors of a SUC1 file by layer (embedding / LM head, lookup tables, raw tensors and tensors of
    layers the model drops, e.g. MTP, excluded); every one must be a block linear of the checkpoint."""
    tables = set(adapter.table_tensors(store.names()))
    layer_of = {s.name: s.layer for s in adapter.linears(store.names())
                if s.layer is not None and s.role not in ("embed", "lm_head")}
    by_layer: dict[int, list[str]] = defaultdict(list)
    unknown = []
    for n in sm.names():
        if sm.descriptor(n)["representation_type"] == "raw" or n in tables:
            continue
        if n in layer_of:
            by_layer[layer_of[n]].append(n)
        elif not any(r in n for r in ("embed", "lm_head")):
            unknown.append(n)
    if unknown:
        _log(f"init_suc1: {len(unknown)} encoded tensors outside the block linears left out ({unknown[:3]}...)")
    return dict(by_layer)


def _bits(encodings: dict, store, adapter=None) -> dict:
    """Actual bits of the encodings (codebook / scales / signs / metadata included) and whole-model accounting.
    With an adapter: `eligible_avg_bpw` over every eligible block linear (those not encoded counted at 16 bits),
    lookup tables (qwen4 n-gram rows) separated from the main model, and `main_model_bpp_plan` with the embedding /
    LM head at MLX affine 4-bit g64 (4.5 bpp) and every other non-encoded tensor at 16 bits."""
    enc_bits = sum(e.bits()["total"] for e in encodings.values())
    enc_params = sum(int(np.prod(e.shape)) for e in encodings.values())
    names = list(store.names())
    size = {n: int(np.prod(store.info(n).shape)) for n in names}
    total_params = sum(size.values())
    other = total_params - enc_params
    out = {"encoded_params": enc_params, "encoded_bits": int(enc_bits), "block_linear_bpw": enc_bits / enc_params,
           "other_params": other, "whole_model_bpp_other16": (enc_bits + 16 * other) / total_params,
           "bytes_total_other16": int((enc_bits + 16 * other) // 8)}
    if adapter is None:
        return out
    specs = adapter.linears(names)
    elig = {s.name for s in specs if s.eligible and s.layer is not None and s.role not in ("embed", "lm_head")}
    eh = {s.name for s in specs if s.role in ("embed", "lm_head")}
    tables = set(adapter.table_tensors(names))
    kept_elig = sum(size[n] for n in elig if n not in encodings)
    elig_params = sum(size[n] for n in elig)
    main = total_params - sum(size[n] for n in tables)
    rest = main - enc_params - sum(size[n] for n in eh)
    plan_bits = enc_bits + 4.5 * sum(size[n] for n in eh) + 16 * rest
    out.update({"eligible_params": elig_params, "eligible_kept16_params": kept_elig,
                "eligible_avg_bpw": (enc_bits + 16 * kept_elig) / max(1, elig_params),
                "table_params": sum(size[n] for n in tables), "main_model_params": main,
                "main_model_bpp_other16": (enc_bits + 16 * (main - enc_params)) / max(1, main),
                "main_model_bpp_plan": plan_bits / max(1, main), "main_model_bytes_plan": int(plan_bits // 8)})
    return out


def run_latent_qat(config_path: str, init_only: bool = False) -> str:
    from suc.cli.bench import resolve_model_dir, resolved_revision
    from suc.config import config_hash, config_to_dict, load_latent_qat_config
    from suc.config import _build
    from suc.data.paper_corpus import load_corpus_rows
    from suc.evaluation.data import load_wikitext2, tokenize
    from suc.evaluation.reconstruct import evaluate_quality, load_validation_tokens, reference_logits
    from suc.io.hashing import model_hash, sha256_file
    from suc.io.safetensors_store import SafetensorsStore
    from suc.models.adapters import get_adapter
    from suc.models.streaming import BlockwiseForward, load_lazy
    from suc.provenance import run_metadata, write_result
    from suc.quant.codecs import make_codec
    from suc.quant.latent_qat import TrainableLowRankBinaryLinear, trainable_from_encoded
    from suc.quant.qat_engine import BlockQat, QatEngineConfig, run_e2e, set_decoded

    cfg = load_latent_qat_config(config_path)
    q = cfg.qat
    eng = _build(QatEngineConfig, dict(q.engine), "qat.engine")
    mx.set_cache_limit(int(eng.mlx_cache_gb * 2**30))
    work = Path(q.work_dir) / cfg.name
    work.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    model_dir = resolve_model_dir(cfg)
    hf_cfg = json.loads((model_dir / "config.json").read_text())
    adapter = get_adapter(hf_cfg)
    hf_store = SafetensorsStore.from_dir(model_dir)
    adapter.validate(hf_store.names())
    store = adapter.source_store(hf_store)      # SUC namespace (renamed / per-expert views; identity for Qwen3)
    names_by_layer = _select(adapter, store, tuple(q.roles))
    suc1 = None
    if q.init_suc1:          # every encoded block tensor of the file (tcq: row scales trained; others frozen)
        from suc.io.suc1 import SucModel
        suc1 = SucModel.load(Path(q.init_suc1), verify=False)
        names_by_layer = _select_suc1(adapter, store, suc1)
    if q.layers:             # probes: train only these blocks (the others keep the teacher weights)
        names_by_layer = {i: v for i, v in names_by_layer.items() if i in set(q.layers)}
    n_names = sum(map(len, names_by_layer.values()))
    tokens, manifest = load_corpus_rows(q.corpus_dir, q.corpus_rows, q.corpus_offset, q.seq_len)
    _log(f"{cfg.name}: {n_names} tensors in {len(names_by_layer)} blocks, {tokens.shape[0]} rows x {tokens.shape[1]}")
    codec = make_codec(dict(q.codec))
    is_lrb = q.codec["kind"] == "lrb"
    role_of = {s.name: s.role for s in adapter.linears(store.names())}
    role_codec = {r: make_codec(dict(c)) for r, c in q.role_codecs.items()}
    role_kind = {r: c["kind"] for r, c in q.role_codecs.items()}

    def codec_of(name: str):
        return role_codec.get(role_of.get(name), codec)

    def lrb_name(name: str) -> bool:
        return role_kind.get(role_of.get(name), q.codec["kind"]) == "lrb"

    tkw = {"k": q.smoothsign_k, "estimator": q.estimator, "compute_dtype": getattr(mx, q.compute_dtype)}

    def init_dir_of(c) -> Path:
        # shared by every run of the same model / codec / seed (deleted by hand when the phase ends)
        return Path(q.work_dir) / f"init_{cfg.model.id.replace('/', '_')}_{c.name}_s{cfg.seed}"

    def lrb_init(name: str, w: mx.array | None = None, bias=None) -> TrainableLowRankBinaryLinear:
        """Initial lrb trainable, cached on disk (the untrained evaluation and the block stage share it)."""
        from suc.quant.qat_store import load_checkpoint, save_checkpoint
        tag = name.replace(".", "_")
        c = codec_of(name)
        init_dir = init_dir_of(c)
        got = load_checkpoint(init_dir, tag)
        if got is not None:
            arrays, meta = got
            st = {k: np.array(v) for k, v in arrays.items()}
            st.update(params=meta["params"], codec=meta["codec"])
            return TrainableLowRankBinaryLinear.from_latents(st, bias, **tkw)
        w = store.load(name) if w is None else w
        t = TrainableLowRankBinaryLinear.from_weight(w.astype(mx.float32), c, seed=_seed_of(cfg.seed, name),
                                                     bias=bias, **tkw)
        st = t.latent_state()
        save_checkpoint(init_dir, tag, {k: mx.array(st[k]) for k in ("u", "v", "h", "g", "l", "l_scale")},
                        {"params": st["params"], "codec": st["codec"]})
        return t

    if init_only:          # CPU-only precompute of the lrb init cache (runs beside GPU timing windows)
        if not is_lrb:
            raise ValueError("--init-only needs an lrb codec")
        mx.set_default_device(mx.cpu)
        for i in sorted(names_by_layer):
            for n in names_by_layer[i]:
                if lrb_name(n):
                    lrb_init(n)
            _log(f"init block {i} cached")
        return str(init_dir_of(codec))
    mhash_file = work / "model_hash.txt"
    if not mhash_file.exists():
        mhash_file.write_text(model_hash(model_dir))
    metadata = run_metadata(model=cfg.model.id, model_revision=resolved_revision(model_dir, cfg.model.revision),
                            model_hash=mhash_file.read_text(), dataset_hash=manifest["dataset_hash"], seed=cfg.seed,
                            config_hash=config_hash(cfg))

    # ---- evaluation data
    tok_model, tokenizer = load_lazy(model_dir)
    del tok_model
    text, wt_hash = load_wikitext2("test")
    ppl_tokens = tokenize(tokenizer, text)
    if q.kl_artifact:
        kl_tokens = load_validation_tokens(q.kl_artifact, q.kl_sequences)[:, :q.kl_tokens]
        kl_src = {"artifact": q.kl_artifact, "sha256": sha256_file(q.kl_artifact)}
    else:
        kl_dir, kl_off = (q.kl_corpus_dir, q.kl_offset) if q.kl_corpus_dir else \
            (q.corpus_dir, q.corpus_offset + q.corpus_rows)
        kl_np, _ = load_corpus_rows(kl_dir, q.kl_sequences, kl_off, q.kl_tokens)
        kl_tokens = mx.array(kl_np)
        kl_src = {"corpus_rows": [kl_off, q.kl_sequences]}
        if q.kl_corpus_dir:
            kl_src["corpus_dir"] = q.kl_corpus_dir

    def cached(tag, fn):
        f = work / f"eval_{tag}.json"
        if f.exists():
            return json.loads(f.read_text())
        r = fn()
        f.write_text(json.dumps(r))
        return r

    ref_logits = None

    ref_file = work / "ref_logits.safetensors"

    def get_ref_logits() -> list:
        """Reference (BF16 model) logits on kl_tokens: computed with ONLY the reference model resident, before any
        student is decoded (decoded student + lazily paged-in reference exceeded 128 GB and the paging tripped the
        GPU watchdog), and kept on disk so a resumed run never needs both models at once."""
        nonlocal ref_logits
        if ref_logits is None and ref_file.exists():
            d = mx.load(str(ref_file))
            ref_logits = [d[f"c{i:04d}"] for i in range(len(d))]
            _log(f"reference logits read from {ref_file.name}")
        if ref_logits is None:
            ref_model, _ = load_lazy(model_dir)
            ref_logits = reference_logits(BlockwiseForward(ref_model, log=_log), kl_tokens)
            del ref_model
            mx.clear_cache()
            mx.save_safetensors(str(ref_file), {f"c{i:04d}": a for i, a in enumerate(ref_logits)})
            _log(f"reference logits computed and saved ({kl_tokens.shape[0]} x {kl_tokens.shape[1]} tokens)")
        return ref_logits

    def evaluate(encodings: dict | Path | None) -> dict:
        """encodings: a dict, or a saved encodings directory loaded here and released once decoded into the
        model (a large student's codes then do not stay resident beside the decoded model during evaluation)."""
        refs = get_ref_logits()
        model, _ = load_lazy(model_dir)
        bits = None
        if isinstance(encodings, Path):
            from suc.quant.qat_store import load_encodings
            encodings = load_encodings(encodings)[0]
        if encodings:
            set_decoded(model, encodings)
            bits = _bits(encodings, store, adapter)
        encodings = None
        mx.clear_cache()
        t0 = time.time()
        fwd = BlockwiseForward(model, log=_log)
        r = evaluate_quality(fwd, ppl_tokens=ppl_tokens, seq_len=q.ppl_seq_len, max_tokens=q.ppl_max_tokens,
                             kl_tokens=kl_tokens, ref_logits=refs)
        r["gpu_timeout_retries"] = fwd.retries
        r["peak_memory_bytes"] = int(mx.get_peak_memory())
        r["seconds"] = time.time() - t0
        if bits is not None:
            r["bits"] = bits
        del model
        mx.clear_cache()
        return r

    def encode_all(c) -> dict:
        out = {}
        for i in sorted(names_by_layer):
            for n in names_by_layer[i]:
                if c is codec and lrb_name(n):
                    out[n] = lrb_init(n).to_encoded()
                else:
                    cn = codec_of(n) if c is codec else c
                    out[n] = cn.encode(store.load(n).astype(mx.float32), seed=_seed_of(cfg.seed, n))
            _log(f"encoded block {i} ({c.name})")
        return out

    results: dict = {"stages": {}}
    if q.eval_fp:
        results["fp"] = cached("fp", lambda: evaluate(None))
        _log(f"reference PPL {results['fp']['perplexity']['ppl']:.4f}")
    if q.eval_untrained:
        results["untrained"] = cached("untrained", lambda: evaluate(encode_all(codec)))
        _log(f"untrained {codec.name}: PPL {results['untrained']['perplexity']['ppl']:.4f} "
             f"KL {results['untrained']['kl']['kl_mean']:.4f}")
    results["baselines"] = {}
    for b in q.baselines:
        bc = make_codec(dict(b))
        results["baselines"][bc.name] = cached(f"baseline_{bc.name}", lambda bc=bc: evaluate(encode_all(bc)))
        _log(f"baseline {bc.name}: PPL {results['baselines'][bc.name]['perplexity']['ppl']:.4f}")

    # ---- block stage
    def factory(name, w, bias):
        if suc1 is not None:
            return suc1_scales_trainable(suc1, name, w, bias, tkw["compute_dtype"], q.tcq_precompute)
        if lrb_name(name):
            return lrb_init(name, w, bias)
        return trainable_from_encoded(codec_of(name).encode(w.astype(mx.float32), seed=_seed_of(cfg.seed, name)),
                                      bias)

    encodings, states = None, None

    def sign_flips(encs: dict) -> dict:
        """How much of the discrete part QAT changed: sign flips vs the init, per tensor."""
        flips = {}
        for n, e in encs.items():
            if not lrb_name(n):
                continue
            e0 = lrb_init(n).to_encoded()
            diff = sum(int(np.unpackbits((np.array(e.arrays[k]) ^ np.array(e0.arrays[k])).view(np.uint8)).sum())
                       for k in ("u_sign", "vt_sign"))
            flips[n] = diff / e.params["sign_bits"]
        out = {"per_tensor": flips, "median": float(np.median(list(flips.values()))),
               "max": float(max(flips.values()))}
        _log(f"sign flips vs init: median {out['median']:.4f}")
        return out
    if "block" in q.stages:
        model, _ = load_lazy(model_dir)
        bq = BlockQat(model, lambda i: names_by_layer.get(i, []), factory, tokens, eng, work, trainable_kw=tkw,
                      log=_log)
        results["stages"]["block"] = bq.run()
        encodings, states = bq.encodings()
        del model, bq
        if is_lrb:
            results["sign_flip_fraction"] = sign_flips(encodings)
        mx.clear_cache()
        if q.eval_after_block:
            results["after_block"] = cached("after_block", lambda: evaluate(encodings))
            _log(f"after block stage: PPL {results['after_block']['perplexity']['ppl']:.4f} "
                 f"KL {results['after_block']['kl']['kl_mean']:.4f}")
    if q.init_blocks is not None:    # e2e from another run's block stage (kept with keep_work: true)
        from suc.quant.qat_engine import load_block_results
        from suc.quant.qat_store import load_encodings
        final = load_encodings(Path(q.init_blocks))     # a <name>_final directory (encodings only, no latents)
        if final is not None:
            if q.e2e_teacher != "targets":
                raise ValueError("init_blocks: a *_final directory has no latents; use qat.e2e_teacher: targets")
            encodings, states = final[0], {}
        else:
            encodings, states = load_block_results(Path(q.init_blocks), max(names_by_layer) + 1)
        missing = sorted(set(n for v in names_by_layer.values() for n in v) - set(encodings))
        if missing:
            raise ValueError(f"init_blocks {q.init_blocks}: no block result for {missing[:3]}...")
        results["init_blocks"] = str(q.init_blocks)
        if final is not None:          # evaluate from disk, without the codes resident (large students)
            del final
            encodings = None
            results["after_block"] = cached("after_block", lambda: evaluate(Path(q.init_blocks)))
            encodings = load_encodings(Path(q.init_blocks))[0]
        else:
            results["after_block"] = cached("after_block", lambda: evaluate(encodings))
        _log(f"init blocks: PPL {results['after_block']['perplexity']['ppl']:.4f} "
             f"KL {results['after_block']['kl']['kl_mean']:.4f}")
    if "e2e" in q.stages and eng.e2e_steps > 0 and q.e2e_teacher == "targets" and encodings is None:
        raise ValueError("qat.e2e_teacher: targets trains block-stage encodings; needs 'block' or init_blocks")
    if "e2e" in q.stages and eng.e2e_steps > 0 and states is None and q.e2e_teacher == "resident":
        if not is_lrb:
            raise ValueError("an e2e-only run needs the lrb init (or a block stage)")
        states = {}                  # e2e straight from the codec init (the papers' setting)
        for i in sorted(names_by_layer):
            for n in names_by_layer[i]:
                st = lrb_init(n).latent_state()
                states[n] = ({k: mx.array(st[k]) for k in ("u", "v", "h", "g", "l", "l_scale")},
                             {"kind": "lrb", "params": st["params"], "codec": st["codec"], "k": q.smoothsign_k,
                              "estimator": q.estimator})
    if "e2e" in q.stages and eng.e2e_steps > 0:
        e2e_done = work / "e2e_final"
        from suc.quant.qat_store import load_encodings, save_encodings
        got = load_encodings(e2e_done)
        if got is None:
            if q.e2e_teacher == "targets":
                from suc.quant.qat_engine import build_teacher_targets, install_encoded, run_e2e_targets
                tdir = Path(q.targets_dir) if q.targets_dir else work / "targets"
                if q.targets_dir:
                    tinfo = json.loads((tdir / "targets.json").read_text())
                    want = {"rows": int(tokens.shape[0]), "seq_len": int(tokens.shape[1]), "top_k": q.targets_top_k,
                            "hidden_blocks": list(q.targets_hidden_blocks)}
                    got_t = {k: tinfo.get(k) for k in want}
                    if got_t != want:
                        raise ValueError(f"targets_dir {tdir}: {got_t} != this run's {want}")
                    _log(f"teacher targets reused from {tdir}")
                else:
                    teacher, _ = load_lazy(model_dir)
                    tinfo = build_teacher_targets(teacher, tokens, tdir, top_k=q.targets_top_k,
                                                  hidden_blocks=tuple(q.targets_hidden_blocks),
                                                  micro_batch=eng.micro_batch, log=_log)
                    del teacher
                    mx.clear_cache()
                extra = []
                for i, x in enumerate(q.e2e_extra):
                    x = dict(x)
                    man_x = json.loads((Path(x["corpus_dir"]) / "manifest.json").read_text())
                    tok_x, _ = load_corpus_rows(x["corpus_dir"], int(x["rows"]), int(x.get("offset", 0)),
                                                int(man_x["seq_len"]))
                    win = int(x.get("window", 0)) or tok_x.shape[1]
                    if tok_x.shape[1] % win:
                        raise ValueError(f"e2e_extra[{i}]: window {win} does not divide row length {tok_x.shape[1]}")
                    tok_x = np.ascontiguousarray(tok_x.reshape(-1, win))
                    dx = Path(x["targets_dir"]) if x.get("targets_dir") else work / f"targets_x{i}"
                    if not (dx / "targets.json").exists():
                        teacher, _ = load_lazy(model_dir)
                        build_teacher_targets(teacher, tok_x, dx, top_k=q.targets_top_k,
                                              hidden_blocks=tuple(q.targets_hidden_blocks), micro_batch=1, log=_log)
                        del teacher
                        mx.clear_cache()
                    _log(f"e2e bucket {i + 1}: {x['corpus_dir']} rows {x['rows']} -> {tok_x.shape[0]} x {win} tokens")
                    extra.append((dx, tok_x))
                student, _ = load_lazy(model_dir)
                installed = install_encoded(student, encodings, {**(tkw or {}), "factored_experts": eng.e2e_factored_experts})
                encodings, log = run_e2e_targets(student, installed, tdir, tokens, eng, work, extra=tuple(extra),
                                                 log=_log)
                log["targets"] = tinfo
                teacher = None
            else:
                student, _ = load_lazy(model_dir)
                teacher, _ = load_lazy(model_dir)
                encodings, _, log = run_e2e(student, teacher, states, tokens, eng, work, trainable_kw=tkw, log=_log)
            save_encodings(e2e_done, encodings, extra_meta={"log": log})
            del student, teacher
            mx.clear_cache()
        else:
            encodings, _, meta = got
            log = meta["log"]
        results["stages"]["e2e"] = log
        if is_lrb:
            results["sign_flip_fraction_after_e2e"] = sign_flips(encodings)
        encodings = None               # evaluate from disk, without the codes resident (large students)
        results["after_e2e"] = cached("after_e2e", lambda: evaluate(e2e_done))
        encodings = load_encodings(e2e_done)[0]
        _log(f"after e2e: PPL {results['after_e2e']['perplexity']['ppl']:.4f} "
             f"KL {results['after_e2e']['kl']['kl_mean']:.4f}")

    # ---- cost
    cost = None
    blk = results["stages"].get("block")
    if blk:
        groups = list(blk["groups"].values())
        # active parameters per token: a routed expert row counts top_k / num_experts of its size
        tc = hf_cfg.get("text_config", hf_cfg)
        ne = int(tc.get("num_experts") or tc.get("n_routed_experts") or 0)
        frac = int(tc.get("num_experts_per_tok") or 0) / ne if ne else 1.0
        params_of = {i: sum(int(np.prod(store.info(n).shape)) * (frac if ".experts." in n else 1.0)
                            for n in names_by_layer.get(i, [])) for i in names_by_layer}
        tp = sum(g["train_tokens"] * sum(params_of.get(i, 0) for i in range(*g["blocks"])) for g in groups)
        st = sum(g["train_seconds"] for g in groups)
        stot = sum(g["seconds"] for g in groups)
        tokens_run = groups[0]["train_tokens"] if groups else 0
        spt_train, spt_total = st / tp, stot / tp
        ct = q.cost_tokens or tokens_run
        cost = {"seconds_per_token_param_train": spt_train, "seconds_per_token_param_total": spt_total,
                "train_tokens_per_group": tokens_run, "extrapolation_tokens": ct,
                "block_tokens_per_s": [g["block_tokens_per_s"] for g in groups],
                "measured_model": active_linear_params(hf_cfg), "machine": metadata["runtime"].get("chip"),
                "assumption": "time scales with tokens x active block-linear parameters at the same bpw and seq_len; "
                              "MoE routed experts trained only on their routed tokens (counted at top_k / E); the "
                              "materialisation of all routed experts per call scales with the TOTAL expert parameters "
                              "(same E / top_k ratio needed for the extrapolation); passes included in total",
                "models": {}}
        for m in q.cost_models:
            p = Path(m).expanduser()
            mc = json.loads((p / "config.json" if p.is_dir() else p).read_text())
            a = active_linear_params(mc)
            cost["models"][str(m)] = {**a, "hours_train_only": ct * a["active"] * spt_train / 3600,
                                      "hours_with_passes": ct * a["active"] * spt_total / 3600}
        _log(f"cost: {spt_total * 1e12:.3f} s per (1e12 token x param)")
    e = results["stages"].get("e2e")
    if e and e.get("train_tokens"):
        enc_params = sum(int(np.prod(store.info(n).shape)) for ns in names_by_layer.values() for n in ns)
        spt_e2e = e["train_seconds"] / (e["train_tokens"] * enc_params)
        ct = q.cost_tokens or e["train_tokens"]
        cost = cost or {"models": {}, "machine": metadata["runtime"].get("chip"),
                        "measured_model": active_linear_params(hf_cfg)}
        cost.update({"e2e_tokens_per_s": e["tokens_per_s"], "e2e_seconds_per_token_param": spt_e2e,
                     "e2e_extrapolation_tokens": ct, "e2e_window": eng.e2e_window,
                     "e2e_peak_memory_bytes": e.get("peak_memory_bytes"),
                     "e2e_assumption": "e2e time scales with tokens x active block-linear parameters (teacher "
                                       "forward included); memory: all fp32 latents + one window's grads / Adam "
                                       "+ BF16 teacher must fit (see docs/littlebit_L2.md)"})
        for m in q.cost_models:
            p = Path(m).expanduser()
            mc = json.loads((p / "config.json" if p.is_dir() else p).read_text())
            a = active_linear_params(mc)
            cost["models"].setdefault(str(m), dict(a))["e2e_hours"] = ct * a["active"] * spt_e2e / 3600
        _log(f"e2e cost: {spt_e2e * 1e12:.3f} s per (1e12 token x param), {e['tokens_per_s']:.0f} tok/s")
    if encodings is not None:
        final = results.get("after_e2e") or results.get("after_block")
        results["final"] = final
    result = {"metadata": metadata, "kind": "latent_qat", "config": config_to_dict(cfg), "engine": eng.__dict__,
              "codec": codec.name, "tensors": n_names, "corpus": {k: manifest.get(k) for k in
                                                                  ("partition", "dataset_hash", "rows", "tokens",
                                                                   "in_distribution_wikitext2", "rows_per_domain")},
              "rows_used": [q.corpus_offset, q.corpus_rows], "wikitext2_test_sha256": wt_hash, "kl_tokens": kl_src,
              "results": results, "cost": cost, "seconds": time.time() - t_start}
    path = write_result(result, cfg.output_dir, cfg.name)
    if encodings is not None and not q.keep_work:
        from suc.quant.qat_store import save_encodings
        keep = Path(q.work_dir) / f"{cfg.name}_final"
        save_encodings(keep, encodings)
        for sub in ("cache", "ckpt", "blocks", "targets", *(f"targets_x{i}" for i in range(len(q.e2e_extra)))):
            shutil.rmtree(work / sub, ignore_errors=True)
    _log(f"result -> {path}")
    return str(path)
