"""Per-domain PPL / KL / top-1 of a model vs its BF16 reference on the QAT v2 held-out eval set
(`suc eval-domains <config.yaml>`, docs/littlebit_qat_corpus_v2.md §B).

Safe on the 35B, following L6 (suc.quant.qat_run): the reference pass runs with ONLY the reference model resident
and writes its targets to disk (per domain: top-k log-probs + ids, the log tail mass, the log-prob of the actual
next token, the argmax), resumable row by row; the student is loaded afterwards and never next to the reference.
Both passes use suc.models.streaming.BlockwiseForward (an mx.eval per block, attention and MoE in separate
command buffers, one GPU-timeout retry); one row per call, and with `token_chunk` a row longer than token_chunk
tokens runs block by block in token chunks with that block's cache (no command buffer sees more than token_chunk
tokens; same logits up to float rounding).

KL is KL(ref || student) with the reference stored as its top-k (exact on the top-k, the remaining mass treated
as one outcome: a lower bound of the full-vocabulary KL that tightens with k; qat_engine._kl_topk). PPL is the
student's exp(mean NLL) over every next-token position of the domain's rows; top-1 = student argmax == reference
argmax. The WikiText-2 test protocol (suc.evaluation.reconstruct) is not touched.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from suc.models.streaming import BlockwiseForward, _EvalInput, embed, head, model_blocks


def _log(msg: str) -> None:
    print(f"[eval-domains {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class _HiddenBlockwise(BlockwiseForward):
    """BlockwiseForward (same per-block evaluation, attention / MoE split and GPU-timeout retry) returning the
    final hidden stream instead of logits: the LM head is applied in position chunks by the caller (a 32 k row x
    152 k vocabulary is ~20 GB of fp32 logits)."""

    def _rows(self, tokens: mx.array) -> mx.array:
        from mlx_lm.models.base import create_attention_mask

        from suc.models.streaming import _EvalInput
        h = embed(self.model, tokens)
        mx.eval(h)
        mask = create_attention_mask(h, None)
        for block in self.blocks:
            wrapped = self.split_mlp and isinstance(getattr(block, "mlp", None), nn.Module)
            if wrapped:
                inner = block.mlp
                block.mlp = _EvalInput(inner)
            try:
                h = block(h, mask)
                mx.eval(h)
            finally:
                if wrapped:
                    block.mlp = inner
        return h


class ChunkedForward:
    """(1, T) ids -> final hidden stream (1, T, H) before the head (suc.models.streaming.head), run block by block
    like BlockwiseForward; a row longer than `token_chunk` runs each block in token chunks with that block's cache
    (model.make_cache() when the model defines it, else one KVCache per block)."""

    def __init__(self, model: nn.Module, token_chunk: int, log: Callable[[str], None] = _log) -> None:
        self.model = model
        self.token_chunk = token_chunk
        self.blockwise = _HiddenBlockwise(model, max_rows=1, log=log)

    @property
    def retries(self) -> int:
        return self.blockwise.retries

    def _caches(self) -> list:
        if hasattr(self.model, "make_cache"):
            return self.model.make_cache()
        from mlx_lm.models.cache import KVCache
        return [KVCache() for _ in model_blocks(self.model)]

    def __call__(self, tokens: mx.array) -> mx.array:
        T = tokens.shape[1]
        if not self.token_chunk or T <= self.token_chunk:
            return self.blockwise(tokens)
        h = embed(self.model, tokens)
        mx.eval(h)
        caches = self._caches()
        for block, cache in zip(model_blocks(self.model), caches):
            # attention (over the whole cache so far) and the feed-forward / MoE in separate command buffers, as in
            # BlockwiseForward: a SUC1 TCQ student decodes most experts per 4096-token chunk, and attention at a
            # 28k-token cache plus that decode in one buffer tripped the GPU watchdog ("Impacting Interactivity").
            wrapped = isinstance(getattr(block, "mlp", None), nn.Module)
            if wrapped:
                inner = block.mlp
                block.mlp = _EvalInput(inner)
            try:
                outs = []
                for s in range(0, T, self.token_chunk):
                    x = h[:, s:s + self.token_chunk]
                    y = block(x, _mask(x, cache), cache)
                    mx.eval(y)
                    outs.append(y)
            finally:
                if wrapped:
                    block.mlp = inner
            h = mx.concatenate(outs, axis=1)
            mx.eval(h)
        return h

    def logits(self, tokens: mx.array) -> mx.array:
        """Full logits (small rows / tests)."""
        lg = head(self.model, self(tokens))
        mx.eval(lg)
        return lg


def _mask(x: mx.array, cache):
    """mlx-lm causal mask for a chunk with a cache; None for cache types without make_mask(return_array=...)
    (qwen4_exp layers build their causal / sparse masks themselves and ignore the argument)."""
    from mlx_lm.models.base import create_attention_mask
    try:
        return create_attention_mask(x, cache)
    except TypeError:
        return None


HEAD_CHUNK = 1024      # positions per LM-head chunk (bounds logits memory: 1024 x 152 k x 4 B = 0.6 GB)


def _logp_chunks(model: nn.Module, h: mx.array, tokens: mx.array, chunk: int | None = None):
    """(s, e, log-softmax (e - s, V) fp32, next tokens (e - s,)) for positions [s, e) of 0..T-2."""
    T = tokens.shape[1]
    chunk = chunk or HEAD_CHUNK
    for s in range(0, T - 1, chunk):
        e = min(s + chunk, T - 1)
        yield s, e, nn.log_softmax(head(model, h[:, s:e]).astype(mx.float32)[0], axis=-1), tokens[0, s + 1:e + 1]


def reference_targets(model: nn.Module, h: mx.array, tokens: mx.array, top_k: int,
                      full_logp: list | None = None) -> dict[str, np.ndarray]:
    """Reference record of one row (final hidden h (1, T, H), tokens (1, T)): top-k log-probs / ids, log tail
    mass, log-prob of the next token and argmax, for positions 0..T-2 (predicting tokens 1..T-1). full_logp: a
    list that receives the bf16 log-softmax chunks."""
    out = {k: [] for k in ("topk_logp", "topk_idx", "tail_logp", "target_logp", "argmax")}
    for _, _, ls, nxt in _logp_chunks(model, h, tokens):
        idx = mx.argpartition(-ls, kth=top_k - 1, axis=-1)[..., :top_k]
        v = mx.take_along_axis(ls, idx, axis=-1)
        tail = mx.log(mx.maximum(1.0 - mx.sum(mx.exp(v), axis=-1), 1e-12))
        tgt = mx.take_along_axis(ls, nxt[:, None], axis=-1)[:, 0]
        am = mx.argmax(ls, axis=-1)
        mx.eval(v, idx, tail, tgt, am)
        if full_logp is not None:
            full_logp.append(ls.astype(mx.bfloat16))
        for k, a in (("topk_logp", v), ("topk_idx", idx), ("tail_logp", tail), ("target_logp", tgt),
                     ("argmax", am)):
            out[k].append(np.array(a))
    r = {k: np.concatenate(v) for k, v in out.items()}
    r["topk_idx"] = r["topk_idx"].astype(np.int32)
    r["argmax"] = r["argmax"].astype(np.int32)
    return r


def score_row(model: nn.Module, h: mx.array, tokens: mx.array, ref: dict[str, np.ndarray],
              full_ref: mx.array | None = None) -> dict[str, np.ndarray]:
    """Per-position student NLL, top-k KL vs the reference record and top-1 agreement (positions 0..T-2);
    with full_ref (the reference log-softmax) also the full-vocabulary KL ("kl_full")."""
    out = {"nll": [], "kl": [], "top1": [], "kl_full": []}
    for s, e, lq, nxt in _logp_chunks(model, h, tokens):
        nll = -mx.take_along_axis(lq, nxt[:, None], axis=-1)[:, 0]
        lp_t, idx_t, tail_t = (mx.array(ref["topk_logp"][s:e]), mx.array(ref["topk_idx"][s:e]),
                               mx.array(ref["tail_logp"][s:e]))
        lq_k = mx.take_along_axis(lq, idx_t, axis=-1)
        head_kl = mx.sum(mx.exp(lp_t) * (lp_t - lq_k), axis=-1)
        q_tail = mx.log(mx.maximum(1.0 - mx.sum(mx.exp(lq_k), axis=-1), 1e-12))
        kl = mx.maximum(head_kl + mx.exp(tail_t) * (tail_t - q_tail), 0.0)
        top1 = mx.argmax(lq, axis=-1) == mx.array(ref["argmax"][s:e])
        mx.eval(nll, kl, top1)
        out["nll"].append(np.array(nll))
        out["kl"].append(np.array(kl))
        out["top1"].append(np.array(top1))
        if full_ref is not None:
            p = full_ref[s:e].astype(mx.float32)
            kf = mx.sum(mx.exp(p) * (p - lq), axis=-1)
            mx.eval(kf)
            out["kl_full"].append(np.array(kf))
    r = {k: np.concatenate(v) for k, v in out.items() if v}
    return r


def aggregate(parts: list[dict[str, np.ndarray]], ref_nll: list[np.ndarray]) -> dict:
    nll = np.concatenate([p["nll"] for p in parts]).astype(np.float64)
    kl = np.concatenate([p["kl"] for p in parts]).astype(np.float64)
    top1 = np.concatenate([p["top1"] for p in parts])
    rn = np.concatenate(ref_nll).astype(np.float64)
    return {"tokens": int(len(nll)), "rows": len(parts), "ppl": float(np.exp(nll.mean())), "nll": float(nll.mean()),
            "ref_ppl": float(np.exp(rn.mean())), "delta_ce": float(nll.mean() - rn.mean()),
            "kl_topk_mean": float(kl.mean()), "kl_topk_p95": float(np.percentile(kl, 95)),
            "top1_agreement": float(top1.mean())}


# ---------------------------------------------------------------- passes

_REF_KEYS = ("topk_logp", "topk_idx", "tail_logp", "target_logp", "argmax")


def _forward(model: nn.Module, token_chunk: int) -> ChunkedForward:
    return ChunkedForward(model, token_chunk)


def reference_pass(model_dir: str, rows_by_domain: dict[str, np.ndarray], ref_dir: Path, top_k: int,
                   token_chunk: int, exact_rows: int = 0) -> dict:
    """Write the reference records of every row (resumable: <ref_dir>/<domain>/progress.json counts finished rows);
    the reference model is the only model resident. exact_rows: keep the full log-softmax of the first rows of the
    first domain (bf16) to measure the top-k KL approximation."""
    from suc.models.streaming import load_lazy

    todo = {d: r for d, r in rows_by_domain.items()
            if _progress(ref_dir / d) < r.shape[0]}
    info = json.loads((ref_dir / "reference.json").read_text()) if (ref_dir / "reference.json").exists() else {}
    if not todo:
        return info
    model, _ = load_lazy(model_dir)
    fwd = _forward(model, token_chunk)
    t_all = time.time()
    for d, rows in todo.items():
        ddir = ref_dir / d
        ddir.mkdir(parents=True, exist_ok=True)
        n, T = rows.shape
        shapes = {"topk_logp": ((n, T - 1, top_k), np.float32), "topk_idx": ((n, T - 1, top_k), np.int32),
                  "tail_logp": ((n, T - 1), np.float32), "target_logp": ((n, T - 1), np.float32),
                  "argmax": ((n, T - 1), np.int32)}
        mm = {}
        for k, (shape, dt) in shapes.items():
            f = ddir / f"{k}.npy"
            mm[k] = np.lib.format.open_memmap(f, mode="r+" if f.exists() else "w+", dtype=dt, shape=shape)
            if mm[k].shape != shape:
                raise ValueError(f"{f}: shape {mm[k].shape}, this run needs {shape} (other rows / top_k: use "
                                 "another ref_dir)")
        t0 = time.time()
        for i in range(_progress(ddir), n):
            tok = mx.array(rows[i:i + 1].astype(np.int32))
            h = fwd(tok)
            keep = exact_rows and d == next(iter(rows_by_domain)) and i < exact_rows
            full: list | None = [] if keep else None
            rec = reference_targets(model, h, tok, top_k, full)
            if keep:
                mx.save_safetensors(str(ddir / f"full_logp_{i:04d}.safetensors"),
                                    {"logp": mx.concatenate(full, axis=0)})
            del h, full
            for k in _REF_KEYS:
                mm[k][i] = rec[k]
                mm[k].flush()
            (ddir / "progress.json").write_text(json.dumps({"rows_done": i + 1, "rows": n, "seq_len": T}))
        sec = time.time() - t0
        info[d] = {"rows": n, "seq_len": T, "seconds": sec, "tokens_per_s": n * T / max(sec, 1e-9)}
        _log(f"reference {d}: {n} x {T} in {sec:.0f}s")
    info["_gpu_timeout_retries"] = fwd.retries
    info["_peak_memory_bytes"] = int(mx.get_peak_memory())
    info["_seconds"] = time.time() - t_all
    (ref_dir / "reference.json").write_text(json.dumps(info, indent=1))
    del model, fwd
    mx.clear_cache()
    return info


def _progress(ddir: Path) -> int:
    p = ddir / "progress.json"
    return json.loads(p.read_text())["rows_done"] if p.exists() else 0


def load_student(model_dir: str, student: dict) -> nn.Module:
    """kind "reference": the BF16 model itself (sanity: KL 0); "affine": MLX affine quantization of every linear
    (bits, group_size); "encodings": decoded weights of a saved encodings checkpoint (qat_store.save_encodings
    path, e.g. an L6 run's e2e_final); "suc1": a SUC1 file through the Python runtime (suc.runtime.suc1_model,
    running from the stored codes; e.g. the side8 baseline)."""
    kind = student.get("kind", "reference")
    if kind == "suc1":
        from suc.runtime.suc1_model import load_suc1_model
        return load_suc1_model(student["path"])[0]
    from suc.models.streaming import load_lazy
    model, _ = load_lazy(model_dir)
    if kind == "affine":
        nn.quantize(model, group_size=int(student.get("group_size", 64)), bits=int(student.get("bits", 4)))
    elif kind == "encodings":
        from suc.quant.qat_engine import set_decoded
        from suc.quant.qat_store import load_encodings
        got = load_encodings(Path(student["path"]))
        if got is None:
            raise FileNotFoundError(f"no encodings checkpoint at {student['path']}")
        set_decoded(model, got[0])
    elif kind != "reference":
        raise ValueError(f"unknown student kind {kind!r}")
    return model


def student_pass(model: nn.Module, rows_by_domain: dict[str, np.ndarray], ref_dir: Path, token_chunk: int,
                 exact_rows: int = 0) -> tuple[dict, dict]:
    fwd = _forward(model, token_chunk)
    out, timing = {}, {}
    first = next(iter(rows_by_domain))
    exact = []
    for d, rows in rows_by_domain.items():
        ref = {k: np.load(ref_dir / d / f"{k}.npy", mmap_mode="r") for k in _REF_KEYS}
        parts, rnll = [], []
        t0 = time.time()
        for i in range(rows.shape[0]):
            tok = mx.array(rows[i:i + 1].astype(np.int32))
            h = fwd(tok)
            rr = {k: np.asarray(ref[k][i]) for k in _REF_KEYS}
            fl = ref_dir / d / f"full_logp_{i:04d}.safetensors"
            full = mx.load(str(fl))["logp"] if exact_rows and d == first and i < exact_rows and fl.exists() else None
            sc = score_row(model, h, tok, rr, full)
            parts.append(sc)
            rnll.append(-rr["target_logp"])
            if "kl_full" in sc:
                exact.append({"row": i, "kl_full_mean": float(sc["kl_full"].mean()),
                              "kl_topk_mean": float(sc["kl"].mean())})
            del h, full
        timing[d] = {"seconds": time.time() - t0, "tokens": int(rows.size),
                     "tokens_per_s": rows.size / max(time.time() - t0, 1e-9)}
        out[d] = aggregate(parts, rnll)
        _log(f"{d}: PPL {out[d]['ppl']:.3f} (ref {out[d]['ref_ppl']:.3f}) KL {out[d]['kl_topk_mean']:.4f} "
             f"top-1 {out[d]['top1_agreement']:.3f} ({timing[d]['seconds']:.0f}s)")
    if exact:
        out["_topk_kl_check"] = exact
    timing["_gpu_timeout_retries"] = fwd.retries
    return out, timing


# ---------------------------------------------------------------- driver

def _tokenizer_sha(model_dir: Path) -> str:
    import hashlib

    from suc.data.qat_corpus import _TOKENIZER_FILES, sha256_file
    d = model_dir
    if not (d / "tokenizer.json").exists() and (d / "tokenizer-compat" / "tokenizer.json").exists():
        d = d / "tokenizer-compat"
    h = hashlib.sha256()
    for f in _TOKENIZER_FILES:
        if (d / f).exists():
            h.update(f.encode())
            h.update(bytes.fromhex(sha256_file(d / f)))
    return h.hexdigest()


def run_domain_eval(config_path: str | Path, repo_root: str | Path = ".") -> Path:
    """Reference pass (cached on disk), then the student pass; writes the result JSON and returns its path."""
    from suc.config import config_hash, config_to_dict, load_domain_eval_config
    from suc.evaluation.runners import resolve_model_dir
    from suc.io.hashing import model_hash
    from suc.provenance import run_metadata, write_result

    t_start = time.time()
    cfg = load_domain_eval_config(config_path)
    e = cfg.domain_eval
    if e.device == "cpu":
        mx.set_default_device(mx.cpu)
    edir = Path(e.eval_dir)
    man = json.loads((edir / "manifest.json").read_text())
    model_dir = resolve_model_dir(cfg.model, need_weights=True)
    corpus_man = edir.parent / "manifest.json"
    tok_sha = _tokenizer_sha(model_dir)
    if corpus_man.exists():
        want = json.loads(corpus_man.read_text())["tokenizer"]["sha256"]
        if want != tok_sha:
            raise ValueError(f"eval set {edir} was tokenized with tokenizer {want[:12]}, model has {tok_sha[:12]}")
    mhash = model_hash(model_dir)
    domains = list(e.domains) or list(man["domains"])
    rows = {}
    for d in domains:
        a = np.load(edir / man["domains"][d]["file"])
        rows[d] = a[: e.max_rows] if e.max_rows else a
    ref_dir = Path(e.ref_dir) if e.ref_dir else edir / "refs" / f"{mhash[:16]}_k{e.top_k}"
    ref_dir.mkdir(parents=True, exist_ok=True)
    _log(f"{cfg.name}: {len(domains)} domains, {sum(r.size for r in rows.values())} tokens, device {e.device}, "
         f"reference records in {ref_dir}")
    mx.reset_peak_memory()
    ref_info = reference_pass(str(model_dir), rows, ref_dir, e.top_k, e.token_chunk, e.exact_kl_rows)
    mx.reset_peak_memory()
    t0 = time.time()
    student = load_student(str(model_dir), e.student)
    res, timing = student_pass(student, rows, ref_dir, e.token_chunk, e.exact_kl_rows)
    timing["_seconds"] = time.time() - t0
    timing["_peak_memory_bytes"] = int(mx.get_peak_memory())
    del student
    mx.clear_cache()
    toks = {d: int(r.size) for d, r in rows.items()}
    result = {
        "metadata": run_metadata(model=cfg.model.id, model_revision=cfg.model.revision, model_hash=mhash,
                                 dataset_hash=man["dataset_hash"], seed=cfg.seed, config_hash=config_hash(cfg),
                                 repo_dir=repo_root),
        "kind": "domain_eval",
        "config": config_to_dict(cfg),
        "eval_set": {"dir": str(edir), "dataset_hash": man["dataset_hash"],
                     "rows": {d: list(rows[d].shape) for d in domains}, "tokens": toks},
        "kl_definition": "KL(ref || student), reference as top-k log-probs + one tail outcome (lower bound of "
                         "the full-vocabulary KL); per-position mean over every next-token position",
        "domains": {d: res[d] for d in domains},
        "topk_kl_check": res.get("_topk_kl_check"),
        "reference_pass": ref_info,
        "student_pass": timing,
        "seconds": time.time() - t_start,
    }
    return write_result(result, cfg.output_dir, cfg.name)
