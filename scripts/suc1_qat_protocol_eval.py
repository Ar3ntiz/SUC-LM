"""Evaluate a SUC1 file (e.g. a `suc compress` output) with the evaluation protocol of a `suc qat` config, so that
untrained compress rows and QAT rows are compared on the same data: WikiText-2 test PPL (qat.ppl_seq_len,
qat.ppl_max_tokens) and KL / top-1 / ΔCE vs the BF16 model on qat.kl_artifact's validation rows
(qat.kl_sequences x qat.kl_tokens). The BF16 reference logits are cached in --ref-cache (shared across files).
The SUC1 model runs through the Python runtime (suc.runtime.suc1_model). Reports bits per weight over the block
linears (model.layers.*_proj.weight: every stored array of the tensor + its codebooks, so scales / indices /
residuals are included) and over the whole file.

    HF_HUB_OFFLINE=1 .venv/bin/python scripts/suc1_qat_protocol_eval.py --qat-config experiments/configs/X.yaml \
        --suc1 <run_dir>/container/model.suc1 --name <result name> --ref-cache <dir>/ref_logits.safetensors
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as a file: `suc` from this checkout

import mlx.core as mx
import numpy as np

LINEAR = re.compile(r"model\.layers\.\d+\..*_proj\.weight$")


def size_report(path: Path) -> dict:
    from suc.io.suc1 import SucModel

    sm = SucModel.load(path, verify=False)
    cb_bytes = {int(c["id"]): int(c["nbytes"]) for c in sm.codebooks()}
    bits = params = total = 0
    seen: set[int] = set()
    for n in sm.names():
        d = sm.descriptor(n)
        p = int(np.prod(d["shape"]))
        total += p
        if not LINEAR.search(n):
            continue
        params += p
        bits += 8 * sum(int(a["nbytes"]) for a in d["arrays"])
        for cid in d.get("codebook_ids") or []:
            if cid not in seen:
                seen.add(cid)
                bits += 8 * cb_bytes[cid]
    fb = path.stat().st_size
    return {"linear_params": params, "linear_bits": bits, "linear_bpw": bits / max(1, params),
            "file_bytes": fb, "file_params": total, "file_bpp": 8 * fb / total}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qat-config", required=True, help="suc qat config whose qat.* evaluation settings are used")
    ap.add_argument("--suc1", required=True)
    ap.add_argument("--name", required=True, help="result name (experiments/results/<ts>_<name>.json)")
    ap.add_argument("--ref-cache", required=True, help="BF16 reference logits (read if present, else written)")
    ap.add_argument("--compress-result", default=None, help="the compress result JSON of the file (recorded)")
    a = ap.parse_args()

    from suc.cli.bench import resolve_model_dir
    from suc.config import config_hash, load_latent_qat_config
    from suc.evaluation.data import load_wikitext2, tokenize
    from suc.evaluation.reconstruct import evaluate_quality, load_validation_tokens, reference_logits
    from suc.io.hashing import sha256_file
    from suc.models.streaming import BlockwiseForward, load_lazy
    from suc.provenance import run_metadata, write_result
    from suc.runtime.suc1_model import load_suc1_model

    cfg = load_latent_qat_config(a.qat_config)
    q = cfg.qat
    model_dir = resolve_model_dir(cfg)
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)  # noqa: E731

    _, tokenizer = load_lazy(model_dir)
    text, wt_hash = load_wikitext2("test")
    ppl_tokens = tokenize(tokenizer, text)
    kl_tokens = load_validation_tokens(q.kl_artifact, q.kl_sequences)[:, :q.kl_tokens]

    ref_file = Path(a.ref_cache)
    if ref_file.exists():
        d = mx.load(str(ref_file))
        refs = [d[f"c{i:04d}"] for i in range(len(d))]
        log(f"reference logits read from {ref_file}")
    else:
        ref_model, _ = load_lazy(model_dir)
        refs = reference_logits(BlockwiseForward(ref_model, log=log), kl_tokens)
        del ref_model
        mx.clear_cache()
        ref_file.parent.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(ref_file), {f"c{i:04d}": r for i, r in enumerate(refs)})
        log(f"reference logits computed and saved to {ref_file}")

    t0 = time.time()
    model = load_suc1_model(a.suc1)[0]
    mx.reset_peak_memory()
    r = evaluate_quality(model, ppl_tokens=ppl_tokens, seq_len=q.ppl_seq_len, max_tokens=q.ppl_max_tokens,
                         kl_tokens=kl_tokens, ref_logits=refs)
    r["seconds"] = time.time() - t0
    r["peak_memory_bytes"] = int(mx.get_peak_memory())
    size = size_report(Path(a.suc1))
    log(f"PPL {r['perplexity']['ppl']:.4f} KL {r['kl']['kl_mean']:.4f} top-1 {r['kl']['top1_agreement']:.4f} "
        f"linear bpw {size['linear_bpw']:.4f} file bpp {size['file_bpp']:.4f}")

    md = run_metadata(model=cfg.model.id, model_revision=cfg.model.revision or "", model_hash=sha256_file(a.suc1),
                      dataset_hash=wt_hash, seed=cfg.seed, config_hash=config_hash(cfg))
    md["model_hash_note"] = "sha256 of the evaluated SUC1 file"
    result = {"metadata": md, "suc1": str(a.suc1), "qat_config": a.qat_config, "compress_result": a.compress_result,
              "protocol": {"ppl": {"split": "test", "seq_len": q.ppl_seq_len, "max_tokens": q.ppl_max_tokens},
                           "kl": {"artifact": q.kl_artifact, "sha256": sha256_file(q.kl_artifact),
                                  "sequences": q.kl_sequences, "tokens": q.kl_tokens}},
              "size": size, "quality": r}
    log(f"result -> {write_result(result, cfg.output_dir, a.name)}")


if __name__ == "__main__":
    main()
