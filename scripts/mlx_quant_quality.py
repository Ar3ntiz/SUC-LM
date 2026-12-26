#!/usr/bin/env python3
"""KL / top-1 / WikiText-2 PPL of an MLX affine-quantized qwen4_moe folder against the BF16 checkpoint, on the
16 x 512 validation protocol of the SUC1 rows (run directory of `suc compress`, calibrate + reference stages only).

    data       rebuild calibrate/data.safetensors from a compress config (same code as the calibrate stage, no
               activation statistics)
    reference  BF16 PPL + reference logits, layer-streamed (suc.pipeline.compress._stage_reference)
    score      the MLX folder's stored weights (suc.models.mlx_quant_load) against that reference, plus a short
               greedy generation to compare with the text the server produced
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from suc.config import load_compress_config  # noqa: E402
from suc.evaluation.data import load_wikitext2, tokenize  # noqa: E402
from suc.evaluation.streamed import RefLogits, streamed_quality  # noqa: E402
from suc.models.streaming import load_lazy  # noqa: E402
from suc.provenance import run_metadata, write_result  # noqa: E402


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def sha_tokens(t) -> str:
    return hashlib.sha256(np.asarray(t).astype("<i4").tobytes()).hexdigest()


def cmd_data(a) -> None:
    from suc.pipeline import compress as C

    cfg = load_compress_config(a.config)
    c = cfg.calibration
    tok = load_lazy(a.bf16)[1]
    all_docs, sources, hashes = C.load_domain_docs(tok, c.mix)
    ood = all_docs.pop("ood", [])
    parts = C.build_partitions({k: all_docs[k] for k in c.mix}, tok, seq_len=c.seq_len, mix=c.mix, seed=cfg.seed,
                               n_sequences={"calibration": c.n_calibration, "validation": c.n_validation})
    parts["ood"] = C.build_ood(ood or [], tok, seq_len=c.seq_len, n_sequences=c.n_ood, seed=cfg.seed)
    d = Path(a.run_dir) / "calibrate"
    d.mkdir(parents=True, exist_ok=True)
    out = d / "data.safetensors"
    mx.save_safetensors(str(out), {p: v["tokens"] for p, v in parts.items()})
    manifest = C.partitions_manifest(parts, sources, hashes)
    (d / "calibration.json").write_text(json.dumps(manifest, indent=1))
    print("sha256", sha_file(out), "validation[:16]", sha_tokens(parts["validation"]["tokens"][:16]))


def cmd_reference(a) -> None:
    ev = load_compress_config(a.config).eval
    run = Path(a.run_dir)
    kl_tokens = mx.load(str(run / "calibrate" / "data.safetensors"))["validation"][: ev.kl_sequences]
    model, tok = load_lazy(a.bf16)
    text, wiki_hash = load_wikitext2(ev.wikitext_split)
    ppl = tokenize(tok, text)
    d = run / "reference"
    d.mkdir(parents=True, exist_ok=True)
    r = streamed_quality(model, ppl_tokens=ppl, seq_len=ev.seq_len, max_tokens=ev.max_tokens, kl_tokens=kl_tokens,
                         chunk=ev.chunk, ref_out=d / "ref_logits.safetensors")
    rec = {"quality": {"perplexity": r["perplexity"], "kl": None}, "wikitext_split": ev.wikitext_split,
           "wikitext_hash": wiki_hash, "ppl_tokens": int(ppl.size), "ppl_tokens_sha256": sha_tokens(ppl),
           "kl_sequences": int(kl_tokens.shape[0]), "kl_seq_len": int(kl_tokens.shape[1]),
           "streaming": r["streaming"]}
    (d / "reference.json").write_text(json.dumps(rec, indent=1))
    print("BF16 PPL", r["perplexity"]["ppl"])


def cmd_score(a) -> None:
    from suc.evaluation.speed_prompts import SHORT_PROMPT
    from suc.models.mlx_quant_load import load_mlx_quantized
    from suc.models.streaming import tokenizer_dir
    from mlx_lm.utils import load_tokenizer

    cfg = load_compress_config(a.config)
    ev = cfg.eval
    run = Path(a.run_dir)
    ref = json.loads((run / "reference" / "reference.json").read_text())
    data = run / "calibrate" / "data.safetensors"
    kl_tokens = mx.load(str(data))["validation"][: ev.kl_sequences]
    model, loaded = load_mlx_quantized(a.mlx)
    tok = load_tokenizer(tokenizer_dir(a.mlx))
    text, _ = load_wikitext2(ev.wikitext_split)
    ppl = tokenize(tok, text)
    if sha_tokens(ppl) != ref["ppl_tokens_sha256"]:
        raise SystemExit("WikiText-2 tokens differ from the reference's")

    cache = model.make_cache()
    ids = tok.encode(SHORT_PROMPT, add_special_tokens=False)
    logits = model(mx.array([ids]), cache=cache)
    gen = []
    for _ in range(a.gen):
        gen.append(int(mx.argmax(logits[0, -1]).item()))
        logits = model(mx.array([[gen[-1]]]), cache=cache)
    gen_text = tok.decode(gen)
    print("generated:", repr(gen_text), flush=True)
    server = None
    if a.server_result:
        s = json.loads(Path(a.server_result).read_text())["prompts"]["short"]["runs"][-1]["text_head"]
        common = next((i for i, (x, y) in enumerate(zip(s, gen_text)) if x != y), min(len(s), len(gen_text)))
        server = {"result": Path(a.server_result).name, "common_prefix_chars": common,
                  "compared_chars": min(len(s), len(gen_text))}
        print("vs server:", server, flush=True)

    r = streamed_quality(model, ppl_tokens=ppl, seq_len=ev.seq_len, max_tokens=ev.max_tokens, kl_tokens=kl_tokens,
                         chunk=ev.chunk, ref_logits=RefLogits(run / "reference" / "ref_logits.safetensors"),
                         release=False)
    kl, p = r["kl"], r["perplexity"]
    print(f"KL {kl['kl_mean']:.4f} top-1 {kl['top1_agreement']:.4f} ce_ref {kl['ce_ref']:.5f} PPL {p['ppl']:.3f}")
    files = sorted(Path(a.mlx).expanduser().glob("*.safetensors"))
    index = Path(a.mlx).expanduser() / "model.safetensors.index.json"
    shas = {f.name: sha_file(f) for f in files}
    config = {"mlx": str(a.mlx), "run_dir": str(run), "compress_config": str(a.config), "sequences": ev.kl_sequences,
              "seq_len": cfg.calibration.seq_len, "chunk": ev.chunk}
    md = run_metadata(model=cfg.model.id, model_revision=cfg.model.revision,
                      model_hash=hashlib.sha256(json.dumps(shas, sort_keys=True).encode()).hexdigest(),
                      dataset_hash=sha_tokens(kl_tokens), seed=cfg.seed,
                      config_hash=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                      repo_dir=REPO)
    res = {"metadata": md, "kind": a.name, "config": config, "kl": kl, "perplexity": p,
           "bf16_perplexity": ref["quality"]["perplexity"], "loading": loaded, "files_sha256": shas,
           "file_bytes": sum(f.stat().st_size for f in files),
           "index_json": index.exists(),
           "greedy_short": {"text": gen_text, "server": server},
           "protocol": {"calibrate_sha256": sha_file(data), "validation16_tokens_sha256": sha_tokens(kl_tokens),
                        "ref_logits_sha256": sha_file(run / "reference" / "ref_logits.safetensors"),
                        "ppl_tokens_sha256": ref["ppl_tokens_sha256"],
                        "implementation": "SUC MLX qwen4 model class over the folder's stored quantized arrays "
                                          "(not the LM Studio runtime)"}}
    print(write_result(res, REPO / "experiments" / "results", a.name))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["data", "reference", "score"])
    ap.add_argument("--config", default=str(REPO / "experiments/configs/compress_qwen4_35b_a3b_tcq20.yaml"))
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--bf16", help="local BF16 checkpoint directory")
    ap.add_argument("--mlx", help="MLX quantized folder")
    ap.add_argument("--server-result", help="server_speed JSON whose short-prompt text is compared")
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--name", default="mlx_kl_qwen4_35b_a3b_mlx4bit")
    a = ap.parse_args()
    {"data": cmd_data, "reference": cmd_reference, "score": cmd_score}[a.command](a)


if __name__ == "__main__":
    main()
