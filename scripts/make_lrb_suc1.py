#!/usr/bin/env python3
"""SUC1 file with lrb (low-rank binary, suc.quant.lowrank_binary) tensors on chosen roles, every other tensor kept as
stored in the checkpoint: the real-model test file of the lrb path of the C++ runtime (docs/format.md §5.6).

The lrb tensors are UNTRAINED (SVD + ITQ initialisation, the L1 / QAT starting point): the file checks the runtime
(C++ vs Python bit-identity, kernels on real shapes), not quality. The default roles are every attention and MLP
projection, so that no raw projection (C++ matvec, not bit-identical to nn.Linear: cpp/README.md) blurs the check. Layer-streamed (D8): one checkpoint tensor resident
at a time; the container is written with write_suc1_streamed.

    HF_HUB_OFFLINE=1 .venv/bin/python scripts/make_lrb_suc1.py --model-dir DIR --out FILE \
        [--roles attn_q,attn_k,attn_v,attn_o,mlp_gate,mlp_up,mlp_down] [--bpw 1.0] [--paths 2] [--itq-iters 50] [--seed 12345]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import mlx.core as mx  # noqa: E402

from suc.io.hashing import model_hash, sha256_file  # noqa: E402
from suc.io.safetensors_store import SafetensorsStore  # noqa: E402
from suc.io.suc1 import SucModel, write_suc1_streamed  # noqa: E402
from suc.models.adapters import get_adapter  # noqa: E402
from suc.quant.lowrank_binary import LowRankBinaryCodec  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--model-id", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--roles", default="attn_q,attn_k,attn_v,attn_o,mlp_gate,mlp_up,mlp_down")
    ap.add_argument("--bpw", type=float, default=1.0)
    ap.add_argument("--paths", type=int, default=2)
    ap.add_argument("--itq-iters", type=int, default=50)
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()

    cfg = json.loads((a.model_dir / "config.json").read_text())
    store = SafetensorsStore.from_dir(a.model_dir)
    adapter = get_adapter(cfg)
    adapter.validate(store.names())
    roles = set(a.roles.split(","))
    specs = {s.name: s for s in adapter.linears(store.names()) if s.role in roles}
    if not specs:
        raise SystemExit(f"no tensor has a role in {sorted(roles)}")
    codec = LowRankBinaryCodec(bpw=a.bpw, paths=a.paths, rotation="itq", itq_iters=a.itq_iters)
    order = sorted(store.names())
    seeds = {n: a.seed + i for i, n in enumerate(order)}
    t0 = time.time()
    done = [0]

    def get(n: str):
        w = store.load(n)
        if n not in specs:
            return w
        e = codec.encode(w.astype(mx.float32), seed=seeds[n])
        mx.eval(*e.arrays.values())
        done[0] += 1
        if done[0] % 16 == 0:
            print(f"  {done[0]}/{len(specs)} lrb tensors, {time.time() - t0:.0f} s", flush=True)
        return e

    tj = a.model_dir / "tokenizer.json"
    tid = f"{a.model_id}@{a.revision}" + (f";tokenizer.json:sha256:{sha256_file(tj)}" if tj.exists() else "")
    meta = {"model": a.model_id, "model_revision": a.revision, "model_hash": model_hash(a.model_dir),
            "lrb": {"codec": codec.name, "roles": sorted(roles), "tensors": len(specs), "untrained": True,
                    "seed": a.seed}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_suc1_streamed(a.out, architecture=cfg, tokenizer_id=tid, names=order, get=get, metadata=meta)
    sm = SucModel.load(a.out, verify=True)
    n_lrb = sum(sm.descriptor(n)["representation_type"] == "lrb" for n in sm.names())
    print(f"wrote {a.out}: {len(sm.names())} tensors, {n_lrb} lrb ({codec.name}), {a.out.stat().st_size / 2**30:.2f} GiB, "
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
