"""LittleBit L2 latent-QAT engine: block-streamed knowledge distillation (D8) + a short end-to-end KL phase.

Block stage (`BlockQat`), for groups of `group_size` consecutive transformer blocks [a, b):
  1. teacher pass: the BF16/FP16 teacher blocks a..b-1 run on the cached TEACHER hidden state entering block a and
     write the teacher hidden states after every block of the group (disk caches, one (rows, T, d) memmap each);
  2. the group's linears are replaced by trainables (lrb latents, or VQ / TCQ trainables with fixed indices);
  3. training: input = cached STUDENT hidden state entering block a (output of the already trained student blocks),
     loss = mean over the group's blocks of ||h_k - h_k^teacher||² / ||h_k^teacher||² (the papers' intermediate
     hidden-state MSE against the teacher path), Adam, linear warm-up + cosine decay, multi-epoch over the cached
     rows, gradient checkpointing per block, gradient accumulation; a crash-safe checkpoint every `ckpt_every`
     optimizer steps (latents, scales, Adam state, step) — a kill -9 resumes at the last checkpoint and reproduces
     the uninterrupted run;
  4. student pass: the trained group writes the student hidden state entering block b;
  5. per block, the encodings (to_encoded) and, for lrb, the fp32 latents are saved; the group's caches and
     weights are released. Only one group of weights + its trainable state is ever resident.
E2E stage (`run_e2e`, models <= 8B): all blocks' trainables installed at once; loss = KL(teacher || student) on
every position + lambda * mean block hidden-state relative MSE; the trained parts are configurable (all, or the
fp16 scales only when the fp32 latents + Adam state of the whole model do not fit).
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm.models.base import create_attention_mask

from suc.analysis.fisher import _integer_indices_without_gradient
from suc.models.streaming import _release, embed, head, model_blocks
from suc.quant.codecs import Encoded
from suc.quant.tcq_scales import ScalesTcqSwitch, is_frozen_module, is_tcq
from suc.quant.latent_qat import (ScalesLrbSwitch, TrainableLowRankBinaryLinear, TrainableSwitch,
                                  trainable_from_encoded)
from suc.quant.qat_store import (ActivationCache, delete_checkpoint, dtype_name, load_checkpoint, load_encodings,
                                 save_checkpoint, save_encodings)

# A factory builds the initial trainable of a tensor: (name, reference weight, bias) -> (module, init Encoded or None)
TrainableFactory = Callable[[str, mx.array, "mx.array | None"], nn.Module]


@dataclass(frozen=True)
class QatEngineConfig:
    group_size: int = 1                 # consecutive blocks trained jointly
    epochs: float = 1.0                 # passes over the cached training rows per group
    micro_batch: int = 1                # rows (sequences) per forward/backward
    grad_accum: int = 1                 # micro-batches per optimizer step
    lr: float = 1e-4                    # Adam lr of the latents (and VQ/TCQ parameters)
    lr_scales_mult: float = 1.0         # lr multiplier of the lrb fp16 scale vectors h, g, l
    warmup_frac: float = 0.02
    min_lr_frac: float = 0.0            # cosine floor as a fraction of lr
    betas: tuple = (0.9, 0.999)
    bias_correction: bool = False       # Adam bias correction (MLX default off: first steps ~ sign-SGD at ~3x lr)
    grad_checkpoint: bool = True
    revert_worse: bool = False          # block stage: a group whose held-out loss (mean over its blocks) ends above
                                        # its initial value keeps its initial trainable state (best of the two)
    mlx_cache_gb: float = 8.0           # MLX buffer-cache ceiling (mx.set_cache_limit; numerics unchanged): unbounded,
                                        # freed buffers pile up next to the active set and a 35B MoE run swaps
    ckpt_every: int = 200               # optimizer steps between checkpoints (0 = only at group end)
    ckpt_minutes: float = 20.0          # also checkpoint when this much wall time passed (power-loss safety)
    eval_rows: int = 4                  # cached rows held out of training, used for the loss monitor
    log_every: int = 50
    hidden_loss: str = "rel"            # "rel": ||d||²/||y||² (papers); "channel": mean over channels of the
                                        # per-channel relative MSE (massive-activation channels hold > 99 % of the
                                        # hidden energy from block 2 on in Qwen3: "rel" is blind to the rest)
    seed: int = 0
    # e2e stage
    e2e_steps: int = 0
    e2e_lr: float = 1e-5
    e2e_tune: tuple = ("latents", "scales")      # lrb parts trained in e2e (("scales",) for large models)
    e2e_hidden_weight: float = 10.0               # lambda of the hidden-state MSE (papers: 10)
    e2e_micro_batch: int = 1
    e2e_grad_accum: int = 1
    e2e_window: int = 0                           # blocks trained at a time in e2e (0 = all; see run_e2e)
    e2e_window_steps: int = 50                    # optimizer steps per window turn
    e2e_eval_every: int = 0                       # targets e2e: held-out eval (as eval_before / eval_after) every N
                                                  # steps, logged and kept in log["eval_mid"] (0 = off)
    e2e_factored_experts: bool = False            # targets e2e: lrb expert stacks applied as two low-rank gather_mm
                                                  # (ScalesLrbSwitch.factors) instead of dense reconstruction
    e2e_grad_checkpoint: bool | None = None       # None = grad_checkpoint (e2e of 7-8B models needs it; the block
                                                  # stage does not)
    k_ramp: tuple = ()                            # block stage: SmoothSign k of the lrb latents ramped linearly
                                                  # (k_start, k_end) over each group's steps (rounded to integers);
                                                  # () = the fixed smoothsign_k. Backward only: the forward is sign().
    e2e_snap_margin: float = 0.0                  # before e2e: lrb latents x <- sign(x) * max(|x|, m) (signs and
                                                  # encoding unchanged); moves latents parked near 0 by the block
                                                  # stage out of the steep part of SmoothSign (m ~ 3 / k)

    def __post_init__(self) -> None:
        # YAML 1.1 reads "3e-5" as a string: coerce numeric fields, fail loudly on anything else
        for f in ("epochs", "lr", "lr_scales_mult", "warmup_frac", "min_lr_frac", "e2e_lr", "e2e_hidden_weight",
                  "e2e_snap_margin"):
            object.__setattr__(self, f, float(getattr(self, f)))
        if self.hidden_loss not in ("rel", "channel"):
            raise ValueError(f"qat engine: hidden_loss must be 'rel' or 'channel', got {self.hidden_loss!r}")
        if self.group_size < 1 or self.micro_batch < 1 or self.grad_accum < 1 or self.epochs <= 0:
            raise ValueError("qat engine: group_size, micro_batch, grad_accum >= 1 and epochs > 0")


def lr_schedule(lr: float, total: int, warmup_frac: float, min_lr_frac: float):
    warm = max(1, int(round(warmup_frac * total))) if warmup_frac > 0 else 0
    decay = optim.cosine_decay(lr, max(1, total - warm), lr * min_lr_frac)
    if warm == 0:
        return decay
    return optim.join_schedules([optim.linear_schedule(lr / warm, lr, warm), decay], [warm])


def _is_scale(path: str) -> bool:
    return path.rsplit(".", 1)[-1] in ("h", "g", "l")


def ramp_k(k_ramp: tuple, step: int, steps: int) -> float:
    """SmoothSign k at optimizer step `step` of `steps`: linear from k_ramp[0] (first step) to k_ramp[1] (last)."""
    k0, k1 = float(k_ramp[0]), float(k_ramp[1])
    return k0 + (k1 - k0) * (step / max(1, steps - 1))


def make_optimizer(cfg_lr: float, mult: float, total: int, cfg: QatEngineConfig) -> optim.Optimizer:
    sched = lr_schedule(cfg_lr, total, cfg.warmup_frac, cfg.min_lr_frac)
    bc = cfg.bias_correction
    if mult == 1.0:
        return optim.Adam(learning_rate=sched, betas=list(cfg.betas), bias_correction=bc)
    sched_s = lr_schedule(cfg_lr * mult, total, cfg.warmup_frac, cfg.min_lr_frac)
    return optim.MultiOptimizer([optim.Adam(learning_rate=sched_s, betas=list(cfg.betas), bias_correction=bc),
                                 optim.Adam(learning_rate=sched, betas=list(cfg.betas), bias_correction=bc)],
                                [lambda path, _w: _is_scale(path)])


_EXPERT_ROW = re.compile(r"^(.*)\.experts\.(\d+)\.(\w+)\.weight$")


def split_expert_rows(names: list[str]) -> tuple[list[str], dict[str, dict[int, str]]]:
    """(dense names, {stack "<p>.switch_mlp.<proj>.weight": {expert index: expert row name}}) of SUC-namespace names
    ("<p>.experts.<e>.<proj>.weight" = one expert of an mlx-lm SwitchLinear stack)."""
    dense, stacks = [], {}
    for n in names:
        m = _EXPERT_ROW.match(n)
        if m is None:
            dense.append(n)
        else:
            stacks.setdefault(f"{m.group(1)}.switch_mlp.{m.group(3)}.weight", {})[int(m.group(2))] = n
    return dense, stacks


def _parent(root: nn.Module, name: str) -> tuple[nn.Module, str]:
    """(holder module, attribute) of a checkpoint linear name "a.b.3.c.weight" relative to root."""
    *path, attr, _ = name.split(".")
    cur = root
    for p in path:
        cur = cur[int(p)] if isinstance(cur, list) else cur[p]
    return cur, attr


class _Group(nn.Module):
    def __init__(self, blocks: list[nn.Module]) -> None:
        super().__init__()
        self.blocks = blocks


def _rel_mse(out: mx.array, y: mx.array, kind: str = "rel") -> mx.array:
    d = out.astype(mx.float32) - y.astype(mx.float32)
    yf = y.astype(mx.float32)
    if kind == "channel":
        axes = tuple(range(d.ndim - 1))
        num, den = mx.sum(d * d, axis=axes), mx.sum(yf * yf, axis=axes)
        return mx.mean(num / mx.maximum(den, 1e-6 * mx.mean(den) + 1e-30))
    return mx.sum(d * d) / mx.maximum(mx.sum(yf * yf), 1e-30)


def _trainable_state(t: nn.Module) -> tuple[dict[str, mx.array], dict]:
    """Arrays + JSON meta that rebuild a trainable exactly (lrb: latent_state; others: init encoding + params)."""
    if isinstance(t, TrainableLowRankBinaryLinear):
        s = t.latent_state()
        arrays = {k: mx.array(s[k]) for k in ("u", "v", "h", "g", "l", "l_scale")}
        return arrays, {"kind": "lrb", "params": s["params"], "codec": s["codec"], "k": t._k,
                        "estimator": t._estimator}
    e = t._enc
    arrays = {f"enc.{k}": v for k, v in e.arrays.items()}
    arrays.update({f"param.{k}": v for k, v in tree_flatten(t.parameters()) if k != "bias"})
    return arrays, {"kind": "encoded", "codec": e.codec, "shape": list(e.shape), "params": e.params,
                    "enc_keys": sorted(e.arrays), "residual": type(e).__name__ == "_ResidualEncoded"}


def _trainable_from_state(arrays: dict[str, mx.array], meta: dict, bias, kw: dict) -> nn.Module:
    if meta["kind"] == "lrb":
        st = {k: np.array(arrays[k]) for k in ("u", "v", "h", "g", "l", "l_scale")}
        st.update(params=meta["params"], codec=meta["codec"])
        kw = {"k": meta.get("k", 100.0), "estimator": meta.get("estimator", "smoothsign"), **kw}
        return TrainableLowRankBinaryLinear.from_latents(st, bias, **kw)
    from suc.quant.residual import _ResidualEncoded
    cls = _ResidualEncoded if meta["residual"] else Encoded
    e = cls(meta["codec"], tuple(meta["shape"]), meta["params"], {k: arrays[f"enc.{k}"] for k in meta["enc_keys"]})
    t = trainable_from_encoded(e, bias)
    t.update(tree_unflatten([(k[len("param."):], v) for k, v in arrays.items() if k.startswith("param.")]))
    return t


# ------------------------------------------------------------------------------------------------ block stage

def _switches(installed: dict) -> dict[str, TrainableSwitch]:
    """{stack name: TrainableSwitch} among installed trainables."""
    out = {}
    for n, (parent, attr, _lin, _t) in installed.items():
        sw = parent[attr]
        if isinstance(sw, TrainableSwitch):
            out[".".join(n.split(".experts.")[0:1]) + ".switch_mlp." + n.rsplit(".", 2)[-2]] = sw
    return out


def _coverage(switches: dict[str, TrainableSwitch], prev: dict | None) -> dict:
    """Per-stack routed token-slot counts during training (added to `prev`, a previous checkpoint's counts):
    per-expert list plus min / median / max and the number of experts never routed."""
    out = {}
    for name, sw in switches.items():
        c = sw.counts.astype(np.int64)
        if prev and name in prev:
            c = c + np.asarray(prev[name]["per_expert"], np.int64)
        out[name] = {"per_expert": c.tolist(), "min": int(c.min()), "median": float(np.median(c)),
                     "max": int(c.max()), "never_routed": int((c == 0).sum()), "total": int(c.sum())}
    return out


class BlockQat:
    """Block-streamed KD over a lazily loaded model (module docstring).

    names_of(i): checkpoint linear names of block i to train ("model.layers.i.….weight", dense nn.Linear only);
    factory(name, w_ref, bias) -> the initial trainable module; tokens: (N, T) int numpy array / memmap (training rows;
    the last cfg.eval_rows rows are held out for the loss monitor); work_dir: caches, checkpoints, block results.
    on_checkpoint(info) is called after every checkpoint (tests use it to kill the process).
    """

    def __init__(self, model: nn.Module, names_of: Callable[[int], list[str]], factory: TrainableFactory,
                 tokens: np.ndarray, cfg: QatEngineConfig, work_dir: str | Path, *,
                 trainable_kw: dict | None = None, on_checkpoint: Callable[[dict], None] | None = None,
                 log: Callable[[str], None] = print) -> None:
        self.model, self.names_of, self.factory, self.cfg = model, names_of, factory, cfg
        self.tokens = tokens
        self.work = Path(work_dir)
        self.cache_dir, self.ckpt_dir, self.res_dir = self.work / "cache", self.work / "ckpt", self.work / "blocks"
        self.kw = dict(trainable_kw or {})
        self.on_checkpoint, self.log = on_checkpoint, log
        self.blocks = model_blocks(model)
        self.n_blocks = len(self.blocks)
        g = cfg.group_size
        self.groups = [(a, min(a + g, self.n_blocks)) for a in range(0, self.n_blocks, g)]
        n = tokens.shape[0]
        if n <= cfg.eval_rows:
            raise ValueError(f"need more than eval_rows={cfg.eval_rows} token rows, got {n}")
        self.train_rows = n - cfg.eval_rows
        self.eval_idx = list(range(self.train_rows, n))
        self.T = int(tokens.shape[1])
        self.stats: dict = {"groups": {}}
        self._last_ckpt = time.time()
        # models whose block state carries pass-through channels (qwen4 n-gram rows after the hc streams): the
        # loss covers the streams only
        self._width = getattr(getattr(model, "text", None), "stream_width", None)

    # -------------------------------------------------------------------- paths
    def _cache(self, kind: str, i: int) -> Path:
        if i == 0:
            return self.cache_dir / "emb_0.bin"
        return self.cache_dir / f"{kind}_{i}.bin"

    def _result(self, i: int) -> Path:
        return self.res_dir / f"block_{i:03d}"

    def block_done(self, i: int) -> bool:
        return (self.res_dir / f"block_{i:03d}.json").exists()

    def _mask(self, x):
        return create_attention_mask(x, None)

    def _cut(self, x):
        return x if self._width is None else x[..., : self._width]

    # -------------------------------------------------------------------- passes
    def _hidden_dtype(self) -> str:
        return dtype_name(embed(self.model, mx.array(np.asarray(self.tokens[:1, :2]))).dtype)

    def _embed_pass(self) -> None:
        p = self._cache("x", 0)
        if ActivationCache.is_done(p):
            return
        t0 = time.time()
        n, d = self.tokens.shape[0], None
        c = None
        for s in range(0, n, self.cfg.micro_batch):
            x = embed(self.model, mx.array(np.asarray(self.tokens[s:s + self.cfg.micro_batch]).astype(np.int32)))
            if c is None:
                d = int(x.shape[-1])
                c = ActivationCache.create(p, (n, self.T, d), dtype_name(x.dtype))
            c.write(s, x)
        c.finish()
        self.log(f"[qat] embed pass {n} rows {time.time() - t0:.1f}s")

    def _forward_pass(self, src: Path, blocks: range, dst: dict[int, Path], tag: str) -> None:
        """Run blocks (no grad) on cache src; write the hidden state after block k to dst[k+1] where given."""
        if all(ActivationCache.is_done(p) for p in dst.values()):
            return
        t0 = time.time()
        inp = ActivationCache.open(src)
        outs = {k: ActivationCache.create(p, inp.shape, inp.dtype) for k, p in dst.items()}
        mb = self.cfg.micro_batch
        for s in range(0, inp.shape[0], mb):
            x = inp.read(slice(s, s + mb))
            mask = self._mask(x)
            for k in blocks:
                x = self.blocks[k](x, mask)
                if k + 1 in outs:
                    outs[k + 1].write(s, x)
        for c in outs.values():
            c.finish()
        self.log(f"[qat] {tag} pass blocks {blocks.start}..{blocks.stop - 1}: {inp.shape[0]} rows "
                 f"{time.time() - t0:.1f}s")

    # -------------------------------------------------------------------- install / save
    def _install(self, a: int, b: int, state: tuple | None) -> dict[str, tuple]:
        """Replace the block linears by trainables. MoE expert rows ("<p>.experts.<e>.<proj>.weight") are grouped
        per SwitchLinear stack (all experts required) and installed as one TrainableSwitch; installed[row] then
        holds (stack parent, stack attr, original stack, expert trainable)."""
        installed = {}
        arrays, meta = state if state is not None else ({}, {})

        def build(n, w, bias):
            if state is not None and n in meta["trainables"]:     # frozen modules are not saved: from the factory
                sub = {k[len(n) + 2:]: v for k, v in arrays.items() if k.startswith(n + "::")}
                return _trainable_from_state(sub, meta["trainables"][n], bias, self.kw)
            return self.factory(n, w, bias)

        for i in range(a, b):
            dense, stacks = split_expert_rows(self.names_of(i))
            for n in dense:
                parent, attr = _parent(self.model, n)
                lin = parent[attr]
                bias = lin.get("bias") if isinstance(lin, nn.Module) else None
                t = build(n, lin.weight, bias)
                parent[attr] = t
                installed[n] = (parent, attr, lin, t)
            for sname, rows in stacks.items():
                parent, attr = _parent(self.model, sname)
                lin = parent[attr]
                n_exp = int(lin.weight.shape[0])
                if sorted(rows) != list(range(n_exp)):
                    raise ValueError(f"{sname}: latent QAT needs all {n_exp} experts of the stack, got {len(rows)}")
                if "bias" in lin:
                    raise ValueError(f"{sname}: expert biases are not supported")
                names = [rows[e] for e in range(n_exp)]
                experts = [build(n, lin.weight[e], None) for e, n in enumerate(names)]
                parent[attr] = TrainableSwitch(experts, names, compute_dtype=self.kw.get("compute_dtype",
                                                                                          mx.float32))
                for n, t in zip(names, experts):
                    installed[n] = (parent, attr, lin, t)
        return installed

    def _state_arrays(self, installed: dict) -> tuple[dict, dict]:
        arrays, metas = {}, {}
        for n, (*_, t) in installed.items():
            if is_frozen_module(t):
                continue
            a, m = _trainable_state(t)
            arrays.update({f"{n}::{k}": v for k, v in a.items()})
            metas[n] = m
        return arrays, metas

    def _save_blocks(self, a: int, b: int, installed: dict, entry: dict) -> None:
        self.res_dir.mkdir(parents=True, exist_ok=True)
        for i in range(a, b):
            names = [n for n in self.names_of(i) if not is_frozen_module(installed[n][3])]
            enc = {n: installed[n][3].to_encoded() for n in names}
            lat_arrays, lat_meta = {}, {}
            for n in names:
                arr, m = _trainable_state(installed[n][3])
                lat_arrays.update({f"@{n}::{k}": v for k, v in arr.items()})
                lat_meta[n] = m
            save_encodings(self._result(i), enc, lat_arrays, {"trainables": lat_meta, "block": i,
                                                               "group": [a, b], "log": entry})

    # -------------------------------------------------------------------- training
    def _order(self, group_idx: int, total_micro: int) -> list[int]:
        rng = np.random.default_rng(self.cfg.seed + 1000 * group_idx)
        out: list[int] = []
        while len(out) < total_micro * self.cfg.micro_batch:
            out += rng.permutation(self.train_rows).tolist()
        mb = self.cfg.micro_batch
        return [out[j * mb:(j + 1) * mb] for j in range(total_micro)]

    def _group_loss_fn(self, grp: _Group, gc: bool):
        fns = [nn.utils.checkpoint(blk) if gc else blk for blk in grp.blocks]

        def loss_fn(x, ys):
            mask = self._mask(x)
            tot = 0.0
            for f, y in zip(fns, ys):
                x = f(x, mask)
                tot = tot + _rel_mse(self._cut(x), self._cut(y), self.cfg.hidden_loss)
            return tot / len(ys)
        return loss_fn

    def _eval_loss(self, grp: _Group, stu: ActivationCache, teas: list[ActivationCache]) -> list[float]:
        """Held-out loss per block of the group (mean over eval micro-batches, cfg.hidden_loss)."""
        tot = [0.0] * len(teas)
        nb = 0
        for s in range(0, len(self.eval_idx), self.cfg.micro_batch):
            rows = self.eval_idx[s:s + self.cfg.micro_batch]
            x = stu.read(rows)
            mask = self._mask(x)
            for k, (blk, tc) in enumerate(zip(grp.blocks, teas)):
                x = blk(x, mask)
                v = _rel_mse(self._cut(x), self._cut(tc.read(rows)), self.cfg.hidden_loss)
                mx.eval(v, x)
                tot[k] += v.item()
            nb += 1
        return [t / max(nb, 1) for t in tot]

    def _train_group(self, gi: int, a: int, b: int) -> dict:
        cfg = self.cfg
        tag = f"group_{gi:03d}"
        ck = load_checkpoint(self.ckpt_dir, tag)
        installed = self._install(a, b, (ck[0], ck[1]) if ck is not None else None)
        grp = _Group(self.blocks[a:b])
        grp.freeze()
        for *_, t in installed.values():
            t.activate()
        stu = ActivationCache.open(self._cache("stu", a))
        teas = [ActivationCache.open(self._cache("tea", k)) for k in range(a + 1, b + 1)]
        micro_total = max(1, int(math.ceil(cfg.epochs * self.train_rows / cfg.micro_batch)))
        steps = max(1, micro_total // cfg.grad_accum)
        order = self._order(gi, steps * cfg.grad_accum)
        opt = make_optimizer(cfg.lr, cfg.lr_scales_mult, steps, cfg)
        entry = {"blocks": [a, b], "steps": steps, "micro_batches": steps * cfg.grad_accum,
                 "tokens_per_step": cfg.micro_batch * cfg.grad_accum * self.T, "tensors": len(installed)}
        start = 0
        if ck is not None:
            arrays, meta = ck
            start = int(meta["step"])
            opt.init(grp.trainable_parameters())
            opt.state = tree_unflatten([(k[len("opt::"):], v) for k, v in arrays.items() if k.startswith("opt::")])
            entry.update(meta["entry"])
            entry["resumed_at"] = entry.get("resumed_at", []) + [start]
            self.log(f"[qat] {tag}: resumed at step {start}/{steps}")
        else:
            entry["loss_init"] = self._eval_loss(grp, stu, teas)
            self._checkpoint(tag, installed, opt, 0, entry, grp)
        init_tag = f"{tag}_init"
        if cfg.revert_worse and tree_flatten(grp.trainable_parameters()) and \
                load_checkpoint(self.ckpt_dir, init_tag) is None:
            # the initial trainable state, kept until the group ends (the group checkpoint is overwritten);
            # on a resume past step 0 it was saved by the first attempt
            save_checkpoint(self.ckpt_dir, init_tag, dict(tree_flatten(grp.trainable_parameters())), {"step": 0})
        if not tree_flatten(grp.trainable_parameters()):
            # every selected tensor is frozen (e.g. a dense GLM block with no tcq tensor in the scales-only
            # stage): nothing to train, but the student output still goes through the frozen modules
            steps = start
            entry["steps"] = 0
            entry["no_trainables"] = True
        vg = nn.value_and_grad(grp, self._group_loss_fn(grp, cfg.grad_checkpoint))
        switches = _switches(installed)
        for sw in switches.values():
            sw.counts[:] = 0
            sw.counting = True
        t_train, toks, run_loss, run_n = 0.0, 0, 0.0, 0
        lrb_t = [t for *_, t in installed.values() if isinstance(t, TrainableLowRankBinaryLinear)]
        if cfg.k_ramp and len(cfg.k_ramp) != 2:
            raise ValueError(f"k_ramp: (k_start, k_end), got {cfg.k_ramp}")
        for step in range(start, steps):
            if cfg.k_ramp and lrb_t:
                k = float(round(ramp_k(cfg.k_ramp, step, steps)))
                for t in lrb_t:
                    t._k = k
            t0 = time.perf_counter()
            acc = None
            for m in range(cfg.grad_accum):
                rows = order[step * cfg.grad_accum + m]
                x = stu.read(rows)
                ys = [tc.read(rows) for tc in teas]
                loss, g = vg(x, ys)
                acc = g if acc is None else tree_map(mx.add, acc, g)
                mx.eval(acc, loss)
                run_loss += loss.item()
                run_n += 1
            if cfg.grad_accum > 1:
                acc = tree_map(lambda v: v / cfg.grad_accum, acc)
            opt.update(grp, acc)
            mx.eval(grp.trainable_parameters(), opt.state)
            dt = time.perf_counter() - t0
            t_train += dt
            toks += cfg.micro_batch * cfg.grad_accum * self.T
            done = step + 1
            if cfg.log_every and done % cfg.log_every == 0:
                self.log(f"[qat] {tag} step {done}/{steps} loss {run_loss / run_n:.5f} "
                         f"{toks / max(t_train, 1e-9):.0f} tok/s {mx.get_active_memory() / 2**30:.0f}+{mx.get_cache_memory() / 2**30:.0f} GiB")
                entry.setdefault("loss_curve", []).append([done, run_loss / run_n])
                run_loss, run_n = 0.0, 0
            due = (cfg.ckpt_every and done % cfg.ckpt_every == 0) or \
                (cfg.ckpt_minutes and time.time() - self._last_ckpt > 60 * cfg.ckpt_minutes)
            if due and done < steps:
                entry["train_seconds"] = entry.get("train_seconds", 0.0) + t_train
                entry["train_tokens"] = entry.get("train_tokens", 0) + toks
                t_train, toks = 0.0, 0
                if switches:
                    entry["expert_coverage"] = _coverage(switches, entry.get("expert_coverage"))
                    for sw in switches.values():
                        sw.counts[:] = 0
                self._checkpoint(tag, installed, opt, done, entry, grp)
        entry["train_seconds"] = entry.get("train_seconds", 0.0) + t_train
        entry["train_tokens"] = entry.get("train_tokens", 0) + toks
        if switches:
            entry["expert_coverage"] = _coverage(switches, entry.get("expert_coverage"))
            for sw in switches.values():
                sw.counting = False
        entry["tokens_per_s"] = entry["train_tokens"] / max(entry["train_seconds"], 1e-9)
        entry["block_tokens_per_s"] = entry["tokens_per_s"] * (b - a)
        entry["loss_final"] = self._eval_loss(grp, stu, teas)
        if cfg.revert_worse:
            ck0 = load_checkpoint(self.ckpt_dir, init_tag)
            if ck0 is not None and sum(entry["loss_final"]) > sum(entry["loss_init"]):
                grp.update(tree_unflatten(list(ck0[0].items())))
                mx.eval(grp.trainable_parameters())
                entry["reverted"] = True
                entry["loss_trained"] = entry["loss_final"]
                entry["loss_final"] = self._eval_loss(grp, stu, teas)
                self.log(f"[qat] {tag}: held-out loss rose {entry['loss_init']} -> {entry['loss_trained']}: "
                         f"initial state kept")
            delete_checkpoint(self.ckpt_dir, init_tag)
        entry["peak_memory_bytes"] = int(mx.get_peak_memory())
        self._installed = installed
        return entry

    def _checkpoint(self, tag: str, installed: dict, opt, step: int, entry: dict, grp) -> None:
        arrays, metas = self._state_arrays(installed)
        if step > 0:
            arrays.update({f"opt::{k}": v for k, v in tree_flatten(opt.state)})
        save_checkpoint(self.ckpt_dir, tag, arrays, {"step": step, "trainables": metas, "entry": entry})
        self._last_ckpt = time.time()
        if self.on_checkpoint is not None:
            self.on_checkpoint({"tag": tag, "step": step})

    # -------------------------------------------------------------------- driver
    def run(self) -> dict:
        t_start = time.time()
        mx.reset_peak_memory()
        self._embed_pass()
        last = max((gi for gi, (a, b) in enumerate(self.groups) if any(self.names_of(i) for i in range(a, b))),
                   default=-1)
        with _integer_indices_without_gradient():
            for gi, (a, b) in enumerate(self.groups):
                if gi > last:            # nothing left to train (block-stage probes on a few layers)
                    break
                if not any(self.names_of(i) for i in range(a, b)) and \
                        not any(self.names_of(i) for i in range(0, a)):
                    # nothing trained up to here: the student state after the group is the teacher's
                    self._forward_pass(self._cache("tea", a), range(a, b),
                                       {k: self._cache("tea", k) for k in range(a + 1, b + 1)}, "teacher")
                    src, dst = self._cache("tea", b), self._cache("stu", b)
                    if not ActivationCache.is_done(dst):
                        dst.unlink(missing_ok=True)
                        os.link(src, dst)
                        shutil.copyfile(ActivationCache.meta_path(src), ActivationCache.meta_path(dst))
                    self._release(a, b)
                    ActivationCache.delete(self._cache("stu", a))
                    ActivationCache.delete(self._cache("tea", a))
                    for k in range(a + 1, b):
                        ActivationCache.delete(self._cache("tea", k))
                    mx.clear_cache()
                    continue
                # done, and its student output is either cached or no longer needed (every later block done too:
                # finished groups delete their input caches, so a rerun after a crash past the block stage must
                # not retrain from group 0)
                if all(self.block_done(i) for i in range(a, b)) and \
                        (all(self.block_done(i) for i in range(b, self.n_blocks))
                         or ActivationCache.is_done(self._cache("stu", b))):
                    meta = json.loads((self.res_dir / f"block_{a:03d}.json").read_text())["meta"]
                    self.stats["groups"][gi] = meta["log"]
                    self._release(a, b)
                    continue
                t0 = time.time()
                self._forward_pass(self._cache("tea", a), range(a, b),
                                   {k: self._cache("tea", k) for k in range(a + 1, b + 1)}, "teacher")
                entry = self._train_group(gi, a, b)
                installed = self._installed
                if b < self.n_blocks:
                    self._forward_pass(self._cache("stu", a), range(a, b), {b: self._cache("stu", b)}, "student")
                entry["seconds"] = time.time() - t0
                self._save_blocks(a, b, installed, entry)
                delete_checkpoint(self.ckpt_dir, f"group_{gi:03d}")
                self.stats["groups"][gi] = entry
                self.log(f"[qat] group {gi} blocks {a}..{b - 1}: loss {entry.get('loss_init')} -> "
                         f"{entry['loss_final']} ({entry['seconds']:.0f}s, {entry['tokens_per_s']:.0f} tok/s)")
                for n, (parent, attr, lin, t) in installed.items():
                    parent[attr] = lin
                del installed, self._installed
                self._release(a, b)
                # this group's inputs (the shared embedding cache for group 0) and intermediate teacher states
                ActivationCache.delete(self._cache("stu", a))
                ActivationCache.delete(self._cache("tea", a))
                for k in range(a + 1, b):
                    ActivationCache.delete(self._cache("tea", k))
                mx.clear_cache()
        if all(self.block_done(i) for i in range(self.n_blocks)):
            ActivationCache.delete(self._cache("tea", self.n_blocks))
            ActivationCache.delete(self._cache("x", 0))
        self.stats["seconds"] = time.time() - t_start
        self.stats["peak_memory_bytes"] = int(mx.get_peak_memory())
        return self.stats

    def _release(self, a: int, b: int) -> None:
        for i in range(a, b):
            _release(self.blocks[i])

    def encodings(self) -> tuple[dict[str, Encoded], dict]:
        """({name: Encoded}, {name: trainable state arrays + meta}) of every finished block."""
        return load_block_results(self.res_dir, self.n_blocks)


def load_block_results(res_dir: Path, n_blocks: int) -> tuple[dict[str, Encoded], dict]:
    """Block-stage results (BlockQat res_dir) -> ({name: Encoded}, {name: (state arrays, meta)})."""
    enc, lat = {}, {}
    for i in range(n_blocks):
        got = load_encodings(Path(res_dir) / f"block_{i:03d}")
        if got is None:
            continue
        e, extra, meta = got
        enc.update(e)
        for n, m in meta["trainables"].items():
            lat[n] = ({k[len(n) + 3:]: v for k, v in extra.items() if k.startswith(f"@{n}::")}, m)
    return enc, lat


# ------------------------------------------------------------------------------------------------ e2e stage

def _forward_hidden(model: nn.Module, tokens: mx.array, gc: bool) -> tuple[mx.array, list[mx.array]]:
    h = embed(model, tokens)
    mask = create_attention_mask(h, None)
    hs = []
    for blk in model_blocks(model):
        h = (nn.utils.checkpoint(blk) if gc else blk)(h, mask)
        hs.append(h)
    return head(model, h), hs


def _kl(logits_q: mx.array, logits_t: mx.array) -> mx.array:
    lt = nn.log_softmax(logits_t.astype(mx.float32), axis=-1)
    lq = nn.log_softmax(logits_q.astype(mx.float32), axis=-1)
    return mx.mean(mx.sum(mx.exp(lt) * (lt - lq), axis=-1))


def install_trainables(model: nn.Module, states: dict[str, tuple[dict, dict]], kw: dict | None = None,
                       tune: tuple[str, ...] | None = None) -> dict[str, tuple]:
    """Replace each named linear by its trainable rebuilt from (arrays, meta) (BlockQat.encodings()[1])."""
    installed = {}
    for n, (arrays, meta) in states.items():
        parent, attr = _parent(model, n)
        lin = parent[attr]
        bias = lin.get("bias") if isinstance(lin, nn.Module) else None
        k = dict(kw or {})
        if tune is not None and meta["kind"] == "lrb":
            k["tune"] = tune
        t = _trainable_from_state(arrays, meta, bias, k)
        parent[attr] = t
        installed[n] = (parent, attr, lin, t)
    return installed


def snap_latents(installed: dict[str, tuple], margin: float) -> dict:
    """lrb latents x <- sign(x) * max(|x|, margin), sign(0) = +1 as in smooth_sign / pack_signs: the hard-sign
    forward and the encoding are unchanged. Returns {name: fraction of latent entries moved}."""
    moved = {}
    for n, (*_, t) in installed.items():
        if not isinstance(t, TrainableLowRankBinaryLinear):
            continue
        cnt = tot = 0
        for key in ("u", "v"):
            x = getattr(t, key)
            small = mx.abs(x) < margin
            cnt, tot = cnt + int(mx.sum(small).item()), tot + x.size
            setattr(t, key, mx.where(small, mx.where(x >= 0, margin, -margin).astype(x.dtype), x))
        moved[n] = cnt / max(1, tot)
    return moved


def _set_step(opt, step: int) -> None:
    for o in getattr(opt, "optimizers", [opt]):
        o.state["step"] = mx.array(step, mx.uint64)


def _block_of(name: str) -> int:
    parts = name.split(".")
    for i, p in enumerate(parts[:-1]):
        if p == "layers" and parts[i + 1].isdigit():
            return int(parts[i + 1])
    raise ValueError(f"cannot find the block index of {name!r}")


def run_e2e(student: nn.Module, teacher: nn.Module, states: dict[str, tuple[dict, dict]], tokens: np.ndarray,
            cfg: QatEngineConfig, work_dir: str | Path, *, trainable_kw: dict | None = None,
            on_checkpoint: Callable[[dict], None] | None = None, log: Callable[[str], None] = print
            ) -> tuple[dict[str, Encoded], dict[str, tuple[dict, dict]], dict]:
    """End-to-end phase: KL(teacher || student) + lambda * mean block hidden-state rel. MSE, Adam with warm-up +
    cosine over the global step count, checkpoint/resume as the block stage.

    Block windows (cfg.e2e_window > 0): the loss is always end-to-end, but only the trainables of one window of
    e2e_window consecutive blocks receive gradients at a time; windows take turns every e2e_window_steps steps. The
    Adam state of the inactive windows lives on disk (written at every switch, which is also a checkpoint), so the
    resident training state is all latents (fp32) + one window's gradients and Adam moments: what lets the e2e phase
    of 7-8B models fit next to the teacher in 128 GB. e2e_window = 0: all blocks at once (one window).
    Returns (encodings, trainable states, log)."""
    work = Path(work_dir)
    ckdir, tag = work / "ckpt", "e2e"
    t_start = time.time()
    mx.reset_peak_memory()
    ck = load_checkpoint(ckdir, tag)
    if ck is not None:
        arrays, meta = ck
        states = {n: ({k[len(n) + 2:]: v for k, v in arrays.items() if k.startswith(n + "::")}, m)
                  for n, m in meta["trainables"].items()}
    installed = install_trainables(student, states, trainable_kw, tuple(cfg.e2e_tune))
    snapped = None
    if ck is None and cfg.e2e_snap_margin > 0:
        mv = snap_latents(installed, cfg.e2e_snap_margin)
        snapped = {"median": float(np.median(list(mv.values()))), "max": float(max(mv.values()))}
        log(f"[qat] e2e: snapped latents to |x| >= {cfg.e2e_snap_margin}: median {snapped['median']:.4f} moved")
    n_blocks = len(model_blocks(student))
    w = cfg.e2e_window if cfg.e2e_window > 0 else n_blocks
    windows = [(a, min(a + w, n_blocks)) for a in range(0, n_blocks, w)]
    win_names = [[n for n in installed if a <= _block_of(n) < b] for a, b in windows]
    n = tokens.shape[0]
    train_rows, eval_idx = n - cfg.eval_rows, list(range(n - cfg.eval_rows, n))
    mb = cfg.e2e_micro_batch
    steps = max(1, cfg.e2e_steps)
    wsteps = max(1, cfg.e2e_window_steps) if len(windows) > 1 else steps
    rng = np.random.default_rng(cfg.seed + 7)
    order: list[int] = []
    while len(order) < steps * cfg.e2e_grad_accum * mb:
        order += rng.permutation(train_rows).tolist()
    lam = cfg.e2e_hidden_weight
    gc = cfg.grad_checkpoint if cfg.e2e_grad_checkpoint is None else bool(cfg.e2e_grad_checkpoint)

    def activate(wi: int) -> None:
        student.freeze()
        for nm in win_names[wi]:
            installed[nm][3].activate()

    def new_opt():
        return make_optimizer(cfg.e2e_lr, cfg.lr_scales_mult, steps, cfg)

    def teacher_out(tok):
        lt, ht = _forward_hidden(teacher, tok, False)
        return mx.stop_gradient(lt), [mx.stop_gradient(h) for h in ht]

    def loss_fn(tok, lt, ht):
        lq, hq = _forward_hidden(student, tok, gc)
        kl = _kl(lq, lt)
        hid = sum(_rel_mse(a, b, cfg.hidden_loss) for a, b in zip(hq, ht)) / len(ht)
        return kl + lam * hid, (kl, hid)

    def evaluate() -> dict:
        kl_s = hid_s = 0.0
        for s in range(0, len(eval_idx), mb):
            tok = mx.array(np.asarray(tokens[eval_idx[s:s + mb]]).astype(np.int32))
            lt, ht = teacher_out(tok)
            _, (kl, hid) = loss_fn(tok, lt, ht)
            mx.eval(kl, hid)
            kl_s, hid_s = kl_s + kl.item(), hid_s + hid.item()
        k = max(1, math.ceil(len(eval_idx) / mb))
        return {"kl": kl_s / k, "hidden_rel_mse": hid_s / k}

    def opt_tag(wi: int) -> str:
        return f"e2e_opt_w{wi:02d}"

    def load_opt(wi: int, arrays: dict | None = None):
        opt = new_opt()
        activate(wi)
        src = arrays
        if src is None:
            got = load_checkpoint(ckdir, opt_tag(wi))
            src = got[0] if got is not None else None
        if src is not None and any(k.startswith("opt::") for k in src):
            opt.init(student.trainable_parameters())
            opt.state = tree_unflatten([(k[5:], v) for k, v in src.items() if k.startswith("opt::")])
        return opt

    entry: dict = {"steps": steps, "tokens_per_step": mb * cfg.e2e_grad_accum * tokens.shape[1],
                   "tune": list(cfg.e2e_tune), "hidden_weight": lam, "windows": windows,
                   "window_steps": wsteps if len(windows) > 1 else None, "snap_margin": cfg.e2e_snap_margin,
                   "snapped_fraction": snapped}
    start = 0
    with _integer_indices_without_gradient():
        if ck is not None:
            start = int(ck[1]["step"])
            entry.update(ck[1]["entry"])
            entry["resumed_at"] = entry.get("resumed_at", []) + [start]
            log(f"[qat] e2e: resumed at step {start}/{steps}")
        else:
            entry["eval_before"] = evaluate()
        cur = (start // wsteps) % len(windows)
        opt = load_opt(cur, ck[0] if ck is not None else None)
        vg = nn.value_and_grad(student, lambda tok, lt, ht: loss_fn(tok, lt, ht)[0])
        last_ck = time.time()

        def save(step):
            nonlocal last_ck
            arrays, metas = {}, {}
            for nm, (*_, t) in installed.items():
                a, m = _trainable_state(t)
                arrays.update({f"{nm}::{k}": v for k, v in a.items()})
                metas[nm] = m
            arrays.update({f"opt::{k}": v for k, v in tree_flatten(opt.state)})
            save_checkpoint(ckdir, tag, arrays, {"step": step, "trainables": metas, "entry": entry})
            last_ck = time.time()
            if on_checkpoint is not None:
                on_checkpoint({"tag": tag, "step": step})

        t_train, toks, run, rn = 0.0, 0, 0.0, 0
        for step in range(start, steps if cfg.e2e_steps > 0 else 0):
            wi = (step // wsteps) % len(windows)
            if wi != cur:                           # window switch: park the old Adam state, checkpoint
                save_checkpoint(ckdir, opt_tag(cur), {f"opt::{k}": v for k, v in tree_flatten(opt.state)},
                                {"step": step})
                opt = load_opt(wi)
                cur = wi
                vg = nn.value_and_grad(student, lambda tok, lt, ht: loss_fn(tok, lt, ht)[0])
                save(step)
            _set_step(opt, step)                    # global lr schedule across windows
            t0 = time.perf_counter()
            acc = None
            for m in range(cfg.e2e_grad_accum):
                j = (step * cfg.e2e_grad_accum + m) * mb
                tok = mx.array(np.asarray(tokens[sorted(order[j:j + mb])]).astype(np.int32))
                lt, ht = teacher_out(tok)
                mx.eval(lt, ht)
                loss, g = vg(tok, lt, ht)
                acc = g if acc is None else tree_map(mx.add, acc, g)
                mx.eval(acc, loss)
                run, rn = run + loss.item(), rn + 1
            if cfg.e2e_grad_accum > 1:
                acc = tree_map(lambda v: v / cfg.e2e_grad_accum, acc)
            opt.update(student, acc)
            mx.eval(student.trainable_parameters(), opt.state)
            t_train += time.perf_counter() - t0
            toks += entry["tokens_per_step"]
            done = step + 1
            if cfg.log_every and done % cfg.log_every == 0:
                log(f"[qat] e2e step {done}/{steps} (window {cur}) loss {run / rn:.5f} {toks / t_train:.0f} tok/s")
                entry.setdefault("loss_curve", []).append([done, run / rn])
                run, rn = 0.0, 0
            due = (cfg.ckpt_every and done % cfg.ckpt_every == 0) or \
                (cfg.ckpt_minutes and time.time() - last_ck > 60 * cfg.ckpt_minutes)
            if due and done < steps:
                entry["train_seconds"] = entry.get("train_seconds", 0.0) + t_train
                entry["train_tokens"] = entry.get("train_tokens", 0) + toks
                t_train, toks = 0.0, 0
                save(done)
        entry["train_seconds"] = entry.get("train_seconds", 0.0) + t_train
        entry["train_tokens"] = entry.get("train_tokens", 0) + toks
        entry["tokens_per_s"] = entry["train_tokens"] / max(entry["train_seconds"], 1e-9)
        entry["eval_after"] = evaluate()
    out_states, enc = {}, {}
    for nm, (parent, attr, lin, t) in installed.items():
        enc[nm] = t.to_encoded()
        a, m = _trainable_state(t)
        out_states[nm] = (a, m)
        parent[attr] = lin
    entry["seconds"] = time.time() - t_start
    entry["peak_memory_bytes"] = int(mx.get_peak_memory())
    return enc, out_states, entry


def decode_encoding(e: Encoded) -> mx.array:
    """Float32 dense weight of any encoding the engine produces."""
    if e.codec.startswith("lrb"):
        from suc.quant.lowrank_binary import decode_lrb
        return decode_lrb(e)
    if is_frozen(e):
        return e.arrays["weight"].astype(mx.float32)
    return mx.stop_gradient(trainable_from_encoded(e).weight())


FROZEN_CODEC = "frozen"


def frozen_encoding(w: mx.array, stored_bits: int | None = None) -> Encoded:
    """A tensor kept FIXED at a given dense weight (e.g. a VQ / affine tensor of a SUC1 student, decoded): installed
    as a plain weight, never trained, decoded as itself; bits() = stored_bits (its size in the file) when given."""
    return Encoded(FROZEN_CODEC, tuple(int(x) for x in w.shape),
                   {} if stored_bits is None else {"stored_bits": int(stored_bits)}, {"weight": w})


def is_frozen(e: Encoded) -> bool:
    return e.codec == FROZEN_CODEC


def set_decoded(model: nn.Module, encodings: dict[str, Encoded], dtype: mx.Dtype | None = None) -> None:
    """Write decode(e) of every encoding into the model's dense linears (evaluation with reconstructed weights);
    MoE expert rows are written into their SwitchLinear stack (experts without an encoding keep their weights)."""
    dense, stacks = split_expert_rows(list(encodings))
    for n in dense:
        parent, attr = _parent(model, n)
        lin = parent[attr]
        w = decode_encoding(encodings[n]).astype(dtype or lin.weight.dtype)
        lin.weight = w
        mx.eval(w)
    for sname, rows in stacks.items():
        parent, attr = _parent(model, sname)
        lin = parent[attr]
        dt = dtype or lin.weight.dtype
        ws = [decode_encoding(encodings[rows[e]]).astype(dt) if e in rows else lin.weight[e]
              for e in range(int(lin.weight.shape[0]))]
        w = mx.stack(ws)
        mx.eval(w)
        lin.weight = w


# ------------------------------------------------------------------------------------------------ e2e from stored
# teacher targets (models whose teacher and student do not fit together: L6, Qwen4-35B-A3B and larger)

def install_encoded(model: nn.Module, encodings: dict[str, Encoded], kw: dict | None = None) -> dict[str, tuple]:
    """Replace each encoded linear by its signs/indices-fixed trainable (lrb -> ScalesLrbLinear: scales only;
    tcq -> TrainableTcqLinear, packed tcq / tcq + residual -> ScalesTcqLinear / ScalesTcqSwitch: row scales only;
    frozen encodings -> their dense weight, not trained; ...); MoE expert rows as one TrainableSwitch per stack. Returns installed (as
    BlockQat._install)."""
    kw = dict(kw or {})
    cdt = kw.get("compute_dtype", mx.float32)
    installed = {}
    frozen = [n for n, e in encodings.items() if is_frozen(e)]
    if frozen:                                   # fixed dense weights (not trainables): written in place
        set_decoded(model, {n: encodings[n] for n in frozen})
    dense, stacks = split_expert_rows([n for n in encodings if not is_frozen(encodings[n])])
    for n in dense:
        parent, attr = _parent(model, n)
        lin = parent[attr]
        bias = lin.get("bias") if isinstance(lin, nn.Module) else None
        t = trainable_from_encoded(encodings[n], bias, compute_dtype=cdt)
        parent[attr] = t
        installed[n] = (parent, attr, lin, t)
    for sname, rows in stacks.items():
        parent, attr = _parent(model, sname)
        lin = parent[attr]
        n_exp = int(lin.weight.shape[0])
        if sorted(rows) != list(range(n_exp)):
            raise ValueError(f"{sname}: needs all {n_exp} experts, got {len(rows)}")
        names = [rows[e] for e in range(n_exp)]
        encs = [encodings[n] for n in names]
        if all(e.codec.startswith("lrb") for e in encs):      # stacked scales: 3 arrays per stack (Metal buffer limit)
            sw = ScalesLrbSwitch(encs, names, compute_dtype=cdt, factored=bool(kw.get("factored_experts")))
            parent[attr] = sw
            for e, n in enumerate(names):
                installed[n] = (parent, attr, lin, sw.expert(e))
            continue
        if all(is_tcq(e) and ("packed_words" in e.arrays or e.params.get("base_codec")) for e in encs):
            sw = ScalesTcqSwitch(encs, names, compute_dtype=cdt)       # stacked row scales, streams fixed
            parent[attr] = sw
            for e, n in enumerate(names):
                installed[n] = (parent, attr, lin, sw.expert(e))
            continue
        experts = [trainable_from_encoded(e, compute_dtype=cdt) for e in encs]
        parent[attr] = TrainableSwitch(experts, names, compute_dtype=cdt)
        for n, t in zip(names, experts):
            installed[n] = (parent, attr, lin, t)
    return installed


def build_teacher_targets(teacher: nn.Module, tokens: np.ndarray, out_dir: str | Path, *, top_k: int = 256,
                          hidden_blocks: tuple[int, ...] = (), micro_batch: int = 1,
                          log: Callable[[str], None] = print) -> dict:
    """Layer-streamed (D8) teacher pass over `tokens` (N, T): per row the top_k log-probabilities (fp32) and their
    token ids plus the log of the remaining probability mass, and the block outputs of `hidden_blocks` (activation
    caches, stream width only when the model has pass-through channels). Skipped when targets.json exists."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    done = out / "targets.json"
    if done.exists():
        return json.loads(done.read_text())
    n, T = tokens.shape
    blocks = model_blocks(teacher)
    width = getattr(getattr(teacher, "text", None), "stream_width", None)
    t0 = time.time()
    cur = out / "h_cur.bin"
    nxt = out / "h_next.bin"
    c = None
    for s in range(0, n, micro_batch):
        x = embed(teacher, mx.array(np.asarray(tokens[s:s + micro_batch]).astype(np.int32)))
        if c is None:
            c = ActivationCache.create(cur, (n, T, int(x.shape[-1])), dtype_name(x.dtype))
        c.write(s, x)
    c.finish()
    for k, blk in enumerate(blocks):
        src = ActivationCache.open(cur)
        dst = ActivationCache.create(nxt, src.shape, src.dtype)
        keep = None
        if k in hidden_blocks:
            w = width or src.shape[2]
            keep = ActivationCache.create(out / f"hid_{k:03d}.bin", (n, T, w), src.dtype)
        for s in range(0, n, micro_batch):
            x = src.read(slice(s, s + micro_batch))
            y = blk(x, create_attention_mask(x, None))
            mx.eval(y)
            dst.write(s, y)
            if keep is not None:
                keep.write(s, y[..., : keep.shape[2]])
        dst.finish()
        if keep is not None:
            keep.finish()
        _release(blk)
        mx.clear_cache()
        ActivationCache.delete(cur)
        nxt.rename(cur)
        ActivationCache.meta_path(nxt).rename(ActivationCache.meta_path(cur))
        log(f"[qat] teacher targets: block {k} ({time.time() - t0:.0f}s)")
    src = ActivationCache.open(cur)
    lp = np.lib.format.open_memmap(out / "topk_logp.npy", mode="w+", dtype=np.float32, shape=(n, T, top_k))
    ix = np.lib.format.open_memmap(out / "topk_idx.npy", mode="w+", dtype=np.int32, shape=(n, T, top_k))
    tail = np.lib.format.open_memmap(out / "tail_logp.npy", mode="w+", dtype=np.float32, shape=(n, T))
    for s in range(0, n, micro_batch):
        x = src.read(slice(s, s + micro_batch))
        for t in range(0, T, TARGETS_HEAD_CHUNK):     # token chunks: full-vocab fp32 logits of long rows OOM a 16 GB Mac
            xt = x[:, t:t + TARGETS_HEAD_CHUNK]
            ls = nn.log_softmax(head(teacher, xt).astype(mx.float32), axis=-1)
            idx = mx.argpartition(-ls, kth=top_k - 1, axis=-1)[..., :top_k]
            v = mx.take_along_axis(ls, idx, axis=-1)
            rest = mx.log(mx.maximum(1.0 - mx.sum(mx.exp(v), axis=-1), 1e-12))
            mx.eval(v, idx, rest)
            te = t + xt.shape[1]
            lp[s:s + x.shape[0], t:te] = np.array(v)
            ix[s:s + x.shape[0], t:te] = np.array(idx).astype(np.int32)
            tail[s:s + x.shape[0], t:te] = np.array(rest)
    for a in (lp, ix, tail):
        a.flush()
    ActivationCache.delete(cur)
    info = {"rows": n, "seq_len": T, "top_k": top_k, "hidden_blocks": list(hidden_blocks), "width": width,
            "seconds": time.time() - t0}
    done.write_text(json.dumps(info))
    log(f"[qat] teacher targets done ({info['seconds']:.0f}s)")
    return info


def _kl_topk(logits_q: mx.array, lp_t: mx.array, idx_t: mx.array, tail_t: mx.array) -> mx.array:
    """KL(teacher || student) with the teacher stored as top-k log-probs + the log tail mass: exact on the top-k,
    the tail treated as one outcome (student tail = 1 - its mass on the teacher's top-k)."""
    lq = nn.log_softmax(logits_q.astype(mx.float32), axis=-1)
    lq_k = mx.take_along_axis(lq, idx_t, axis=-1)
    head_kl = mx.sum(mx.exp(lp_t) * (lp_t - lq_k), axis=-1)
    q_tail = mx.log(mx.maximum(1.0 - mx.sum(mx.exp(lq_k), axis=-1), 1e-12))
    return mx.mean(head_kl + mx.exp(tail_t) * (tail_t - q_tail))


TARGETS_HEAD_CHUNK = 1024  # tokens per head chunk when building teacher targets (per-token ops)
E2E_HEAD_CHUNK = 256     # tokens per head chunk in run_e2e_targets' backward


def run_e2e_targets(student: nn.Module, installed: dict, targets_dir: str | Path, tokens: np.ndarray,
                    cfg: QatEngineConfig, work_dir: str | Path, *, extra: tuple = (),
                    on_checkpoint: Callable[[dict], None] | None = None,
                    log: Callable[[str], None] = print) -> tuple[dict[str, Encoded], dict]:
    """e2e against stored teacher targets (build_teacher_targets): KL on the top-k + λ x mean rel. MSE of the
    stored block outputs; only the student is resident (trainables of `installed`, e.g. install_encoded's
    scales-only modules); Adam with warm-up + cosine; checkpoints hold the trainable parameters + Adam state only
    (resume needs the same installed encodings). Returns ({name: Encoded}, log).

    `extra`: further token buckets [(targets_dir, tokens (N_b, T_b))] of other row lengths (QAT corpus v2: reasoning /
    long-context rows, e.g. cut into 8192-token windows). Every row of every bucket is used once per pass: bucket 0
    in batches of e2e_micro_batch rows (its last eval_rows rows held out, as without extra), bucket b in batches of
    max(1, e2e_micro_batch * T_0 // T_b) rows (same tokens per step when T_b divides it), all batches shuffled
    together (seed), cycled to e2e_steps — a pass is len(schedule) steps (entry["schedule_len"]). Needs
    e2e_grad_accum 1. Without extra the row order is the original one (unchanged results)."""
    def _open(tdir: Path):
        inf = json.loads((tdir / "targets.json").read_text())
        return (inf, np.load(tdir / "topk_logp.npy", mmap_mode="r"), np.load(tdir / "topk_idx.npy", mmap_mode="r"),
                np.load(tdir / "tail_logp.npy", mmap_mode="r"),
                {k: ActivationCache.open(tdir / f"hid_{k:03d}.bin") for k in inf["hidden_blocks"]})
    buckets = [(Path(targets_dir), tokens)] + [(Path(d), t) for d, t in extra]
    opened = [_open(d) for d, _ in buckets]
    for (inf, *_), (d, t) in zip(opened, buckets):
        if inf["rows"] != t.shape[0] or inf["seq_len"] != t.shape[1] or \
                inf["hidden_blocks"] != opened[0][0]["hidden_blocks"] or inf["top_k"] != opened[0][0]["top_k"]:
            raise ValueError(f"targets {d}: {inf} do not match tokens {t.shape} / bucket 0")
    info, lp, ix, tail, hid = opened[0]

    def use(b: int) -> None:            # loss_fn / vg read the current bucket's targets through these names
        nonlocal info, lp, ix, tail, hid
        info, lp, ix, tail, hid = opened[b]
    width = info.get("width")
    work = Path(work_dir)
    ckdir, tag = work / "ckpt", "e2e_targets"
    t_start = time.time()
    mx.reset_peak_memory()
    student.freeze()
    for *_, t in installed.values():
        t.activate()
    n = tokens.shape[0]
    train_rows, eval_idx = n - cfg.eval_rows, list(range(n - cfg.eval_rows, n))
    mb, steps = cfg.e2e_micro_batch, max(1, cfg.e2e_steps)
    rng = np.random.default_rng(cfg.seed + 7)
    order: list[int] = []
    sched: list[tuple[int, list[int]]] = []
    if extra:
        if cfg.e2e_grad_accum != 1:
            raise ValueError("run_e2e_targets with extra buckets needs e2e_grad_accum 1")
        T0 = tokens.shape[1]
        for b, (_, t) in enumerate(buckets):
            rows_b = rng.permutation(train_rows if b == 0 else t.shape[0]).tolist()
            mbb = mb if b == 0 else max(1, mb * T0 // t.shape[1])
            sched += [(b, sorted(rows_b[i:i + mbb])) for i in range(0, len(rows_b), mbb)]
        sched = [sched[i] for i in rng.permutation(len(sched))]
    else:
        while len(order) < steps * cfg.e2e_grad_accum * mb:
            order += rng.permutation(train_rows).tolist()
    lam = cfg.e2e_hidden_weight if hid else 0.0
    gc = cfg.grad_checkpoint if cfg.e2e_grad_checkpoint is None else bool(cfg.e2e_grad_checkpoint)
    blocks = model_blocks(student)
    fns = [nn.utils.checkpoint(b) if gc else b for b in blocks]

    def loss_fn(tok, rows):
        h = embed(student, tok)
        mask = create_attention_mask(h, None)
        hs = 0.0
        for k, f in enumerate(fns):
            h = f(h, mask)
            mx.eval(h)                        # forward only (evaluation): one block of intermediates at a time
            if k in hid:
                y = hid[k].read(rows)
                hs = hs + _rel_mse(h[..., : y.shape[-1]], y, cfg.hidden_loss)
        kl = _kl_topk(head(student, h), mx.array(np.asarray(lp[rows])), mx.array(np.asarray(ix[rows])),
                      mx.array(np.asarray(tail[rows])))
        hid_m = hs / max(1, len(hid)) if hid else mx.array(0.0)
        return kl + lam * hid_m, (kl, hid_m)

    # Block-wise backprop (bounded memory): a lazy graph over all blocks, even with nn.utils.checkpoint, lets MLX
    # schedule several blocks' recomputation (dense MoE expert weights, ~GBs each) at once — the 35B student was
    # killed at the first step. Here the forward stores the block inputs, then the cotangent goes back one block at
    # a time (mx.vjp of block k w.r.t. its trainables and its input, evaluated before block k-1). Same gradient as
    # nn.value_and_grad of loss_fn (unit test).
    full_key = {id(v): k for k, v in tree_flatten(student.trainable_parameters())}
    blk_keys = []
    for b in blocks:
        kv = tree_flatten(b.trainable_parameters())
        blk_keys.append(([k for k, _ in kv], [full_key[id(v)] for _, v in kv]))
    lw = lam / max(1, len(hid))
    head_chunk = E2E_HEAD_CHUNK

    def vg(tok, rows):
        h = embed(student, tok)
        mask = create_attention_mask(h, None)
        xs = []
        for b in blocks:
            xs.append(h)
            h = b(h, mask)
            mx.eval(h)
        ys = {k: hid[k].read(rows) for k in hid}
        lpt, ixt, tlt = (mx.array(np.asarray(a[rows])) for a in (lp, ix, tail))
        n_last = len(blocks) - 1

        # head in token chunks, each evaluated on its own: logits (T, vocab ~250k) and their gradient in one
        # command buffer trip the macOS GPU watchdog ("Impacting Interactivity") and cost GBs
        T_ = h.shape[1]
        loss, gs = 0.0, []
        for c in range(0, T_, head_chunk):
            sl = slice(c, min(c + head_chunk, T_))
            frac = (sl.stop - sl.start) / T_

            def top(hh, sl=sl, frac=frac):
                return frac * _kl_topk(head(student, hh), lpt[:, sl], ixt[:, sl], tlt[:, sl])
            v, gc_ = mx.value_and_grad(top)(h[:, sl])
            mx.eval(v, gc_)
            loss, gs = loss + v, gs + [gc_]
        g = mx.concatenate(gs, axis=1) if len(gs) > 1 else gs[0]
        if n_last in ys:
            y = ys[n_last]
            v, gh = mx.value_and_grad(lambda x: _rel_mse(x[..., : y.shape[-1]], y, cfg.hidden_loss))(h)
            g = g + lw * gh
            loss = loss + lw * v
        mx.eval(loss, g)
        hid_loss = 0.0
        grads = []
        for k in range(n_last, -1, -1):
            b, (lkeys, fkeys) = blocks[k], blk_keys[k]
            p0 = [v for _, v in tree_flatten(b.trainable_parameters())]

            def f(*args, b=b, lkeys=lkeys):
                b.update(tree_unflatten(list(zip(lkeys, args[:-1]))))
                return b(args[-1], mask)
            _, vj = mx.vjp(f, p0 + [xs[k]], [g])
            gp, gx = vj[:-1], vj[-1]
            b.update(tree_unflatten(list(zip(lkeys, p0))))
            if k - 1 in ys:
                y = ys[k - 1]
                hv, hg = mx.value_and_grad(lambda x: _rel_mse(x[..., : y.shape[-1]], y, cfg.hidden_loss))(xs[k])
                gx = gx + lw * hg
                hid_loss = hid_loss + lw * hv
            mx.eval(gp, gx)
            grads += list(zip(fkeys, gp))
            g = gx
            xs[k] = None
        return loss + hid_loss, tree_unflatten(grads)

    def evaluate() -> dict:
        kl_s = hid_s = 0.0
        k = 0
        for s in range(0, len(eval_idx), mb):
            rows = eval_idx[s:s + mb]
            tok = mx.array(np.asarray(tokens[rows]).astype(np.int32))
            _, (kl, hm) = loss_fn(tok, rows)
            mx.eval(kl, hm)
            kl_s, hid_s, k = kl_s + kl.item(), hid_s + float(hm.item()), k + 1
        return {"kl_topk": kl_s / max(1, k), "hidden_rel_mse": hid_s / max(1, k)}

    opt = make_optimizer(cfg.e2e_lr, cfg.lr_scales_mult, steps, cfg)
    entry: dict = {"steps": steps, "tokens_per_step": mb * cfg.e2e_grad_accum * tokens.shape[1], "teacher": "targets",
                   "top_k": info["top_k"], "hidden_blocks": info["hidden_blocks"], "hidden_weight": lam,
                   "grad_checkpoint": gc}
    if extra:
        entry["buckets"] = [{"targets": str(d), "rows": int(t.shape[0]), "seq_len": int(t.shape[1]),
                             "batches": sum(1 for b2, _ in sched if b2 == b)} for b, (d, t) in enumerate(buckets)]
        entry["schedule_len"] = len(sched)
    start = 0
    ck = load_checkpoint(ckdir, tag)
    with _integer_indices_without_gradient():
        if ck is not None:
            arrays, meta = ck
            student.update(tree_unflatten([(k[3:], v) for k, v in arrays.items() if k.startswith("pm:")]))
            opt.init(student.trainable_parameters())
            opt.state = tree_unflatten([(k[4:], v) for k, v in arrays.items() if k.startswith("opt:")])
            start = int(meta["step"])
            entry.update(meta["entry"])
            entry["resumed_at"] = entry.get("resumed_at", []) + [start]
            if entry.get("steps") != steps:     # resumed with a new step budget (lr schedule over the new total)
                entry["steps_changed"] = entry.get("steps_changed", []) + [[start, entry.get("steps"), steps]]
                entry["steps"] = steps
            log(f"[qat] e2e (targets): resumed at step {start}/{steps}")
        else:
            entry["eval_before"] = evaluate()
            log(f"[qat] e2e (targets) before: {entry['eval_before']} peak {mx.get_peak_memory() / 2**30:.0f} GiB")
        last_ck = time.time()

        def save(step):
            nonlocal last_ck
            arrays = {f"pm:{k}": v for k, v in tree_flatten(student.trainable_parameters())}
            arrays.update({f"opt:{k}": v for k, v in tree_flatten(opt.state)})
            save_checkpoint(ckdir, tag, arrays, {"step": step, "entry": entry})
            last_ck = time.time()
            if on_checkpoint is not None:
                on_checkpoint({"tag": tag, "step": step})

        t_train, toks, run, rn = 0.0, 0, 0.0, 0
        for step in range(start, steps):
            _set_step(opt, step)
            t0 = time.perf_counter()
            acc = None
            for m in range(cfg.e2e_grad_accum):
                if sched:
                    b, rows = sched[step % len(sched)]
                    use(b)
                    tok = mx.array(np.asarray(buckets[b][1][rows]).astype(np.int32))
                else:
                    j = (step * cfg.e2e_grad_accum + m) * mb
                    rows = sorted(order[j:j + mb])
                    tok = mx.array(np.asarray(tokens[rows]).astype(np.int32))
                loss, g = vg(tok, rows)
                toks += tok.size
                acc = g if acc is None else tree_map(mx.add, acc, g)
                mx.eval(acc, loss)
                run, rn = run + loss.item(), rn + 1
            if cfg.e2e_grad_accum > 1:
                acc = tree_map(lambda v: v / cfg.e2e_grad_accum, acc)
            opt.update(student, acc)
            mx.eval(student.trainable_parameters(), opt.state)
            t_train += time.perf_counter() - t0
            done = step + 1
            if cfg.log_every and done % cfg.log_every == 0:
                log(f"[qat] e2e (targets) step {done}/{steps} loss {run / rn:.5f} {toks / max(t_train, 1e-9):.0f} tok/s"
                    f" {mx.get_active_memory() / 2**30:.0f}+{mx.get_cache_memory() / 2**30:.0f} GiB")
                entry.setdefault("loss_curve", []).append([done, run / rn])
                run, rn = 0.0, 0
            if cfg.e2e_eval_every and done % cfg.e2e_eval_every == 0 and done < steps:
                use(0)
                ev = evaluate()
                entry.setdefault("eval_mid", []).append([done, ev])
                log(f"[qat] e2e (targets) eval at step {done}/{steps}: {ev}")
            due = (cfg.ckpt_every and done % cfg.ckpt_every == 0) or \
                (cfg.ckpt_minutes and time.time() - last_ck > 60 * cfg.ckpt_minutes)
            if due and done < steps:
                entry["train_seconds"] = entry.get("train_seconds", 0.0) + t_train
                entry["train_tokens"] = entry.get("train_tokens", 0) + toks
                t_train, toks = 0.0, 0
                save(done)
        entry["train_seconds"] = entry.get("train_seconds", 0.0) + t_train
        entry["train_tokens"] = entry.get("train_tokens", 0) + toks
        entry["tokens_per_s"] = entry["train_tokens"] / max(entry["train_seconds"], 1e-9)
        use(0)
        entry["eval_after"] = evaluate()
    entry["seconds"] = time.time() - t_start
    entry["peak_memory_bytes"] = int(mx.get_peak_memory())
    enc = {nm: t.to_encoded() for nm, (*_, t) in installed.items()}
    delete_checkpoint(ckdir, tag)
    return enc, entry
