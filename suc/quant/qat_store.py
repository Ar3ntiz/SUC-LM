"""LittleBit L2 QAT engine storage: disk activation caches and crash-safe checkpoints (D8, unattended runs).

ActivationCache: (rows, T, d) hidden states of one block boundary as a raw 16-bit memmap (fp16 or bf16 bits) plus a
sidecar JSON; `done` is written only after the data is flushed, so a pass killed half-way is recomputed on resume.

Checkpoints: arrays in a step-named safetensors file, then an atomically replaced JSON pointer (os.replace after
fsync); older array files are deleted only after the pointer moved. A kill -9 at any instant leaves either the old
or the new checkpoint readable.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np

_DT = {"float16": mx.float16, "bfloat16": mx.bfloat16, "float32": mx.float32}
_RAW = {"float16": (np.uint16, mx.uint16), "bfloat16": (np.uint16, mx.uint16), "float32": (np.uint32, mx.uint32)}


def _fsync_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def dtype_name(dt: mx.Dtype) -> str:
    for k, v in _DT.items():
        if v == dt:
            return k
    raise ValueError(f"activation cache supports float16 / bfloat16 / float32, got {dt}")


class ActivationCache:
    def __init__(self, path: Path, shape: tuple[int, int, int], dtype: str, mode: str = "r") -> None:
        self.path, self.shape, self.dtype = Path(path), tuple(shape), dtype
        self.mm = np.memmap(self.path, dtype=_RAW[dtype][0], mode=mode, shape=self.shape)

    @staticmethod
    def meta_path(path: Path) -> Path:
        return Path(str(path) + ".json")

    @classmethod
    def is_done(cls, path: Path) -> bool:
        m = cls.meta_path(path)
        return m.exists() and json.loads(m.read_text()).get("done", False) and Path(path).exists()

    @classmethod
    def create(cls, path: Path, shape, dtype: str) -> "ActivationCache":
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cls.meta_path(path).unlink(missing_ok=True)
        c = cls(path, shape, dtype, mode="w+")
        return c

    @classmethod
    def open(cls, path: Path) -> "ActivationCache":
        m = json.loads(cls.meta_path(path).read_text())
        return cls(path, tuple(m["shape"]), m["dtype"], mode="r")

    def write(self, start: int, x: mx.array) -> None:
        x = x.astype(_DT[self.dtype])
        mx.eval(x)
        self.mm[start:start + x.shape[0]] = np.array(x.view(_RAW[self.dtype][1]))

    def finish(self) -> None:
        self.mm.flush()
        _fsync_write(self.meta_path(self.path), json.dumps({"shape": list(self.shape), "dtype": self.dtype,
                                                             "done": True}))
        self.mm = np.memmap(self.path, dtype=_RAW[self.dtype][0], mode="r", shape=self.shape)

    def read(self, rows) -> mx.array:
        a = np.ascontiguousarray(self.mm[np.sort(np.asarray(rows))] if not isinstance(rows, slice) else self.mm[rows])
        return mx.array(a).view(_DT[self.dtype])

    @classmethod
    def delete(cls, path: Path) -> None:
        cls.meta_path(path).unlink(missing_ok=True)
        Path(path).unlink(missing_ok=True)


# ------------------------------------------------------------------------------------------------ checkpoints

def save_checkpoint(directory: Path, tag: str, arrays: dict[str, mx.array], meta: dict) -> None:
    """arrays -> <tag>.<step>.safetensors, then <tag>.json -> {meta, file} atomically; drop the previous file."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    ptr = directory / f"{tag}.json"
    old = json.loads(ptr.read_text())["file"] if ptr.exists() else None
    fname = f"{tag}.{meta.get('step', 0)}.safetensors"
    tmp = directory / (fname + ".tmp.safetensors")
    mx.save_safetensors(str(tmp), arrays)
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    os.replace(tmp, directory / fname)
    _fsync_write(ptr, json.dumps({"meta": meta, "file": fname}, default=_json_default))
    if old and old != fname:
        (directory / old).unlink(missing_ok=True)


def load_checkpoint(directory: Path, tag: str) -> tuple[dict[str, mx.array], dict] | None:
    ptr = Path(directory) / f"{tag}.json"
    if not ptr.exists():
        return None
    d = json.loads(ptr.read_text())
    return mx.load(str(Path(directory) / d["file"])), d["meta"]


def delete_checkpoint(directory: Path, tag: str) -> None:
    ptr = Path(directory) / f"{tag}.json"
    if ptr.exists():
        (Path(directory) / json.loads(ptr.read_text())["file"]).unlink(missing_ok=True)
        ptr.unlink()


# ------------------------------------------------------------------------------------------------ encodings

def save_encodings(path: Path, encodings: dict, extra_arrays: dict | None = None, extra_meta: dict | None = None
                   ) -> None:
    """{name: Encoded} (+ arrays such as lrb latents) -> one safetensors + json, written crash-safely."""
    if any(not k.startswith("@") for k in (extra_arrays or {})):
        raise ValueError("extra array keys must start with '@'")
    arrays, meta = dict(extra_arrays or {}), {"encodings": {}, **(extra_meta or {})}
    for n, e in encodings.items():
        meta["encodings"][n] = {"codec": e.codec, "shape": list(e.shape), "params": e.params,
                                "keys": sorted(e.arrays)}
        for k, a in e.arrays.items():
            arrays[f"{n}::{k}"] = a
    save_checkpoint(Path(path).parent, Path(path).name, arrays, meta)


def load_encodings(path: Path) -> tuple[dict, dict, dict] | None:
    """-> ({name: Encoded}, extra arrays, meta) or None."""
    from suc.quant.codecs import Encoded
    got = load_checkpoint(Path(path).parent, Path(path).name)
    if got is None:
        return None
    arrays, meta = got
    from suc.quant.residual import _ResidualEncoded
    enc = {}
    for n, m in meta["encodings"].items():
        cls = _ResidualEncoded if "base_codec" in m["params"] else Encoded      # bits() / base() of residual codecs
        enc[n] = cls(m["codec"], tuple(m["shape"]), m["params"], {k: arrays[f"{n}::{k}"] for k in m["keys"]})
    extra = {k: v for k, v in arrays.items() if k.startswith("@")}
    return enc, extra, meta
