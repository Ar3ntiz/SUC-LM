"""Page-cache tools for cold SSD measurements on macOS without sudo (no `purge`).

  page_cache.py residency FILE [--json]
      fraction of FILE's pages in the unified buffer cache: mmap + mincore(2), which reports residency without
      faulting pages in (the probe itself does not warm the file).
  page_cache.py copy SRC DST [--chunk-mb 8]
      copies SRC to DST reading and writing through descriptors with F_NOCACHE, so the copy does not populate the
      cache; sha256 of the bytes read from SRC is compared with a second F_NOCACHE read of DST. Prints the
      residency of DST afterwards. Refuses to overwrite DST.
  page_cache.py evict FILE
      fallback when residency is not ~0: mmap(MAP_SHARED) + msync(MS_INVALIDATE) asks the kernel to drop the
      file's cached pages (clean pages only; works for files we may open read-only, no privileges needed).

F_NOCACHE does not drop pages that are already cached: an F_NOCACHE read of a cached page is served from memory.
That is why a cold measurement needs a file whose pages were never cached (the copy) and a residency check.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import fcntl
import hashlib
import json
import mmap
import os
import sys
import time

F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)
MS_INVALIDATE = 0x0002
MS_SYNC = 0x0010
PROT_READ = 0x01
MAP_SHARED = 0x0001

_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
_libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_MAP_FAILED = ctypes.c_void_p(-1).value


def _open(path: str, flags: int, mode: int = 0o644) -> int:
    fd = os.open(path, flags, mode)
    if sys.platform == "darwin":
        fcntl.fcntl(fd, F_NOCACHE, 1)
    return fd


def _map(path: str):
    fd = os.open(path, os.O_RDONLY)
    size = os.fstat(fd).st_size
    addr = _libc.mmap(None, size, PROT_READ, MAP_SHARED, fd, 0)
    os.close(fd)
    if addr in (None, _MAP_FAILED):
        raise OSError(ctypes.get_errno(), f"mmap {path}")
    return addr, size


def residency(path: str) -> dict:
    addr, size = _map(path)
    try:
        page = mmap.PAGESIZE
        n = (size + page - 1) // page
        vec = ctypes.create_string_buffer(n)
        if _libc.mincore(addr, size, vec) != 0:
            raise OSError(ctypes.get_errno(), "mincore")
        resident = sum(1 for b in vec.raw if b & 1)
    finally:
        _libc.munmap(addr, size)
    return {"file": path, "bytes": size, "page": page, "pages": n, "resident_pages": resident,
            "resident_fraction": resident / n if n else 0.0, "resident_bytes": resident * page}


def evict(path: str) -> dict:
    before = residency(path)
    addr, size = _map(path)
    try:
        if _libc.msync(addr, size, MS_INVALIDATE | MS_SYNC) != 0:
            raise OSError(ctypes.get_errno(), "msync")
    finally:
        _libc.munmap(addr, size)
    return {"before": before["resident_fraction"], "after": residency(path)["resident_fraction"]}


def _hash_nocache(path: str, chunk: int) -> str:
    h = hashlib.sha256()
    fd = _open(path, os.O_RDONLY)
    try:
        while b := os.read(fd, chunk):
            h.update(b)
    finally:
        os.close(fd)
    return h.hexdigest()


def copy(src: str, dst: str, chunk: int) -> dict:
    if os.path.exists(dst):
        raise SystemExit(f"{dst} exists: refusing to overwrite")
    t0 = time.perf_counter()
    h = hashlib.sha256()
    fi = _open(src, os.O_RDONLY)
    fo = _open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    n = 0
    try:
        while b := os.read(fi, chunk):
            h.update(b)
            mv = memoryview(b)
            while mv:
                mv = mv[os.write(fo, mv):]
            n += len(b)
        os.fsync(fo)
    finally:
        os.close(fi)
        os.close(fo)
    t_copy = time.perf_counter() - t0
    src_sha = h.hexdigest()
    dst_sha = _hash_nocache(dst, chunk)
    out = {"src": src, "dst": dst, "bytes": n, "copy_s": t_copy, "src_sha256": src_sha, "dst_sha256": dst_sha,
           "match": src_sha == dst_sha, "dst_residency": residency(dst)["resident_fraction"]}
    if not out["match"]:
        raise SystemExit(json.dumps(out) + "\nchecksum mismatch")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("residency"); r.add_argument("file")
    e = sp.add_parser("evict"); e.add_argument("file")
    c = sp.add_parser("copy"); c.add_argument("src"); c.add_argument("dst"); c.add_argument("--chunk-mb", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "residency":
        out = residency(a.file)
    elif a.cmd == "evict":
        out = evict(a.file)
    else:
        out = copy(a.src, a.dst, a.chunk_mb << 20)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
