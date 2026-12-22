"""scripts/page_cache.py: F_NOCACHE copy is byte-exact, evict drops the file's cached pages (macOS only)."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="F_NOCACHE / msync MS_INVALIDATE semantics: macOS")
_spec = importlib.util.spec_from_file_location("page_cache", Path(__file__).parents[2] / "scripts" / "page_cache.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)


def test_copy_evict_residency(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    data = os.urandom((8 << 20) + 12345)                 # not a multiple of the chunk or the page size
    src.write_bytes(data)
    out = pc.copy(str(src), str(dst), 1 << 20)
    assert out["match"] and out["bytes"] == len(data) and dst.read_bytes() == data
    assert pc.residency(str(dst))["resident_fraction"] > 0.5   # just read back: cached
    ev = pc.evict(str(dst))
    assert ev["after"] < 0.01
    with pytest.raises(SystemExit):
        pc.copy(str(src), str(dst), 1 << 20)                   # never overwrites
    json.dumps(pc.residency(str(dst)))
