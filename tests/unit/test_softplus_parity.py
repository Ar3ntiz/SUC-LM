"""The C++ Gated DeltaNet decay (cpp/metal/suc_qwen4_kernels.metal: q4_softplus / q4_log1p, used by q4_delta_prep for
the qwen3_5 / qwen4_exp graphs) must reproduce the Python model bit for bit:
g = exp(-exp(A_log) * nn.softplus(a + dt_bias)) in float32 (suc.models.mlx_qwen4_exp.GatedDeltaNet).

nn.softplus is mx.compile'd, and MLX's JIT kernel evaluates LogAddExp's metal::exp / metal::log as the fast
variants; the kernel helpers used precise:: before 2026-12-13, which moved g by 1 ulp in most heads of real checkpoints
(visible from the second decoded token, where the recurrent state is nonzero). This test compiles the helpers exactly
as they stand in the .metal file and compares them with the Python expression on a dense grid of inputs."""
from __future__ import annotations

import re
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

METAL = Path(__file__).resolve().parents[2] / "cpp" / "metal" / "suc_qwen4_kernels.metal"

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


def _helpers() -> str:
    src = METAL.read_text()
    out = []
    for name in ("q4_log1p", "q4_softplus"):
        m = re.search(r"inline float " + name + r"\(float x\) \{.*?\n\}", src, re.S)
        assert m, name
        out.append(m.group(0))
    return "\n".join(out)


def test_cpp_softplus_decay_matches_python():
    rng = np.random.default_rng(0)
    # a + dt_bias over the range real heads see (and beyond), plus the softplus branch edges
    x = np.concatenate([np.linspace(-30, 30, 200001, dtype=np.float32), rng.standard_normal(100000).astype(np.float32) * 4,
                        np.array([0.0, -0.0, 1e-8, -1e-8, 88.0, -88.0, 100.0, -100.0], np.float32)])
    na = -np.exp(rng.uniform(-6, 3, x.size).astype(np.float32))       # -exp(A_log)
    xm, nam = mx.array(x), mx.array(na.astype(np.float32))
    kernel = mx.fast.metal_kernel(
        name="q4_softplus_parity", input_names=["x", "na"], output_names=["sp", "g"], header=_helpers(),
        source="""
        uint i = thread_position_in_grid.x;
        float s = q4_softplus(x[i]);
        sp[i] = s;
        g[i] = metal::precise::exp(na[i] * s);
        """)
    sp, g = kernel(inputs=[xm, nam], grid=(x.size, 1, 1), threadgroup=(256, 1, 1), output_shapes=[x.shape, x.shape],
                   output_dtypes=[mx.float32, mx.float32])
    ref_sp = nn.softplus(xm)
    ref_g = mx.exp(nam * ref_sp)
    sp, g, ref_sp, ref_g = (np.array(a) for a in (sp, g, ref_sp, ref_g))
    assert (sp == ref_sp).all(), f"softplus differs at {(sp != ref_sp).sum()} of {x.size} inputs"
    assert (g == ref_g).all(), f"decay g differs at {(g != ref_g).sum()} of {x.size} inputs"
