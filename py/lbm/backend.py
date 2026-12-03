"""Array backend, chosen with the LBM_BACKEND environment variable:

* ``numpy``: CPU, numpy arrays and the numpy `Lattice`,
* ``cupy``:  GPU, the same `Lattice` code on cupy arrays,
* ``oxide``: GPU, cupy arrays with the Rust (cuda-oxide) kernels (`lbm.oxide`).

Unset: ``cupy`` if it can be imported, else ``numpy``.
"""

import os

BACKENDS = ("numpy", "cupy", "oxide")

BACKEND = os.environ.get("LBM_BACKEND", "").strip().lower()
if not BACKEND:
    try:
        import cupy  # noqa: F401

        BACKEND = "cupy"
    except ImportError:
        BACKEND = "numpy"
if BACKEND not in BACKENDS:
    raise ValueError(f"LBM_BACKEND={BACKEND!r}, expected one of {', '.join(BACKENDS)}")

if BACKEND == "numpy":
    import numpy as xp
else:
    import cupy as xp


def to_host(a):
    """Return a NumPy array whether `a` lives on the GPU or the CPU."""
    return xp.asnumpy(a) if hasattr(xp, "asnumpy") else a


def sync():
    """Wait for queued GPU work (no-op on the CPU)."""
    if BACKEND != "numpy":
        xp.cuda.Stream.null.synchronize()
