"""One-off GPU warm-up, so that the timed loop does not include JIT compilation.

CuPy compiles its elementwise kernels on first use (per dtype and ndim), loads
cuBLAS lazily, and the oxide backend loads its PTX module on first use. Run a few
steps on a tiny lattice of the same stencil before starting the clock.
The CPU (numpy) backend has nothing to warm up.
"""

from lbm.backend import BACKEND, sync
from lbm.lattice import Lattice


def warmup(stencil, n=8, steps=3):
    if BACKEND == "numpy":
        return
    lattice = Lattice((n,) * stencil.d, stencil)
    lattice.init_data()
    for _ in range(steps):
        lattice.collision(1.0)
        lattice.streaming()
    # Read back the macroscopic fields, as the samples do for output.
    lattice.rho, lattice.u
    sync()
