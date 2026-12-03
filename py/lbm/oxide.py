"""Lattice backed by the cuda-oxide (Rust) kernels, loaded from PTX through CuPy.

Drop-in for `lbm.lattice.Lattice` in the samples. Build the PTX first:

    cd ../rs && ./build_ptx.sh sm_86

(this writes `rs/target/ptx/lbm_kernels_fixed.ptx`; set LBM_OXIDE_PTX to use another file).

The kernels use a structure-of-arrays layout (`f[q*n + cell]`) and fuse
streaming + collision (pull scheme, A/B buffers). This class keeps the numpy-style
AoS view (`u[..., d]`, `f[..., q]`) for the user:

* `collision(omega)` launches the fused kernel (the first call only collides),
* `streaming()` is a no-op, streaming is done by the next `collision()` launch,
* `rho` / `u` / `f` are converted lazily from the device buffers.
"""

import os
from pathlib import Path

import cupy as cp
import numpy as np

from lbm.stencil import Stencil

_DEFAULT_PTX = Path(__file__).resolve().parents[2] / "rs" / "target" / "ptx" / "lbm_kernels_fixed.ptx"
_BLOCK = 256
_module = None


def _load():
    global _module
    if _module is None:
        path = Path(os.environ.get("LBM_OXIDE_PTX", _DEFAULT_PTX))
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found; build it with `./build_ptx.sh sm_XX` in rs/"
            )
        _module = cp.RawModule(path=str(path))
    return _module


class OxideLattice:
    def __init__(self, n, stencil: Stencil, dtype=np.float64):
        self.stencil = stencil
        self.gamma = 1.4
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.float32, np.float64):
            raise ValueError("dtype must be float32 or float64")
        self._shape = tuple(n)
        self._dims = self._shape + (1,) * (3 - len(self._shape))  # nx, ny, nz
        self._n = int(np.prod(self._shape))
        q, d = stencil.q, stencil.d

        # User-facing AoS arrays, used to set up the initial condition.
        self._u = cp.zeros(self._shape + (d,), dtype=self.dtype)
        self._rho = cp.ones(self._shape, dtype=self.dtype)
        self._dirty = False

        # Device SoA buffers.
        self._fa = cp.zeros(q * self._n, dtype=self.dtype)
        self._fb = cp.zeros(q * self._n, dtype=self.dtype)
        self._rho_d = cp.zeros(self._n, dtype=self.dtype)
        self._u_d = cp.zeros(d * self._n, dtype=self.dtype)
        self._started = False

        suffix = f"d{d}q{q}_{'f32' if self.dtype == np.float32 else 'f64'}"
        mod = _load()
        self._k_eq = mod.get_function(f"equilibrium_{suffix}")
        self._k_cs = mod.get_function(f"collide_stream_{suffix}")
        self._grid = ((self._n + _BLOCK - 1) // _BLOCK,)

    # -- AoS views --------------------------------------------------------
    def _sync(self):
        if self._dirty:
            d = self.stencil.d
            self._rho = self._rho_d.reshape(self._shape)
            self._u = cp.moveaxis(self._u_d.reshape((d,) + self._shape), 0, -1)
            self._dirty = False

    @property
    def rho(self):
        self._sync()
        return self._rho

    @property
    def u(self):
        self._sync()
        return self._u

    @property
    def f(self):
        """Populations as (*shape, q). Post-collision (streaming is deferred)."""
        return cp.moveaxis(self._fa.reshape((self.stencil.q,) + self._shape), 0, -1)

    # -- Lattice API ------------------------------------------------------
    def init_data(self):
        n, d = self._n, self.stencil.d
        rho = cp.ascontiguousarray(self._rho.reshape(n), dtype=self.dtype)
        u = cp.ascontiguousarray(cp.moveaxis(self._u, -1, 0).reshape(d * n), dtype=self.dtype)
        self._k_eq(self._grid, (_BLOCK,), (rho, np.uint64(n), u, np.uint64(d * n),
                                           self._fa, np.uint64(self._fa.size)))
        self._started = False

    def collision(self, omega):
        n, d, q = self._n, self.stencil.d, self.stencil.q
        nx, ny, nz = self._dims
        self._k_cs(self._grid, (_BLOCK,), (
            self._fa, np.uint64(q * n), self._fb, np.uint64(q * n),
            self._rho_d, np.uint64(n), self._u_d, np.uint64(d * n),
            np.uint32(nx), np.uint32(ny), np.uint32(nz),
            self.dtype.type(omega), np.int32(1 if self._started else 0)))
        self._fa, self._fb = self._fb, self._fa
        self._started = True
        self._dirty = True

    def streaming(self):
        """No-op: fused into the next `collision()` launch."""
