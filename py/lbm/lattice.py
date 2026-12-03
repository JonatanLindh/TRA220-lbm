from lbm.backend import xp
from lbm.constants import inv_cs2, inv_cs4
from lbm.stencil import Stencil


class Lattice:
    def __init__(self, n, stencil: Stencil):
        self.stencil = stencil
        self.f = xp.zeros((n + (stencil.q,)), dtype=xp.float64)
        self.u = xp.zeros((n + (stencil.d,)), dtype=xp.float64)
        self.rho = xp.ones(n, dtype=xp.float64)
        self.gamma = 1.4
        # Host copies (for Python loops / roll shifts) and device copies (for math)
        self._c_host = stencil.c
        self._w_host = stencil.w
        self._c = xp.asarray(stencil.c)
        self._w = xp.asarray(stencil.w)

        d = stencil.d
        idx = []
        for a in range(d):
            shape = [1] * d + [1]
            shape[a] = n[a]
            ar = xp.arange(n[a]).reshape(shape)  # (.., n_a, .., 1)
            idx.append((ar - self._c[:, a]) % n[a])  # broadcasts with (q,) on last axis
        iq = xp.arange(stencil.q).reshape([1] * d + [stencil.q])
        self._gather = (*idx, iq)

        self._c = self._c.astype(xp.float64)

    def init_data(self):
        self.f = self.feq()

    def print_f(self):
        if self.stencil.d == 2:
            for j in range(self.f.shape[1]):
                for i in range(self.f.shape[0]):
                    ff = [f"{self.f[i, j, iq]}" for iq in range(self.stencil.q)]
                    print(f"[{i}, {j}] {ff}")
        elif self.stencil.d == 3:
            for k in range(self.f.shape[2]):
                for j in range(self.f.shape[1]):
                    for i in range(self.f.shape[0]):
                        ff = [f"{self.f[i, j, k, iq]}" for iq in range(self.stencil.q)]
                        print(f"[{i}, {j}, {k}] {ff}")

    def streaming(self):
        self.f = self.f[self._gather]

    def density(self):
        self.rho = xp.sum(self.f, axis=self.f.ndim - 1)

    def velocity(self):
        self.u[...] = (self.f @ self._c) / self.rho[..., None]

    def collision(self, omega):
        self.density()
        self.velocity()
        self.f -= omega * (self.f - self.feq())

    def feq(self):
        uc = self.u @ self._c.T  # (..., q)
        uu = xp.sum(self.u**2, axis=-1, keepdims=True)  # (..., 1)
        return (
            self._w[None, ...]
            * self.rho[..., None]
            * (1.0 + inv_cs2 * uc + 0.5 * inv_cs4 * uc**2 - 0.5 * inv_cs2 * uu)
        )


# LBM_BACKEND=oxide: the Rust/PTX kernels (see lbm/backend.py, lbm/oxide.py).
from lbm.backend import BACKEND as _BACKEND

if _BACKEND == "oxide":
    from lbm.oxide import OxideLattice as Lattice  # noqa: F811
