import argparse
import sys
import time
from pathlib import Path
import numpy as np
from lbm.backend import BACKEND, sync, to_host, xp
from lbm.stencil import Stencil
from lbm.warmup import warmup
from lbm.lattice import Lattice
from lbm.constants import cs
from lbm.exporter import Exporter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=128, help="lattice size per dimension (cubic)")
    parser.add_argument("--max-it", type=int, default=None, help="number of iterations (default: 20 convective times)")
    parser.add_argument("--no-vtk", action="store_true", help="skip VTK output (benchmarking)")
    args = parser.parse_args()
    d = 3
    q = 19
    n = args.size
    Ma = 0.1
    Re = 1600
    L = n/(2 * np.pi)
    rho0 = 1.0
    p0 = rho0 * cs**2
    v0 = Ma * cs
    nu = L * v0 / Re
    q_criterion = Ma * (v0/L)**2
    t_c = L/v0
    tau = nu/cs**2 + 0.5
    omega = 1.0/tau

    print(f"Mach        = {Ma}")
    print(f"Re          = {Re}")
    print(f"v0          = {v0}")
    print(f"Tau         = {tau}")
    print(f"omega       = {omega}")
    print(f"Q-criterion = {q_criterion}")
    print(f"t_c         = {t_c} \t 20 * t_c = {20 * t_c}")
    sys.stdout.flush()

    stencil = Stencil(d, q)
    lattice = Lattice((n, n, n), stencil)
    # Initial data
    x, y, z = np.meshgrid(range(n), range(n), range(n), indexing="ij")
    x = x/L + np.pi/2
    y = y/L + np.pi/2
    z = z/L + np.pi/2
    lattice.u[:, :, :, 0] = xp.asarray(+v0 * np.sin(x) * np.cos(y) * np.sin(z))
    lattice.u[:, :, :, 1] = xp.asarray(-v0 * np.cos(x) * np.sin(y) * np.sin(z))
    lattice.u[:, :, :, 2] = 0
    lattice.rho[:] = p0 / cs**2
    lattice.init_data()

    mod_it = int(t_c/2)
    max_it = args.max_it if args.max_it is not None else 2*20*mod_it
    print(f"backend {BACKEND} \t max it {max_it} \t mod it {mod_it}")

    exporter = Exporter((n, n, n))
    if not args.no_vtk:
        filename = Path("res") / f"tgv-{0}.vtk"
        exporter.write_vtk(filename, {"density": to_host(lattice.rho), "velocity": to_host(lattice.u)})
    warmup(stencil)
    t0 = time.perf_counter()
    for it in range(max_it):
        print(it + 1)
        lattice.collision(omega)
        lattice.streaming()
        if np.mod(it + 1, mod_it) == 0 and not args.no_vtk:
            filename = Path("res") / f"tgv-{it + 1}.vtk"
            exporter.write_vtk(filename, {"density": to_host(lattice.rho), "velocity": to_host(lattice.u)})
            print(f"Time: {time.perf_counter() - t0}")
    sync()
    elapsed = time.perf_counter() - t0
    print(f"Time: {elapsed}")
    print(f"RESULT seconds={elapsed} iterations={max_it} cells={n ** 3}")


if __name__ == '__main__':
    main()
