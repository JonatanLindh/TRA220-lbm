//! Straightforward CPU port of the numpy `Lattice` (collision, then streaming
//! via `np.roll`), used by `lbm_oxide verify` to check the GPU kernels.

use std::sync::Arc;

use cuda_core::CudaContext;

use crate::lattice::{Lattice, Precision, Result};
use crate::stencil::{INV_CS2, INV_CS4, Stencil};

pub struct CpuLattice {
    pub stencil: Stencil,
    pub n: [usize; 3],
    /// numpy layout `[cell, q]`
    pub f: Vec<f64>,
    /// numpy layout `[cell, d]`
    pub u: Vec<f64>,
    pub rho: Vec<f64>,
}

impl CpuLattice {
    pub fn new(n: &[usize], stencil: Stencil) -> Self {
        let n3 = [n[0], n[1], *n.get(2).unwrap_or(&1)];
        let cells = n3.iter().product::<usize>();
        CpuLattice {
            stencil,
            n: n3,
            f: vec![0.0; cells * stencil.q()],
            u: vec![0.0; cells * stencil.d()],
            rho: vec![1.0; cells],
        }
    }

    fn cells(&self) -> usize {
        self.rho.len()
    }

    pub fn feq(&self) -> Vec<f64> {
        let (d, q) = (self.stencil.d(), self.stencil.q());
        let (w, c) = (self.stencil.w(), self.stencil.c());
        let mut feq = vec![0.0; self.f.len()];
        for cell in 0..self.cells() {
            let u = &self.u[cell * d..(cell + 1) * d];
            let uu: f64 = u.iter().map(|x| x * x).sum();
            for iq in 0..q {
                let uc: f64 = (0..d).map(|k| u[k] * c[iq][k] as f64).sum();
                feq[cell * q + iq] = w[iq]
                    * self.rho[cell]
                    * (1.0 + INV_CS2 * uc + 0.5 * INV_CS4 * uc * uc - 0.5 * INV_CS2 * uu);
            }
        }
        feq
    }

    pub fn init_data(&mut self) {
        self.f = self.feq();
    }

    pub fn density(&mut self) {
        let q = self.stencil.q();
        for cell in 0..self.cells() {
            self.rho[cell] = self.f[cell * q..(cell + 1) * q].iter().sum();
        }
    }

    pub fn velocity(&mut self) {
        let (d, q, c) = (self.stencil.d(), self.stencil.q(), self.stencil.c());
        for cell in 0..self.cells() {
            let f = &self.f[cell * q..(cell + 1) * q];
            for (k, u) in self.u[cell * d..(cell + 1) * d].iter_mut().enumerate() {
                let m: f64 = f.iter().zip(c).map(|(fq, cq)| fq * cq[k] as f64).sum();
                *u = m / self.rho[cell];
            }
        }
    }

    pub fn collision(&mut self, omega: f64) {
        self.density();
        self.velocity();
        let feq = self.feq();
        for (f, fe) in self.f.iter_mut().zip(feq) {
            *f -= omega * (*f - fe);
        }
    }

    /// `f[..., q] = np.roll(f[..., q], c_q, axis=(0, .., d-1))`
    pub fn streaming(&mut self) {
        let (q, c) = (self.stencil.q(), self.stencil.c());
        let [nx, ny, nz] = self.n;
        let old = self.f.clone();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let cell = (i * ny + j) * nz + k;
                    for iq in 0..q {
                        let si = (i as i64 - c[iq][0] as i64).rem_euclid(nx as i64) as usize;
                        let sj = (j as i64 - c[iq][1] as i64).rem_euclid(ny as i64) as usize;
                        let sk = (k as i64 - c[iq][2] as i64).rem_euclid(nz as i64) as usize;
                        let src = (si * ny + sj) * nz + sk;
                        self.f[cell * q + iq] = old[src * q + iq];
                    }
                }
            }
        }
    }
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// Run the GPU lattice in both precisions against the f64 CPU reference.
pub fn verify(ctx: &Arc<CudaContext>) -> Result<bool> {
    // f64 must match the reference to rounding; f32 to single-precision accuracy.
    let ok64 = verify_precision::<f64>(ctx, 1e-12)?;
    let ok32 = verify_precision::<f32>(ctx, 1e-5)?;
    Ok(ok64 && ok32)
}

/// Run both implementations on a small, non-trivial periodic field and compare.
fn verify_precision<T: Precision>(ctx: &Arc<CudaContext>, tol: f64) -> Result<bool> {
    let omega = 1.0 / 0.6;
    let steps = 20;
    let mut ok = true;

    for (stencil, n) in [
        (Stencil::D2Q9, vec![32, 24]),
        (Stencil::D3Q19, vec![12, 10, 8]),
    ] {
        let d = stencil.d();
        let mut cpu = CpuLattice::new(&n, stencil);
        let mut gpu = Lattice::<T>::new(ctx, &n, stencil)?;

        // Smooth, fully 3D/2D-varying initial data (different along every axis
        // so that a wrong streaming direction or index order shows up).
        let n3 = [n[0], n[1], *n.get(2).unwrap_or(&1)];
        for i in 0..n3[0] {
            for j in 0..n3[1] {
                for k in 0..n3[2] {
                    let cell = (i * n3[1] + j) * n3[2] + k;
                    let (x, y, z) = (
                        std::f64::consts::TAU * i as f64 / n3[0] as f64,
                        std::f64::consts::TAU * j as f64 / n3[1] as f64,
                        std::f64::consts::TAU * k as f64 / n3[2] as f64,
                    );
                    let rho = 1.0 + 0.01 * (x + 2.0 * y).sin() + 0.005 * z.cos();
                    let vel = [
                        0.05 * y.sin() * z.cos(),
                        0.04 * x.cos(),
                        0.03 * (x + y).sin(),
                    ];
                    cpu.rho[cell] = rho;
                    gpu.rho[cell] = rho;
                    cpu.u[cell * d..(cell + 1) * d].copy_from_slice(&vel[..d]);
                    gpu.u[cell * d..(cell + 1) * d].copy_from_slice(&vel[..d]);
                }
            }
        }
        cpu.init_data();
        gpu.init_data()?;
        let mass0 = gpu.total_mass()?;

        let (mut err_rho, mut err_u) = (0.0f64, 0.0f64);
        for _ in 0..steps {
            cpu.collision(omega);
            cpu.streaming();
            gpu.step(omega)?;
            gpu.download_macroscopic()?;
            err_rho = err_rho.max(max_abs_diff(&cpu.rho, &gpu.rho));
            err_u = err_u.max(max_abs_diff(&cpu.u, &gpu.u));
        }
        let cpu_mass: f64 = cpu.f.iter().sum();
        let gpu_mass = gpu.total_mass()?;
        let err_mass = (cpu_mass - gpu_mass).abs() / cpu_mass;

        let pass = err_rho < tol && err_u < tol && err_mass < tol;
        ok &= pass;
        println!(
            "{} {stencil:?} {n:?}, {steps} steps: max|drho| = {err_rho:.3e}, max|du| = {err_u:.3e}, \
             rel. mass diff = {err_mass:.3e} (mass drift {:.3e}) -> {}",
            T::name(),
            (gpu_mass - mass0) / mass0,
            if pass { "OK" } else { "FAILED" }
        );
    }
    Ok(ok)
}
