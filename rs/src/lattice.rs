//! GPU lattice (host side), mirroring `lbm/lattice.py`.
//!
//! `rho` and `u` are host arrays in the same layout as the numpy arrays in the
//! Python code (`u` is `[cell, d]`, i.e. components interleaved). Set them,
//! call [`Lattice::init_data`], then call [`Lattice::step`] once per Python
//! `lattice.collision(omega); lattice.streaming()` pair.
//!
//! ## How `step` maps to the Python loop
//!
//! The device buffers hold post-collision populations; streaming is fused into
//! the *next* launch (pull scheme, see `gpu.rs`). The first `step` after
//! `init_data` only collides. Every later `step` streams the previous state
//! and then collides. After `step` number `it + 1`:
//!
//! * `rho` / `u` from [`Lattice::download_macroscopic`] are exactly what
//!   Python's `lattice.rho` / `lattice.u` hold after iteration `it`. Both come
//!   from the moments computed inside that iteration's collision.
//! * [`Lattice::total_mass`] equals Python's `np.sum(lattice.f)`, because
//!   streaming is only a permutation of the populations.
//!
//! Each Python iteration therefore costs one kernel launch, and the
//! populations make one round trip through memory.
//!
//! ## Precision
//!
//! `Lattice<T>` stores the device data in `T` (`f32` or `f64`, see
//! [`Real`]). The host-side `rho` / `u` arrays are always `f64` and are
//! converted on upload / download, so callers don't depend on `T`.

use std::error::Error;
use std::sync::Arc;

use cuda_core::{CudaContext, DeviceBuffer, DeviceCopy, LaunchConfig1D, PreparedLaunch, Stream};

use crate::gpu::{BLOCK_SIZE, kernels};
use crate::real::Real;
use crate::stencil::Stencil;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// A precision the GPU lattice can run in: `f32` or `f64`.
pub trait Precision: Real + DeviceCopy {}
impl<T: Real + DeviceCopy> Precision for T {}

enum Launches<T: Precision> {
    D2Q9 {
        equilibrium: PreparedLaunch<kernels::__equilibrium_d2q9_CudaKernel<T>>,
        collide_stream: PreparedLaunch<kernels::__collide_stream_d2q9_CudaKernel<T>>,
    },
    D3Q19 {
        equilibrium: PreparedLaunch<kernels::__equilibrium_d3q19_CudaKernel<T>>,
        collide_stream: PreparedLaunch<kernels::__collide_stream_d3q19_CudaKernel<T>>,
    },
}

pub struct Lattice<T: Precision> {
    pub stencil: Stencil,
    /// Lattice size, `[nx, ny]` or `[nx, ny, nz]`.
    pub n: Vec<usize>,
    pub n_cells: usize,
    /// Host density, one value per cell (C order).
    pub rho: Vec<f64>,
    /// Host velocity, `d` interleaved components per cell (numpy layout).
    pub u: Vec<f64>,

    stream: Arc<Stream>,
    module: kernels::LoadedModule,
    launches: Launches<T>,
    /// Current post-collision populations (SoA: `f[q * n_cells + cell]`).
    f_a: DeviceBuffer<T>,
    /// Scratch buffer for the next state (A/B pattern).
    f_b: DeviceBuffer<T>,
    rho_dev: DeviceBuffer<T>,
    /// SoA velocity: `u[d * n_cells + cell]`.
    u_dev: DeviceBuffer<T>,
    /// Whether the first (collision-only) step has been done.
    primed: bool,
}

impl<T: Precision> Lattice<T> {
    pub fn new(ctx: &Arc<CudaContext>, n: &[usize], stencil: Stencil) -> Result<Self> {
        assert_eq!(
            n.len(),
            stencil.d(),
            "lattice dimensions do not match the stencil"
        );
        let n_cells: usize = n.iter().product();
        assert!(
            n_cells * stencil.q() < u32::MAX as usize,
            "lattice too large for u32 grid"
        );
        let stream = ctx.default_stream();

        // SAFETY: this binary embeds the device bundle compiled from `gpu::kernels`.
        let module = unsafe { kernels::load(ctx)? };
        let blocks = (n_cells as u32).div_ceil(BLOCK_SIZE);
        let cfg = LaunchConfig1D::new(blocks, BLOCK_SIZE, 0);
        let launches = match stencil {
            Stencil::D2Q9 => Launches::D2Q9 {
                equilibrium: module.prepare_equilibrium_d2q9::<T>(cfg)?,
                collide_stream: module.prepare_collide_stream_d2q9::<T>(cfg)?,
            },
            Stencil::D3Q19 => Launches::D3Q19 {
                equilibrium: module.prepare_equilibrium_d3q19::<T>(cfg)?,
                collide_stream: module.prepare_collide_stream_d3q19::<T>(cfg)?,
            },
        };

        let nq = n_cells * stencil.q();
        Ok(Lattice {
            stencil,
            n: n.to_vec(),
            n_cells,
            rho: vec![1.0; n_cells],
            u: vec![0.0; n_cells * stencil.d()],
            f_a: DeviceBuffer::zeroed(&stream, nq)?,
            f_b: DeviceBuffer::zeroed(&stream, nq)?,
            rho_dev: DeviceBuffer::zeroed(&stream, n_cells)?,
            u_dev: DeviceBuffer::zeroed(&stream, n_cells * stencil.d())?,
            stream,
            module,
            launches,
            primed: false,
        })
    }

    fn dims(&self) -> (u32, u32, u32) {
        (
            self.n[0] as u32,
            self.n[1] as u32,
            *self.n.get(2).unwrap_or(&1) as u32,
        )
    }

    /// `f = feq(rho, u)` from the host `rho` / `u` arrays (Python `init_data`).
    pub fn init_data(&mut self) -> Result<()> {
        let d = self.stencil.d();
        // numpy layout [cell, d] -> SoA [d, cell]
        let mut u_soa = vec![T::zero(); self.n_cells * d];
        for cell in 0..self.n_cells {
            for dim in 0..d {
                u_soa[dim * self.n_cells + cell] = T::from_f64(self.u[cell * d + dim]);
            }
        }
        let rho: Vec<T> = self.rho.iter().map(|&r| T::from_f64(r)).collect();
        self.rho_dev = DeviceBuffer::from_host(&self.stream, &rho)?;
        self.u_dev = DeviceBuffer::from_host(&self.stream, &u_soa)?;

        let (rho, u, f) = (&self.rho_dev, &self.u_dev, &mut self.f_a);
        match &self.launches {
            Launches::D2Q9 { equilibrium, .. } => {
                self.module
                    .equilibrium_d2q9::<T>(&self.stream, equilibrium, rho, u, f)?
            }
            Launches::D3Q19 { equilibrium, .. } => {
                self.module
                    .equilibrium_d3q19::<T>(&self.stream, equilibrium, rho, u, f)?
            }
        }
        self.primed = false;
        Ok(())
    }

    /// One LBM iteration, equivalent to Python's `collision(omega); streaming()`.
    pub fn step(&mut self, omega: f64) -> Result<()> {
        let shift = if self.primed { 1 } else { 0 };
        let omega = T::from_f64(omega);
        let dims = self.dims();
        let (nx, ny, nz) = dims;
        let (f_in, f_out) = (&self.f_a, &mut self.f_b);
        let (rho, u) = (&mut self.rho_dev, &mut self.u_dev);
        match &self.launches {
            Launches::D2Q9 { collide_stream, .. } => self.module.collide_stream_d2q9::<T>(
                &self.stream,
                collide_stream,
                f_in,
                f_out,
                rho,
                u,
                nx,
                ny,
                nz,
                omega,
                shift,
            )?,
            Launches::D3Q19 { collide_stream, .. } => self.module.collide_stream_d3q19::<T>(
                &self.stream,
                collide_stream,
                f_in,
                f_out,
                rho,
                u,
                nx,
                ny,
                nz,
                omega,
                shift,
            )?,
        }
        std::mem::swap(&mut self.f_a, &mut self.f_b);
        self.primed = true;
        Ok(())
    }

    /// Block until all queued kernels have finished (for timing).
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize()?;
        Ok(())
    }

    /// Copy `rho` and `u` (numpy layout) back to the host arrays.
    pub fn download_macroscopic(&mut self) -> Result<()> {
        let d = self.stencil.d();
        let rho = self.rho_dev.to_host_vec(&self.stream)?;
        for (host, dev) in self.rho.iter_mut().zip(rho) {
            *host = dev.as_f64();
        }
        let u_soa = self.u_dev.to_host_vec(&self.stream)?;
        for cell in 0..self.n_cells {
            for dim in 0..d {
                self.u[cell * d + dim] = u_soa[dim * self.n_cells + cell].as_f64();
            }
        }
        Ok(())
    }

    /// `np.sum(lattice.f)` (a plain serial sum in f64; numpy sums pairwise, so
    /// the last few digits differ slightly from the Python output).
    pub fn total_mass(&self) -> Result<f64> {
        Ok(self
            .f_a
            .to_host_vec(&self.stream)?
            .iter()
            .map(|f| f.as_f64())
            .sum())
    }
}
