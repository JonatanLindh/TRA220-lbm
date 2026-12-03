//! Device side: the LBM kernels, compiled to PTX by cuda-oxide.
//!
//! Memory layout (structure of arrays, "SoA"):
//!
//! * cells are numbered in C order like the numpy arrays in the Python code:
//!   `cell = (i * ny + j) * nz + k`  (2D: `nz = 1`, `k = 0`)
//! * `f[q * n_cells + cell]`  – population `q` of `cell`
//! * `u[d * n_cells + cell]`  – velocity component `d` of `cell`
//! * `rho[cell]`
//!
//! One thread handles one cell, so consecutive threads touch consecutive
//! addresses for every `q` (coalesced access).
//!
//! The Python code does `collision()` then `streaming()` (np.roll) every
//! iteration. Here the two are fused into one *pull* kernel using two
//! population buffers (A/B pattern): the buffers hold **post-collision**
//! populations `g`, and one kernel launch does
//!
//! ```text
//! f(x)      = g_old(x - c_i)          (streaming, pull)
//! rho, u    = moments of f            (written out, same as Python's lattice.rho / lattice.u)
//! g_new(x)  = f - omega * (f - feq)   (BGK collision)
//! ```
//!
//! `shift = 0` turns the streaming off, which is used once at start-up to do
//! the very first collision.

// Kernel parameter lists are the launch ABI (buffers + lattice size + omega +
// shift), and the helpers mirror them. Module-wide because `#[device]` does not
// carry a function-level `allow` onto the function it emits.
#![allow(clippy::too_many_arguments)]

use crate::real::Real;
use crate::stencil::{D2Q9, D3Q19, INV_CS2, INV_CS4, Velocities};
use cuda_device::{
    DisjointSlice, cuda_module, device, kernel, launch_bounds, launch_contract, thread,
};

/// Threads per block; must match `block = (..)` in the launch contracts.
pub const BLOCK_SIZE: u32 = 256;

/// Periodic wrap for an index that is at most one cell outside `0..n`.
#[inline(always)]
fn wrap(x: i32, n: i32) -> i32 {
    if x < 0 {
        x + n
    } else if x >= n {
        x - n
    } else {
        x
    }
}

/// Discrete equilibrium `f_i^eq` (same expression and operation order as `Lattice.feq`).
///
/// `w` and `c` are compile-time constants at every call site, so the
/// conversions fold away and zero components of `c` drop out.
#[inline(always)]
fn feq_i<T: Real>(w: f64, c: [i32; 3], rho: T, u: [T; 3], uu: T) -> T {
    let uc = T::from_i32(c[0]) * u[0] + T::from_i32(c[1]) * u[1] + T::from_i32(c[2]) * u[2];
    T::from_f64(w)
        * rho
        * (T::from_f64(1.0) + T::from_f64(INV_CS2) * uc + T::from_f64(0.5 * INV_CS4) * uc * uc
            - T::from_f64(0.5 * INV_CS2) * uu)
}

/// Body of `equilibrium_*`: `f = feq(rho, u)` (Python `Lattice.init_data`).
#[device]
fn equilibrium_cell<S: Velocities<Q>, const Q: usize, T: Real>(
    rho: &[T],
    u: &[T],
    f: &mut DisjointSlice<T>,
) {
    let n = rho.len();
    let cell = thread::index_1d().get();
    if cell >= n || f.len() < Q * n || u.len() < S::D * n {
        return;
    }

    let r = rho[cell];
    let mut uc = [T::zero(); 3];
    for d in 0..S::D {
        uc[d] = u[d * n + cell];
    }
    let uu = uc[0] * uc[0] + uc[1] * uc[1] + uc[2] * uc[2];

    for q in 0..Q {
        // SAFETY: `cell < n` and `q < Q` with `f.len() >= Q * n` checked above, and
        // index `q * n + cell` is owned by exactly this thread (one thread per cell),
        // so no two threads write the same element.
        unsafe { *f.get_unchecked_mut(q * n + cell) = feq_i(S::W[q], S::C[q], r, uc, uu) };
    }
}

/// Body of `collide_stream_*`: fused pull-streaming + moments + BGK collision.
// Counted index loops on purpose: they are the shape cuda-oxide's unroll pass
// recognizes, and they mirror the per-component maths.
#[allow(clippy::needless_range_loop)]
#[device]
fn collide_stream_cell<S: Velocities<Q>, const Q: usize, T: Real>(
    f_in: &[T],
    f_out: &mut DisjointSlice<T>,
    rho_out: &mut DisjointSlice<T>,
    u_out: &mut DisjointSlice<T>,
    nx: u32,
    ny: u32,
    nz: u32,
    omega: T,
    shift: i32,
) {
    let n = rho_out.len();
    let idx = thread::index_1d();
    let cell = idx.get();
    // Safe, bounds-checked write slot for rho; `None` for the tail threads of the last block.
    let Some(rho_slot) = rho_out.get_mut(idx) else {
        return;
    };
    if f_in.len() < Q * n || f_out.len() < Q * n || u_out.len() < S::D * n {
        return;
    }

    let (nx, ny, nz) = (nx as i32, ny as i32, nz as i32);
    let k = (cell % nz as usize) as i32;
    let j = ((cell / nz as usize) % ny as usize) as i32;
    let i = (cell / (nz as usize * ny as usize)) as i32;

    // Streaming (pull): f_q(x) = g_q(x - c_q)   == np.roll(f, c_q)
    let c = S::C;
    let mut f = [T::zero(); Q];
    for q in 0..Q {
        let si = wrap(i - shift * c[q][0], nx);
        let sj = wrap(j - shift * c[q][1], ny);
        let sk = wrap(k - shift * c[q][2], nz);
        let src = ((si * ny + sj) * nz + sk) as usize;
        f[q] = f_in[q * n + src];
    }

    // Macroscopic quantities: rho = sum f, rho u = sum c f
    let mut rho = T::zero();
    let mut m = [T::zero(); 3];
    for q in 0..Q {
        rho += f[q];
        m[0] += T::from_i32(c[q][0]) * f[q];
        m[1] += T::from_i32(c[q][1]) * f[q];
        m[2] += T::from_i32(c[q][2]) * f[q];
    }
    let mut u = [T::zero(); 3];
    for d in 0..S::D {
        u[d] = m[d] / rho;
    }
    let uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];

    *rho_slot = rho;
    for d in 0..S::D {
        // SAFETY: `cell < n`, `d < D`, `u_out.len() >= D * n`; element `d * n + cell`
        // belongs to this thread's cell only.
        unsafe { *u_out.get_unchecked_mut(d * n + cell) = u[d] };
    }

    // BGK collision: f* = f - omega (f - feq)
    for q in 0..Q {
        let post = f[q] - omega * (f[q] - feq_i(S::W[q], c[q], rho, u, uu));
        // SAFETY: `cell < n`, `q < Q`, `f_out.len() >= Q * n`; element `q * n + cell`
        // belongs to this thread's cell only (pull scheme: all writes are local).
        unsafe { *f_out.get_unchecked_mut(q * n + cell) = post };
    }
}

/// Defines the non-generic `equilibrium` / `collide_stream` kernels for one
/// (precision, stencil) pair. Used inside `kernels`.
#[cfg(feature = "fixed")]
macro_rules! export_kernels {
    ($t:ty, $sfx:ident, $stencil:ty, $eq:ident, $cs:ident) => {
        #[kernel]
        #[launch_bounds(256)]
        #[launch_contract(domain = 1, block = (256, 1, 1))]
        pub fn $eq(rho: &[$t], u: &[$t], mut f: DisjointSlice<$t>) {
            equilibrium_cell::<$stencil, _, $t>(rho, u, &mut f);
        }

        #[kernel]
        #[launch_bounds(256)]
        #[launch_contract(domain = 1, block = (256, 1, 1))]
        pub fn $cs(
            f_in: &[$t],
            mut f_out: DisjointSlice<$t>,
            mut rho: DisjointSlice<$t>,
            mut u: DisjointSlice<$t>,
            nx: u32,
            ny: u32,
            nz: u32,
            omega: $t,
            shift: i32,
        ) {
            collide_stream_cell::<$stencil, _, $t>(
                f_in, &mut f_out, &mut rho, &mut u, nx, ny, nz, omega, shift,
            );
        }
    };
}

// Feature `generic`: kernels generic over the precision `T` (f32 / f64); the Rust
// host picks the instance with `module.prepare_collide_stream_d2q9::<T>(..)`.
// Feature `fixed`: non-generic `*_f32` / `*_f64` kernels with stable names, for
// hosts that load the PTX by name (Python).
#[cuda_module]
pub mod kernels {
    use super::*;

    #[cfg(feature = "generic")]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn equilibrium_d2q9<T: Real>(rho: &[T], u: &[T], mut f: DisjointSlice<T>) {
        equilibrium_cell::<D2Q9, _, T>(rho, u, &mut f);
    }

    #[cfg(feature = "generic")]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn equilibrium_d3q19<T: Real>(rho: &[T], u: &[T], mut f: DisjointSlice<T>) {
        equilibrium_cell::<D3Q19, _, T>(rho, u, &mut f);
    }

    #[cfg(feature = "generic")]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn collide_stream_d2q9<T: Real>(
        f_in: &[T],
        mut f_out: DisjointSlice<T>,
        mut rho: DisjointSlice<T>,
        mut u: DisjointSlice<T>,
        nx: u32,
        ny: u32,
        nz: u32,
        omega: T,
        shift: i32,
    ) {
        collide_stream_cell::<D2Q9, _, T>(
            f_in, &mut f_out, &mut rho, &mut u, nx, ny, nz, omega, shift,
        );
    }

    #[cfg(feature = "generic")]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn collide_stream_d3q19<T: Real>(
        f_in: &[T],
        mut f_out: DisjointSlice<T>,
        mut rho: DisjointSlice<T>,
        mut u: DisjointSlice<T>,
        nx: u32,
        ny: u32,
        nz: u32,
        omega: T,
        shift: i32,
    ) {
        collide_stream_cell::<D3Q19, _, T>(
            f_in, &mut f_out, &mut rho, &mut u, nx, ny, nz, omega, shift,
        );
    }

    // Fixed-name, non-generic entry points (`<kernel>_<stencil>_<f32|f64>`) so
    // that non-Rust hosts (the Python/CuPy backend) can load them from the PTX
    // by name instead of by the hashed generic instantiation.
    #[cfg(feature = "fixed")]
    export_kernels!(f32, d2q9, D2Q9, equilibrium_d2q9_f32, collide_stream_d2q9_f32);
    #[cfg(feature = "fixed")]
    export_kernels!(f64, d2q9, D2Q9, equilibrium_d2q9_f64, collide_stream_d2q9_f64);
    #[cfg(feature = "fixed")]
    export_kernels!(f32, d3q19, D3Q19, equilibrium_d3q19_f32, collide_stream_d3q19_f32);
    #[cfg(feature = "fixed")]
    export_kernels!(f64, d3q19, D3Q19, equilibrium_d3q19_f64, collide_stream_d3q19_f64);

    /// Never launched. Works around https://github.com/NVIDIA/cuda-rust/issues/1365:
    /// `#[cuda_module]` only emits the artifact-anchor reference (which makes
    /// the linker keep this library's embedded device code) if the module has a
    /// non-generic kernel. Our generic kernels are instantiated here in the
    /// library, so without this every binary fails with "no embedded CUDA
    /// modules were found". Remove once that issue is fixed.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn link_anchor(mut out: DisjointSlice<u32>) {
        if let Some(slot) = out.get_mut(thread::index_1d()) {
            *slot = 0;
        }
    }
}
