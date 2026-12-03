//! Device-side LBM kernels (D2Q9 / D3Q19, BGK, periodic), compiled to PTX by
//! cuda-oxide. This crate has no host logic, so it is shared by:
//!
//! * the Rust harness (`lbm_oxide`), which links the kernels as a dependency and
//!   launches the precision-generic kernels (feature `generic`), and
//! * the Python harness (`py/lbm/oxide.py`), which loads the PTX built with
//!   `cargo oxide build --arch sm_XX -- -p lbm_kernels --no-default-features --features fixed --release` (or `build_ptx.sh`)
//!   by the fixed names `{equilibrium,collide_stream}_{d2q9,d3q19}_{f32,f64}`
//!   (feature `fixed`).

pub mod gpu;
pub mod real;
pub mod stencil;

pub use real::Real;
pub use stencil::Stencil;

#[cfg(feature = "generic")]
/// Instantiates the generic kernels for f32 and f64 *inside this crate*, so
/// they end up in this crate's device bundle (and PTX) even though the host
/// harness, which launches them generically, lives in another crate. Never
/// called.
#[doc(hidden)]
pub fn __instantiate_generic_kernels(
    m: &gpu::kernels::LoadedModule,
    cfg: cuda_core::LaunchConfig1D,
) -> Result<(), Box<dyn std::error::Error>> {
    macro_rules! inst {
        ($t:ty) => {
            m.prepare_equilibrium_d2q9::<$t>(cfg)?;
            m.prepare_collide_stream_d2q9::<$t>(cfg)?;
            m.prepare_equilibrium_d3q19::<$t>(cfg)?;
            m.prepare_collide_stream_d3q19::<$t>(cfg)?;
        };
    }
    inst!(f32);
    inst!(f64);
    Ok(())
}
