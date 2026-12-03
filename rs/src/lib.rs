//! Lattice Boltzmann method (D2Q9 / D3Q19, BGK, periodic) on the GPU.
//! A port of `lbm/py` to CUDA Rust with cuda-oxide
//! (https://github.com/NVIDIA/cuda-rust).
//!
//! The kernels (`gpu::kernels`) live in this library. cuda-oxide compiles them
//! cross-crate into each binary in `src/bin/` that uses them:
//!
//! ```text
//! cargo oxide run --bin isentropic_vortex   -- [OPTIONS]   (--help for the list)
//! cargo oxide run --bin taylor_green_vortex -- [OPTIONS]
//! cargo oxide run --bin verify
//! ```

pub mod cli;
pub mod exporter;
pub mod lattice;
pub mod reference;

pub use lbm_kernels::{gpu, real, stencil};

pub use lattice::{Lattice, Precision, Result};
pub use real::Real;
pub use stencil::Stencil;
