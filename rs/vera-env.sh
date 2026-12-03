#!/usr/bin/env bash
# Environment for building the kernels (PTX) on Vera's login node.
# Usage:  source vera-env.sh      then e.g.  ./build_ptx.sh sm_80
# Rust (rustup, pinned by rust-toolchain.toml) and cargo-oxide live in ~/.cargo/bin.

module purge
module load CUDA/13.3.0 LLVM/21.1.8-GCCcore-15.2.0

export CUDA_HOME="${EBROOTCUDA}"
export LIBCLANG_PATH="${EBROOTLLVM}/lib"
export RUSTC_BOOTSTRAP=1
export PATH="$HOME/.cargo/bin:$PATH"
