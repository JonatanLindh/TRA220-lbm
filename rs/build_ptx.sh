#!/usr/bin/env bash
# Build the fixed-name kernels as PTX for non-Rust harnesses (Python).
# Usage: ./build_ptx.sh [sm_XX]      (default: sm_86), inside the devenv shell
# Writes target/ptx/lbm_kernels_fixed.ptx. cargo-oxide always emits
# lbm_kernels.ptx in the workspace root, where the Rust build (feature `generic`)
# writes too, so it is moved out of the way here.
set -euo pipefail
cd "$(dirname "$0")"
out="${CARGO_TARGET_DIR:-target}/ptx"
# The PTX is only emitted when the crate is actually recompiled, and the Rust
# build leaves a different lbm_kernels.ptx behind: force a rebuild.
rm -f lbm_kernels.ptx
touch crates/lbm_kernels/src/lib.rs
cargo oxide build --arch "${1:-sm_86}" -- -p lbm_kernels --no-default-features --features fixed --release
[ -f lbm_kernels.ptx ] || { echo 'no PTX emitted' >&2; exit 1; }
mkdir -p "$out"
mv lbm_kernels.ptx "$out/lbm_kernels_fixed.ptx"
echo "wrote $(realpath "$out/lbm_kernels_fixed.ptx")"
