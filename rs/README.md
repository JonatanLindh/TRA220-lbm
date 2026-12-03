# lbm_oxide

The `py/` samples (D2Q9 isentropic vortex, D3Q19 Taylor-Green vortex),
ported to CUDA Rust with [cuda-oxide](https://github.com/NVIDIA/cuda-rust).
Both the kernels and the host code are Rust.

## Running

You need an Ampere or newer GPU (sm_80+) with a CUDA 13 driver. The toolchain
(Rust 1.99.1, `cargo-oxide`, CUDA 13, clang) comes from the devenv in the repository
root, shared with the Python code in `py/`:

```sh
# from the repository root, once: `direnv allow` (or `devenv shell`)
cd rs
cargo oxide run --bin isentropic_vortex                     # writes iv-*.vtk to .
cargo oxide run --bin taylor_green_vortex -- --out output   # writes tgv-*.vtk to output/
cargo oxide run --bin verify                                # GPU vs. CPU port of the numpy code
```

Options (parsed with clap; `cargo oxide run --bin <name> -- --help` lists
them): `--out DIR`, `--max-it N`, `--mod-it N`, `--size N` (Taylor-Green
only), `--no-vtk` (benchmarking), `--precision f32|f64` (default `f64`).
`cargo oxide run` auto-detects the GPU
architecture. Pass `--arch sm_86` to choose one explicitly.

## Workspace

| Crate | Contents |
|:------|:---------|
| `crates/lbm_kernels` | Device-only library: the kernels, stencils and `Real`. Builds to `lbm_kernels.ptx` |
| `lbm_oxide` (root) | Rust host harness: `Lattice`, VTK exporter, CPU reference, the binaries |

The kernels crate has no host logic, so any harness can use it. The Rust one
links it as an ordinary dependency. A non-Rust one (e.g. the Python backend in
`py/lbm/oxide.py`, `LBM_BACKEND=oxide`) loads the PTX (the script moves cargo-oxide's `lbm_kernels.ptx`, which the Rust build shares, into `target/ptx/`):

```sh
./build_ptx.sh sm_86   # writes target/ptx/lbm_kernels_fixed.ptx
```

`lbm_kernels` has two cargo features, one per kind of harness:

| Feature | Kernels | Used by |
|:--------|:--------|:--------|
| `generic` | `equilibrium_*` / `collide_stream_*` generic over `T: Real`, plus a never-called `__instantiate_generic_kernels` so they land in the crate's own bundle | the Rust harness (enabled in the root `Cargo.toml`) |
| `fixed` | non-generic `{equilibrium,collide_stream}_{d2q9,d3q19}_{f32,f64}` with stable names | PTX loaded by name (Python) |

Neither is on by default. The `fixed` ABI: every slice is a `(ptr, len)` pair,
then `nx, ny, nz` (u32), `omega` (f32/f64), `shift` (i32).

## Layout

| File | Python counterpart | Contents |
|:-----|:-------------------|:---------|
| `src/lib.rs` | `lbm/` package | Library root; re-exports `lbm_kernels` |
| `crates/lbm_kernels/src/stencil.rs` | `stencil.py`, `constants.py` | D2Q9 / D3Q19 weights and velocities, shared by host and device |
| `crates/lbm_kernels/src/gpu.rs` | `Lattice.collision/streaming/feq` | `#[cuda_module]` with the kernels |
| `src/lattice.rs` | `Lattice` | Device buffers, `init_data`, `step`, downloads |
| `src/exporter.rs` | `exporter.py` | Legacy binary VTK writer (same bytes as the Python one) |
| `src/reference.rs` | `lattice.py` (numpy) | CPU reference implementation used by `verify` |
| `src/cli.rs` | – | Option parsing and timing shared by the binaries |
| `src/bin/isentropic_vortex.rs`, `src/bin/taylor_green_vortex.rs` | `samples/` | The two cases, same parameters and printout |
| `src/bin/verify.rs` | `tests/` | GPU-vs-CPU check |

## Implementation notes

- **SoA layout.** The populations are stored as `f[q * n_cells + cell]`, with
  cells in C order like the numpy arrays. One thread handles one cell, so all
  loads and stores are coalesced. A 2D lattice is a 3D lattice with `nz = 1`.
- **Fused collide + stream, A/B buffers.** Each `Lattice::step` launches one
  kernel. The kernel *pulls* `f_i(x - c_i)` from buffer A, computes `rho` and
  `u`, applies BGK collision, and writes the result to buffer B. The two
  buffers are then swapped. The buffers hold post-collision populations, so
  streaming is deferred to the next launch. The first step after `init_data`
  only collides. As a result, `rho`, `u` and the total mass after step `it`
  match Python's values after its `collision(); streaming()` iteration `it`.
- **Safety.** Kernels use safe prepared launches (`#[launch_contract]`).
  `rho` is written through a `DisjointSlice` via a `ThreadIndex`. The strided
  `f[q*n + cell]` / `u[d*n + cell]` writes use `get_unchecked_mut` with
  `SAFETY` comments: each thread writes only its own cell. This is safe because
  pull streaming makes every write local.
- **Precision.** `--precision f64` (default, like the numpy code) or `f32`.
  The kernels, helpers and `Lattice<T>` are generic over `T: Real`. The
  `#[cuda_module]` also contains one never-launched non-generic kernel
  (`link_anchor`) to work around
  [cuda-rust#1365](https://github.com/NVIDIA/cuda-rust/issues/1365): without
  it the library's embedded device code is dropped by the linker. Host data
  stays `f64`.

## Validation

- `verify`: matches the CPU port of `lattice.py` to about 1e-15 for both
  stencils over 20 steps.
- Isentropic vortex vs. the original Python sample (all 500 iterations):
  the VTK grid and header bytes are identical. Density is bit-identical in the
  float32 output, and velocity differs by at most 1e-12.

## Performance (RTX 3050 Laptop)

| Case | Python/numpy | lbm_oxide f64 | lbm_oxide f32 |
|:-----|:-------------|:--------------|:--------------|
| Isentropic vortex 400², 500 it (`--max-it 500`) | 28.2 s | 352 MLUPS | 1886 MLUPS |
| Taylor-Green 128³, 704 it (`--max-it 704`) | – | 244 MLUPS | 767 MLUPS |

Compute time only (`--no-vtk`); long runs can be slower when the laptop GPU
throttles.

- **f64** is limited by the card's FP64 throughput (1/64 of FP32), at about
  60–85 GB/s. That makes it worth keeping the stencil a compile-time type:
  when the velocities were passed to the kernels as array references, every
  `c_i` was converted to f64 and multiplied at run time (171
  `cvt.rn.f64.s32` in the PTX; 6 now). With `S::C[q]` as constants, zero
  components vanish and ±1 become add/sub, which gave about 1.4× (2D) and
  1.75× (3D).
- **f32** is memory-bound instead: about 160 GB/s (2D) and 130 GB/s (3D),
  i.e. a good fraction of the card's bandwidth. `verify` shows it within
  ~1e-6 of the f64 reference after 20 steps.
- Disabling bounds checks (`--unchecked-indexing`) gains only about 4%.
- In device code, use counted `for q in 0..Q` loops, not iterator chains: an
  `iter_mut().enumerate().for_each(..)` version was not inlined, spilled the
  populations to local memory and ran 2.6× slower.
