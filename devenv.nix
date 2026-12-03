# One environment for both harnesses:
#   py/  Python (numpy / cupy / numba) samples, optionally on the Rust kernels
#   rs/  Rust + cuda-oxide host harness and the lbm_kernels device crate
{
  pkgs,
  lib,
  config,
  inputs,
  ...
}:

let
  system = pkgs.stdenv.hostPlatform.system;
  # Dev shell of the cuda-oxide flake: rustc (pinned), clang, CUDA 13, cargo-oxide, ...
  oxide = inputs.cuda-oxide.devShells.${system}.default;
in
{
  languages.python = {
    enable = true;
    venv.enable = true;
    package = pkgs.python3.withPackages (
      ps: with ps; [
        numpy
        scipy
        cupy
        numba
        ipyparallel
        mpi4py
        matplotlib
        ipywidgets
        pytest
      ]
    );
  };

  # Drop the unwrapped clang (`libclang`): devenv puts it ahead of the clang
  # wrapper on PATH, and bindgen (cuda-bindings' build script) asks `clang` for
  # the system include paths, so it would not find glibc's stdlib.h.
  # libclang itself is still found through LIBCLANG_PATH.
  packages = builtins.filter (p: lib.getName p != "clang") (
    oxide.nativeBuildInputs ++ oxide.buildInputs
  );

  # Sets CUDA_HOME (CUDA 13), LIBCLANG_PATH, RUSTC_BOOTSTRAP and the GPU driver
  # library path, and prints the toolchain versions.
  enterShell = oxide.shellHook;

  # `devenv --profile viz shell`: ParaView for the .vtk output. Kept out of the
  # default shell: its closure bloats NIX_LDFLAGS and breaks linking
  # ("Argument list too long").
  # profiles.viz.module = {
  #   packages = [ pkgs.paraview ];
  # };
}
