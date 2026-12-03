//! Compare the GPU kernels against a CPU port of the numpy `Lattice`.

use std::process::ExitCode;

use cuda_core::CudaContext;

fn main() -> ExitCode {
    let result = CudaContext::new(0)
        .map_err(Into::into)
        .and_then(|ctx| lbm_oxide::reference::verify(&ctx));
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
