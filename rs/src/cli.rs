//! Small command-line helpers shared by the sample binaries.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use cuda_core::CudaContext;

use crate::lattice::Result;

/// Command-line options shared by the samples (flatten into each binary's parser).
#[derive(Debug, Clone, clap::Args)]
pub struct RunOptions {
    /// Directory the .vtk files are written to
    #[arg(long = "out", short, value_name = "DIR", default_value = "res")]
    pub out_dir: PathBuf,
    /// Number of iterations [default: sample-specific]
    #[arg(long, value_name = "N")]
    pub max_it: Option<usize>,
    /// Output interval in iterations [default: sample-specific]
    #[arg(long, value_name = "N", value_parser = positive)]
    pub mod_it: Option<usize>,
    /// Do not write .vtk files (for benchmarking)
    #[arg(long)]
    pub no_vtk: bool,
    /// Floating-point precision of the populations on the GPU
    #[arg(long, value_enum, default_value_t = PrecisionArg::F64)]
    pub precision: PrecisionArg,
}

/// `--precision` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum PrecisionArg {
    F32,
    F64,
}

fn positive(s: &str) -> std::result::Result<usize, String> {
    match s.parse::<usize>() {
        Ok(0) => Err("must be at least 1".into()),
        Ok(n) => Ok(n),
        Err(e) => Err(e.to_string()),
    }
}

/// Parse the command line into `A`, create the CUDA context and output
/// directory, run `sample`, and turn errors into a non-zero exit code.
pub fn run_sample<A: Parser + AsRef<RunOptions>>(
    sample: fn(&Arc<CudaContext>, &A) -> Result<()>,
) -> ExitCode {
    let args = A::parse();
    let result = (|| -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let opts = args.as_ref();
        if !opts.no_vtk {
            std::fs::create_dir_all(&opts.out_dir)?;
        }
        sample(&ctx, &args)
    })();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Print the throughput of the time spent in kernels (output excluded).
pub fn report_performance(n_cells: usize, iterations: usize, compute: Duration) {
    let secs = compute.as_secs_f64();
    println!(
        "Compute time (excluding output): {secs:.3} s, {:.1} MLUPS",
        n_cells as f64 * iterations as f64 / secs / 1e6
    );
}
