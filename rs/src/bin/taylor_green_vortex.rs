//! 3D Taylor-Green vortex, D3Q19 (port of `samples/taylor_green_vortex.py`).

use std::f64::consts::PI;
use std::io::Write;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use cuda_core::CudaContext;

use lbm_oxide::cli::{self, PrecisionArg, RunOptions};
use lbm_oxide::exporter::Exporter;
use lbm_oxide::lattice::{Lattice, Precision, Result};
use lbm_oxide::stencil::Stencil;

/// 3D Taylor-Green vortex, D3Q19 on an N^3 periodic lattice.
///
/// Defaults: --mod-it t_c/2, --max-it 40 * mod-it (20 convective times t_c).
#[derive(clap::Parser)]
#[command(version)]
struct Args {
    #[command(flatten)]
    run: RunOptions,
    /// Lattice size per dimension
    #[arg(long, value_name = "N", default_value_t = 128)]
    size: usize,
}

impl AsRef<RunOptions> for Args {
    fn as_ref(&self) -> &RunOptions {
        &self.run
    }
}

fn main() -> ExitCode {
    cli::run_sample(run)
}

fn run(ctx: &Arc<CudaContext>, args: &Args) -> Result<()> {
    match args.run.precision {
        PrecisionArg::F32 => simulate::<f32>(ctx, args),
        PrecisionArg::F64 => simulate::<f64>(ctx, args),
    }
}

fn simulate<T: Precision>(ctx: &Arc<CudaContext>, args: &Args) -> Result<()> {
    let opts = &args.run;
    let d = 3;
    let q = 19;
    let n = args.size;
    let cs = 1.0 / 3f64.sqrt();
    let ma = 0.1;
    let re = 1600.0;
    let l = n as f64 / (2.0 * PI);
    let rho0 = 1.0;
    let p0 = rho0 * cs * cs;
    let v0 = ma * cs;
    let nu = l * v0 / re;
    let q_criterion = ma * (v0 / l).powi(2);
    let t_c = l / v0;
    let tau = nu / (cs * cs) + 0.5;
    let omega = 1.0 / tau;

    println!("Mach        = {ma}");
    println!("Re          = {re}");
    println!("v0          = {v0}");
    println!("Tau         = {tau}");
    println!("omega       = {omega}");
    println!("Q-criterion = {q_criterion}");
    println!("t_c         = {t_c} \t 20 * t_c = {}", 20.0 * t_c);
    std::io::stdout().flush()?;

    let stencil = Stencil::new(d, q);
    println!("Precision   = {}", T::name());
    let mut lattice = Lattice::<T>::new(ctx, &[n, n, n], stencil)?;

    // Initial data
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let cell = (i * n + j) * n + k;
                let x = i as f64 / l + PI / 2.0;
                let y = j as f64 / l + PI / 2.0;
                let z = k as f64 / l + PI / 2.0;
                lattice.u[cell * 3] = v0 * x.sin() * y.cos() * z.sin();
                lattice.u[cell * 3 + 1] = -v0 * x.cos() * y.sin() * z.sin();
                lattice.u[cell * 3 + 2] = 0.0;
                lattice.rho[cell] = p0 / (cs * cs);
            }
        }
    }
    lattice.init_data()?;

    let mod_it = opts.mod_it.unwrap_or((t_c / 2.0) as usize);
    let max_it = opts.max_it.unwrap_or(2 * 20 * mod_it);
    println!("max it {max_it} \t mod it {mod_it}");

    let exporter = (!opts.no_vtk).then(|| Exporter::new(&[n, n, n]));
    let write = |lattice: &Lattice<T>, it: usize| -> Result<()> {
        if let Some(exporter) = &exporter {
            exporter.write_vtk(
                opts.out_dir.join(format!("tgv-{it}.vtk")),
                &lattice.rho,
                &lattice.u,
            )?;
        }
        Ok(())
    };
    write(&lattice, 0)?;

    let t0 = Instant::now();
    let mut compute = std::time::Duration::ZERO;
    let mut t_compute = Instant::now();
    for it in 0..max_it {
        // (The Python sample prints every iteration; at GPU speed that only
        // floods the terminal, so progress is printed at each output instead.)
        lattice.step(omega)?; // collision + streaming
        if (it + 1) % mod_it == 0 {
            lattice.synchronize()?;
            compute += t_compute.elapsed();
            println!("{}", it + 1);
            lattice.download_macroscopic()?;
            write(&lattice, it + 1)?;
            println!("Time: {}", t0.elapsed().as_secs_f64());
            t_compute = Instant::now();
        }
    }
    lattice.synchronize()?;
    compute += t_compute.elapsed();
    println!("Time: {}", t0.elapsed().as_secs_f64());
    cli::report_performance(lattice.n_cells, max_it, compute);
    Ok(())
}
