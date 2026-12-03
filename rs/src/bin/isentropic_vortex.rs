//! 2D isentropic vortex, D2Q9 (port of `samples/isentropic_vortex.py`).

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

/// 2D isentropic vortex, D2Q9 on a 400x400 periodic lattice.
///
/// Defaults: --max-it 5000, --mod-it 50.
#[derive(clap::Parser)]
#[command(version)]
struct Args {
    #[command(flatten)]
    run: RunOptions,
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
    let d = 2;
    let q = 9;
    let nx = 400usize;
    let ny = 400usize;
    let cs = 1.0 / 3f64.sqrt();
    let ma = 0.05 / cs; // 0.0866
    let b = 0.5;
    let re = 100.0;
    let gamma = 1.4;
    let l = b * 2f64.ln().sqrt();
    let rho0 = 1.0;
    let u0 = ma * cs;
    let u_dir = [1.0f64, 0.0];
    let norm = (u_dir[0] * u_dir[0] + u_dir[1] * u_dir[1]).sqrt();
    let u_dir = [u_dir[0] / norm, u_dir[1] / norm];
    let u = u0 * u_dir[0];
    let v = u0 * u_dir[1];
    let nu = l * u0 / re;
    let _tau = nu / (cs * cs) + 0.5;
    let tau = 0.52; // overridden, as in the Python sample
    let omega = 1.0 / tau;

    println!("Mach        = {ma}");
    println!("L           = {l}");
    println!("Re          = {re}");
    println!("v0          = {u0}");
    println!("Tau         = {tau}");
    println!("omega       = {omega}");
    std::io::stdout().flush()?;

    let stencil = Stencil::new(d, q);
    println!("Precision   = {}", T::name());
    let mut lattice = Lattice::<T>::new(ctx, &[nx, ny], stencil)?;

    // Initial data
    let x0 = (nx as f64 - 1.0) / 2.0 / 20.0;
    let y0 = (ny as f64 - 1.0) / 2.0 / 20.0;
    println!("{x0} {y0} {u0}");
    for i in 0..nx {
        for j in 0..ny {
            let cell = i * ny + j;
            let x = i as f64 / 20.0;
            let y = j as f64 / 20.0;
            let r2 = (x - x0).powi(2) + (y - y0).powi(2);
            let e = (0.5 * (1.0 - r2 / (b * b))).exp();
            lattice.u[cell * 2] = u + u0 * 2.0 / PI * e * (y - y0) / b;
            lattice.u[cell * 2 + 1] = v - u0 * 2.0 / PI * e * (x - x0) / b;
            let alpha = (2.0 / PI * ma).powi(2) * (1.0 - r2 / (b * b)).exp();
            lattice.rho[cell] =
                rho0 * (1.0 - (gamma - 1.0) / 2.0 * alpha).powf(1.0 / (gamma - 1.0));
        }
    }
    lattice.init_data()?;

    let mod_it = opts.mod_it.unwrap_or(50);
    let max_it = opts.max_it.unwrap_or(5000);
    println!("max it {max_it} \t mod it {mod_it}");

    let exporter = (!opts.no_vtk).then(|| Exporter::new(&[nx, ny]));
    let write = |lattice: &Lattice<T>, it: usize| -> Result<()> {
        if let Some(exporter) = &exporter {
            exporter.write_vtk(
                opts.out_dir.join(format!("iv-{it}.vtk")),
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
        lattice.step(omega)?; // collision + streaming
        if (it + 1) % mod_it == 0 {
            lattice.synchronize()?;
            compute += t_compute.elapsed();
            let total_mass = lattice.total_mass()?;
            println!("Total mass: {total_mass}");
            lattice.download_macroscopic()?;
            write(&lattice, it + 1)?;
            println!("Time: {}", t0.elapsed().as_secs_f64());
            if total_mass.is_nan() {
                break;
            }
            t_compute = Instant::now();
        }
    }
    lattice.synchronize()?;
    compute += t_compute.elapsed();
    println!("Time: {}", t0.elapsed().as_secs_f64());
    cli::report_performance(lattice.n_cells, max_it, compute);
    Ok(())
}
