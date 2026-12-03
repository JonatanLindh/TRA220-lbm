//! Legacy binary VTK writer (port of `lbm/exporter.py`).
//!
//! Writes an `UNSTRUCTURED_GRID` with one quad (2D) / hexahedron (3D) per
//! lattice cell plus cell data `density` and `velocity`, byte-for-byte in the
//! same layout as the Python exporter (big-endian, C-ordered cells), so the
//! files open in ParaView exactly like the Python ones.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub struct Exporter {
    n: Vec<usize>,
    num_cells: usize,
    /// Big-endian encoded point coordinates (f32 x, y, z).
    points: Vec<u8>,
    num_points: usize,
    /// Big-endian encoded connectivity (`[count, p0, p1, ...]` per cell).
    cells: Vec<u8>,
}

impl Exporter {
    pub fn new(n: &[usize]) -> Self {
        assert!(n.len() == 2 || n.len() == 3, "Invalid dimensions");
        let num_cells = n.iter().product();
        println!("Num cells: {num_cells}");

        // Points: meshgrid(range(n_i + 1), indexing="ij") flattened in C order.
        let np: Vec<usize> = n.iter().map(|&ni| ni + 1).collect();
        let (npx, npy, npz) = (np[0], np[1], *np.get(2).unwrap_or(&1));
        let num_points = npx * npy * npz;
        let mut points = Vec::with_capacity(num_points * 3 * 4);
        for i in 0..npx {
            for j in 0..npy {
                for k in 0..npz {
                    for x in [i as f32, j as f32, k as f32] {
                        points.extend_from_slice(&x.to_be_bytes());
                    }
                }
            }
        }

        // Cells: corner point ids via ravel_multi_index on the point grid.
        let (nx, ny, nz) = (n[0], n[1], *n.get(2).unwrap_or(&1));
        let pid = |i: usize, j: usize, k: usize| ((i * npy + j) * npz + k) as i32;
        let size = if n.len() == 2 { 4 } else { 8 };
        let mut cells = Vec::with_capacity(num_cells * (size + 1) * 4);
        let mut push = |v: i32| cells.extend_from_slice(&v.to_be_bytes());
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    push(size as i32);
                    if n.len() == 2 {
                        for (di, dj) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
                            push(pid(i + di, j + dj, 0));
                        }
                    } else {
                        for (di, dj, dk) in [
                            (0, 0, 0),
                            (1, 0, 0),
                            (1, 1, 0),
                            (0, 1, 0),
                            (0, 0, 1),
                            (1, 0, 1),
                            (1, 1, 1),
                            (0, 1, 1),
                        ] {
                            push(pid(i + di, j + dj, k + dk));
                        }
                    }
                }
            }
        }

        Exporter {
            n: n.to_vec(),
            num_cells,
            points,
            num_points,
            cells,
        }
    }

    /// Write `density` (one value per cell) and `velocity` (`d` interleaved
    /// components per cell, i.e. numpy layout `[..., d]`).
    pub fn write_vtk(
        &self,
        filename: impl AsRef<Path>,
        density: &[f64],
        velocity: &[f64],
    ) -> std::io::Result<()> {
        let d = self.n.len();
        assert_eq!(density.len(), self.num_cells);
        assert_eq!(velocity.len(), self.num_cells * d);
        let size = if d == 2 { 4 } else { 8 };
        let cell_type: i32 = if d == 2 { 9 } else { 12 };

        let mut out = BufWriter::with_capacity(1 << 22, File::create(filename)?);
        out.write_all(b"# vtk DataFile Version 3.0\n")?;
        out.write_all(b"lbm solver data\n")?;
        out.write_all(b"BINARY\n")?;
        out.write_all(b"DATASET UNSTRUCTURED_GRID\n")?;

        writeln!(out, "POINTS {} float", self.num_points)?;
        out.write_all(&self.points)?;
        out.write_all(b"\n")?;

        writeln!(
            out,
            "CELLS {} {}",
            self.num_cells,
            (size + 1) * self.num_cells
        )?;
        out.write_all(&self.cells)?;
        out.write_all(b"\n")?;
        writeln!(out, "CELL_TYPES {}", self.num_cells)?;
        for _ in 0..self.num_cells {
            out.write_all(&cell_type.to_be_bytes())?;
        }
        out.write_all(b"\n")?;

        writeln!(out, "CELL_DATA {}", self.num_cells)?;
        out.write_all(b"SCALARS density float 1\nLOOKUP_TABLE default\n")?;
        for &r in density {
            out.write_all(&(r as f32).to_be_bytes())?;
        }
        out.write_all(b"\n")?;

        out.write_all(b"VECTORS velocity float\n")?;
        for cell in velocity.chunks_exact(d) {
            for dim in 0..3 {
                let v = cell.get(dim).copied().unwrap_or(0.0); // 2D: pad z with 0
                out.write_all(&(v as f32).to_be_bytes())?;
            }
        }
        out.write_all(b"\n")?;
        out.flush()
    }
}
