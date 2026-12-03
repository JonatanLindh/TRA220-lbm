//! Lattice stencils (port of `lbm/stencil.py` and `lbm/constants.py`).
//!
//! Each stencil is a zero-sized marker type ([`D2Q9`], [`D3Q19`]) that
//! implements [`Velocities`]. Device code is generic over the stencil type, so
//! one kernel body serves every stencil and the tables are compile-time
//! constants inside it. Host code that picks the stencil at run time uses the
//! [`Stencil`] enum.
//!
//! Velocities are always stored with three components; for 2D stencils the
//! z component is zero, which lets 2D and 3D share one kernel body
//! (a 2D lattice is simply a 3D lattice with `nz = 1`).

/// Inverse powers of the speed of sound, c_s^2 = 1/3 (`lbm/constants.py`).
pub const INV_CS2: f64 = 3.0;
pub const INV_CS4: f64 = 9.0;

/// A DdQq velocity set with `Q` discrete velocities.
///
/// `Q` is a trait parameter rather than an associated const because stable
/// Rust cannot size arrays (`[f64; Self::Q]`) by an associated const yet.
pub trait Velocities<const Q: usize> {
    /// Number of spatial dimensions.
    const D: usize;
    /// Weights `w_i`.
    const W: [f64; Q];
    /// Velocities `c_i` (x, y, z); z = 0 for 2D stencils.
    const C: [[i32; 3]; Q];
}

/// D2Q9: rest, 4 axis and 4 diagonal velocities.
#[derive(Clone, Copy, Debug)]
pub struct D2Q9;

impl Velocities<9> for D2Q9 {
    const D: usize = 2;
    #[rustfmt::skip]
    const W: [f64; 9] = [
        4.0 / 9.0,
        1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
        1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    ];
    #[rustfmt::skip]
    const C: [[i32; 3]; 9] = [
        [0, 0, 0],
        [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0],
        [1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0],
    ];
}

/// D3Q19: rest, 6 face and 12 edge velocities (no corners).
#[derive(Clone, Copy, Debug)]
pub struct D3Q19;

impl Velocities<19> for D3Q19 {
    const D: usize = 3;
    #[rustfmt::skip]
    const W: [f64; 19] = [
        1.0 / 3.0,
        1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
        1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
        1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    ];
    #[rustfmt::skip]
    const C: [[i32; 3]; 19] = [
        [0, 0, 0],
        [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
        [1, 1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, -1], [0, 1, 1], [0, -1, -1],
        [1, -1, 0], [-1, 1, 0], [1, 0, -1], [-1, 0, 1], [0, 1, -1], [0, -1, 1],
    ];
}

/// Runtime stencil selection for host code (`Stencil(d, q)` in Python).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stencil {
    D2Q9,
    D3Q19,
}

impl Stencil {
    pub fn new(d: usize, q: usize) -> Self {
        match (d, q) {
            (2, 9) => Stencil::D2Q9,
            (3, 19) => Stencil::D3Q19,
            _ => panic!("Invalid choice of DdQq: \"D{d}Q{q}\""),
        }
    }

    pub fn d(self) -> usize {
        match self {
            Stencil::D2Q9 => <D2Q9 as Velocities<9>>::D,
            Stencil::D3Q19 => <D3Q19 as Velocities<19>>::D,
        }
    }

    pub fn q(self) -> usize {
        self.w().len()
    }

    pub fn w(self) -> &'static [f64] {
        match self {
            Stencil::D2Q9 => &<D2Q9 as Velocities<9>>::W,
            Stencil::D3Q19 => &<D3Q19 as Velocities<19>>::W,
        }
    }

    pub fn c(self) -> &'static [[i32; 3]] {
        match self {
            Stencil::D2Q9 => &<D2Q9 as Velocities<9>>::C,
            Stencil::D3Q19 => &<D3Q19 as Velocities<19>>::C,
        }
    }
}
