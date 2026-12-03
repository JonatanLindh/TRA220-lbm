//! Floating-point precision used for the populations on the GPU.

use num_traits::{AsPrimitive, Float, NumAssign};

pub trait Real: Float + NumAssign + Send + Sync + 'static {
    /// `x as Self`
    fn from_f64(x: f64) -> Self;
    /// `x as Self`
    fn from_i32(x: i32) -> Self;
    /// `self as f64`
    fn as_f64(self) -> f64;

    /// Name for printing (`"f32"` / `"f64"`).
    fn name() -> &'static str {
        core::any::type_name::<Self>()
    }
}

impl<T> Real for T
where
    T: Float + NumAssign + AsPrimitive<f64> + Send + Sync + 'static,
    f64: AsPrimitive<T>,
    i32: AsPrimitive<T>,
{
    fn from_f64(x: f64) -> Self {
        x.as_()
    }
    fn from_i32(x: i32) -> Self {
        x.as_()
    }
    fn as_f64(self) -> f64 {
        self.as_()
    }
}
