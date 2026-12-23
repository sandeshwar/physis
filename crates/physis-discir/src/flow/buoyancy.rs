//! Boussinesq buoyancy: the temperature field drives the momentum equation
//! through the fluctuating buoyant force
//!
//! ```text
//! f = ρ₀ g β (T - T_ref),      a = f / ρ₀ = -β (T - T_ref) g,
//! ```
//!
//! where `g` is the gravitational acceleration vector (pointing down, for
//! example `[0, -9.81]`) and `β`, `T_ref` come from the material block. The
//! hydrostatic part `ρ₀ g` is absorbed into the pressure, which is why only the
//! temperature deviation appears. A hot parcel (`T > T_ref`) therefore gets an
//! upward acceleration because `-β (T - T_ref) < 0` reverses the downward `g`.

use crate::material::Material;

/// The Boussinesq coupling constants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Buoyancy {
    /// Gravitational acceleration in m/s², e.g. `[0.0, -9.81]`.
    pub gravity: [f64; 2],
    /// Volumetric thermal expansion coefficient in 1/K.
    pub beta: f64,
    /// Reference temperature in K.
    pub t_ref: f64,
}

impl Buoyancy {
    /// Builds the coupling from an explicit gravity vector and material data.
    pub fn new(gravity: [f64; 2], beta: f64, t_ref: f64) -> Self {
        Self {
            gravity,
            beta,
            t_ref,
        }
    }

    /// Reads `β` and `T_ref` from a material and pairs them with `gravity`.
    pub fn from_material(gravity: [f64; 2], material: &Material) -> Self {
        Self::new(
            gravity,
            material.thermal_expansion(),
            material.reference_temperature(),
        )
    }

    /// Buoyant acceleration `-β (T - T_ref) g` at a temperature in K.
    pub fn acceleration(&self, temperature: f64) -> [f64; 2] {
        let deviation = -self.beta * (temperature - self.t_ref);
        [deviation * self.gravity[0], deviation * self.gravity[1]]
    }

    /// Buoyant force per unit volume `ρ₀ g β (T - T_ref)` at a temperature.
    pub fn force_per_volume(&self, density: f64, temperature: f64) -> [f64; 2] {
        let acceleration = self.acceleration(temperature);
        [density * acceleration[0], density * acceleration[1]]
    }
}
