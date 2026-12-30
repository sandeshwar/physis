//! Piecewise-constant coefficients for conservative heat transfer on a
//! dyadic hierarchy. A child always inherits its base cell's material, so
//! temperature injection and volume averaging also conserve heat on regrid.

/// Material fields sampled at base-cell centres, stored in x-fastest order.
#[derive(Clone, Debug)]
pub struct ThermalGrid<const D: usize> {
    dimensions: [usize; D],
    cells: Vec<Material>,
    max_diffusivity: f64,
    base_volume: f64,
}

impl<const D: usize> ThermalGrid<D> {
    /// Samples physical diffusivity and volumetric heat capacity. The
    /// transport kernel uses base-cell lengths and physical time.
    pub fn new(
        dimensions: [usize; D],
        spacing: f64,
        mut sample: impl FnMut([usize; D]) -> (f64, f64),
    ) -> Result<Self, String> {
        if dimensions.contains(&0) || !spacing.is_finite() || spacing <= 0.0 {
            return Err("invalid thermal grid dimensions or spacing".into());
        }
        let count = dimensions
            .iter()
            .try_fold(1usize, |n, d| n.checked_mul(*d))
            .ok_or("thermal grid is too large")?;
        let mut cells = Vec::with_capacity(count);
        let mut max_diffusivity = 0.0_f64;
        for mut index in 0..count {
            let coordinates = dimensions.map(|size| {
                let coordinate = index % size;
                index /= size;
                coordinate
            });
            let (alpha, capacity) = sample(coordinates);
            let diffusivity = alpha / spacing / spacing;
            let conductivity = diffusivity * capacity;
            if !capacity.is_finite()
                || capacity <= 0.0
                || !conductivity.is_finite()
                || diffusivity < 0.0
            {
                return Err(format!("invalid thermal properties at {coordinates:?}"));
            }
            max_diffusivity = max_diffusivity.max(diffusivity);
            cells.push(Material {
                capacity,
                conductivity,
            });
        }
        Ok(Self {
            dimensions,
            cells,
            max_diffusivity,
            base_volume: spacing.powi(D as i32),
        })
    }

    pub fn dimensions(&self) -> [usize; D] {
        self.dimensions
    }

    /// Physical cell volume, with unit out-of-plane depth in 2D.
    pub fn volume(&self, level: u8) -> f64 {
        self.base_volume * super::cell_size(level).powi(D as i32)
    }

    /// Clamp halo samples to the closest base cell for insulated walls.
    pub fn at(&self, level: u8, index: [i64; D]) -> Material {
        let mut slot = 0;
        for axis in (0..D).rev() {
            let size = self.dimensions[axis];
            let base = (index[axis] >> level).clamp(0, size as i64 - 1);
            slot = slot * size + base as usize;
        }
        self.cells[slot]
    }
}

/// One control volume's coefficients in base-cell units.
#[derive(Clone, Copy, Debug)]
pub struct Material {
    pub capacity: f64,
    pub conductivity: f64,
}

impl Material {
    /// Outward advected enthalpy plus conduction through two half cells in
    /// series. Both sides evaluate the same resistance even at a level jump.
    pub fn flux(
        self,
        other: Self,
        h: f64,
        other_h: f64,
        speed: f64,
        temperature: f64,
        neighbour: f64,
    ) -> f64 {
        let upstream = if speed > 0.0 {
            self.capacity * temperature
        } else {
            other.capacity * neighbour
        };
        let conduction = if self.conductivity == other.conductivity {
            self.conductivity * (temperature - neighbour) / (0.5 * (h + other_h))
        } else if self.conductivity == 0.0 || other.conductivity == 0.0 {
            0.0
        } else {
            (temperature - neighbour)
                / (0.5 * (h / self.conductivity + other_h / other.conductivity))
        };
        speed * upstream + conduction
    }
}

/// Uniform scalar transport or a heat equation with local properties.
#[derive(Clone, Copy)]
pub enum Transport<'a, const D: usize> {
    Uniform(f64),
    Thermal(&'a ThermalGrid<D>),
}

impl<const D: usize> Transport<'_, D> {
    pub fn max_diffusivity(self) -> f64 {
        match self {
            Self::Uniform(alpha) => alpha,
            Self::Thermal(grid) => grid.max_diffusivity,
        }
    }

    pub fn at(self, level: u8, index: [i64; D]) -> Material {
        match self {
            Self::Uniform(alpha) => Material {
                capacity: 1.0,
                conductivity: alpha,
            },
            Self::Thermal(grid) => grid.at(level, index),
        }
    }

    /// Each face resistance includes at least the local half-cell. The
    /// outgoing weight is thus bounded by 2 alpha / h² per face.
    pub fn cycles(self, velocity: [f64; D], dt: f64, level: u8) -> usize {
        let speed = velocity.iter().map(|v| v.abs()).sum::<f64>();
        let rate = speed + 4.0 * D as f64 * self.max_diffusivity() / super::cell_size(level);
        (dt * rate).ceil().max(1.0) as usize
    }
}
