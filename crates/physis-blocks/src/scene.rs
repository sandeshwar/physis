//! One piece in its surroundings, moving through time.

use physis_materials::pairs::PairProperty;

use crate::effects::{self, Facts};
use crate::heat::{Cooling, Setup};
use crate::motion::Motion;
use crate::report::{EnergyRecord, Hit, Origin, Report, UsedValue};
use crate::surfaces::Surfaces;
use crate::vector::norm;
use crate::{BlockError, Library, Piece, invalid};

/// Standard gravity in m/s².
const STANDARD_GRAVITY: f64 = 9.806_65;

/// Position, motion and temperature of a piece.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    /// Balance point in m.
    pub position: [f64; 3],
    /// Velocity of the balance point in m/s.
    pub velocity: [f64; 3],
    /// Turning rate about the balance point in rad/s, in world axes.
    pub spin: [f64; 3],
    /// Unit quaternion `[w, x, y, z]` from the shape's axes to world axes. It
    /// is not followed for a sphere, which looks the same from all sides.
    pub orientation: [f64; 4],
    /// Temperature in K; an average once it differs inside the piece.
    pub temperature_k: f64,
}

impl State {
    /// Held still at a position, not turned.
    #[must_use]
    pub fn at(position: [f64; 3], temperature_k: f64) -> Self {
        Self {
            position,
            velocity: [0.0; 3],
            spin: [0.0; 3],
            orientation: [1.0, 0.0, 0.0, 0.0],
            temperature_k,
        }
    }

    fn validate(&self) -> Result<(), BlockError> {
        let numbers = [self.position, self.velocity, self.spin];
        if !numbers.iter().flatten().all(|x| x.is_finite()) {
            return Err(invalid("position, velocity and spin must be finite"));
        }
        let length: f64 = self.orientation.iter().map(|q| q * q).sum();
        let is_unit = (length - 1.0).abs() <= 1e-12;
        if !is_unit {
            return Err(invalid("orientation must be a unit quaternion"));
        }
        check_temperature("piece", self.temperature_k)
    }
}

fn check_temperature(of: &str, kelvin: f64) -> Result<(), BlockError> {
    if kelvin.is_finite() && kelvin > 0.0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "{of} temperature {kelvin} K must be finite and above zero"
        )))
    }
}

/// A fixed, endless flat surface.
#[derive(Clone, Debug, PartialEq)]
pub struct Floor {
    /// Material id.
    pub material: String,
    /// Unit vector pointing away from the solid side.
    pub normal: [f64; 3],
    /// Distance of the surface from the origin, along the normal, in m.
    pub offset: f64,
}

impl Floor {
    /// A level floor at this height.
    #[must_use]
    pub fn level(material: &str, height: f64) -> Self {
        Self {
            material: material.to_string(),
            normal: [0.0, 0.0, 1.0],
            offset: height,
        }
    }
}

/// Air that takes or gives heat.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Air {
    /// Air temperature in K.
    pub temperature_k: f64,
    /// Heat flow per area and kelvin in W/(m² K), for the air movement and
    /// radiation at hand. It belongs to the surroundings and not to a
    /// material, so it has to be given.
    pub heat_transfer: f64,
}

/// Everything around the piece.
#[derive(Clone, Debug, PartialEq)]
pub struct Surroundings {
    /// Pull of gravity in m/s².
    pub gravity: [f64; 3],
    /// The floor, if any.
    pub floor: Option<Floor>,
    /// The air, if any.
    pub air: Option<Air>,
}

impl Surroundings {
    /// Standard gravity along -z, with no floor and no air.
    #[must_use]
    pub fn earth() -> Self {
        Self {
            gravity: [0.0, 0.0, -STANDARD_GRAVITY],
            floor: None,
            air: None,
        }
    }

    fn validate(&self) -> Result<(), BlockError> {
        if !self.gravity.iter().all(|g| g.is_finite()) {
            return Err(invalid("gravity must be finite"));
        }
        if let Some(floor) = &self.floor
            && !((norm(floor.normal) - 1.0).abs() <= 1e-12 && floor.offset.is_finite())
        {
            return Err(invalid(
                "the floor needs a normal of length 1 and a finite offset",
            ));
        }
        if let Some(air) = &self.air {
            check_temperature("air", air.temperature_k)?;
            if !(air.heat_transfer.is_finite() && air.heat_transfer > 0.0) {
                return Err(invalid("heat transfer must be finite and positive"));
            }
        }
        Ok(())
    }
}

/// How large an effect may be and still be left out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerances {
    /// Bounces that cannot rise higher than this, in m, are not computed.
    pub rebound_height: f64,
    /// Temperature differences in K.
    pub temperature: f64,
    /// Forces compared with the weight, and changes of length compared with
    /// the length.
    pub fraction: f64,
}

impl Default for Tolerances {
    /// 1 mm, 0.1 K and 1 %.
    fn default() -> Self {
        Self {
            rebound_height: 1e-3,
            temperature: 0.1,
            fraction: 0.01,
        }
    }
}

/// One piece in its surroundings.
#[derive(Clone, Debug)]
pub struct Scene {
    piece: Piece,
    library: Library,
    surroundings: Surroundings,
    tolerances: Tolerances,
    start: State,
    motion: Motion,
    cooling: Option<Cooling>,
}

impl Scene {
    /// Put a piece into its surroundings, with the default tolerances.
    ///
    /// # Errors
    ///
    /// See [`Scene::with_tolerances`].
    pub fn new(
        piece: Piece,
        start: State,
        surroundings: Surroundings,
        library: Library,
    ) -> Result<Self, BlockError> {
        Self::with_tolerances(piece, start, surroundings, library, Tolerances::default())
    }

    /// Put a piece into its surroundings.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::Invalid`] for an impossible state, surroundings or
    /// tolerance, or a piece that starts inside the floor, and
    /// [`BlockError::Material`] when the floor material is unknown, or cooling
    /// needs a value that the piece's material does not have.
    pub fn with_tolerances(
        piece: Piece,
        start: State,
        surroundings: Surroundings,
        library: Library,
        tolerances: Tolerances,
    ) -> Result<Self, BlockError> {
        start.validate()?;
        surroundings.validate()?;
        for tolerance in [
            tolerances.rebound_height,
            tolerances.temperature,
            tolerances.fraction,
        ] {
            if !(tolerance.is_finite() && tolerance > 0.0) {
                return Err(invalid("tolerances must be finite and positive"));
            }
        }
        piece
            .material()
            .property_at("density", start.temperature_k)?;
        let surfaces = match &surroundings.floor {
            Some(floor) => {
                library.materials.get(&floor.material)?;
                Some(Surfaces::new(
                    library.pairs.clone(),
                    &piece.material().id,
                    &floor.material,
                ))
            }
            None => None,
        };
        let motion = Motion::new(
            &piece,
            &start,
            &surroundings,
            surfaces,
            tolerances.rebound_height,
        )?;
        let cooling = match surroundings.air {
            Some(air)
                if (start.temperature_k - air.temperature_k).abs() > tolerances.temperature =>
            {
                // The piece ends at the air temperature, so both must be valid.
                let material = piece.material();
                material.property_at("density", air.temperature_k)?;
                let middle = 0.5 * (start.temperature_k + air.temperature_k);
                Some(Cooling::new(Setup {
                    shape: piece.shape(),
                    mass: piece.mass(),
                    conductivity: material.require_at("thermal_conductivity", middle)?,
                    specific_heat: material.require_at("specific_heat", middle)?,
                    heat_transfer: air.heat_transfer,
                    start_k: start.temperature_k,
                    air_k: air.temperature_k,
                }))
            }
            _ => None,
        };
        Ok(Self {
            piece,
            library,
            surroundings,
            tolerances,
            start,
            motion,
            cooling,
        })
    }

    /// Supply a friction or bounce value for this piece on this floor. It is
    /// used only where the library has none, and the report marks it.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::Invalid`] without a floor, for a negative or
    /// non-finite value, or for a restitution above 1.
    pub fn assume(&mut self, property: PairProperty, value: f64) -> Result<(), BlockError> {
        self.motion
            .surfaces_mut()
            .ok_or_else(|| invalid("friction and bounce need a floor"))?
            .assume(property, value)
    }

    /// Move time forward by `seconds`.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::Material`] when a value is needed that the library
    /// does not have and nobody assumed. Time then stops just before it was
    /// needed, and the run can go on after [`Scene::assume`]. Returns
    /// [`BlockError::Solver`] if the contact solver fails, and
    /// [`BlockError::Invalid`] for a duration that is not finite and positive.
    pub fn advance(&mut self, seconds: f64) -> Result<(), BlockError> {
        if !(seconds.is_finite() && seconds > 0.0) {
            return Err(invalid(format!(
                "duration {seconds} s must be finite and positive"
            )));
        }
        let before = self.motion.time;
        let result = self.motion.advance(seconds);
        let elapsed = self.motion.time - before;
        if let Some(cooling) = &mut self.cooling
            && elapsed > 0.0
        {
            cooling.advance(elapsed);
        }
        result
    }

    /// The piece.
    #[must_use]
    pub fn piece(&self) -> &Piece {
        &self.piece
    }

    /// Time since the start in s.
    #[must_use]
    pub fn time(&self) -> f64 {
        self.motion.time
    }

    /// Whether the piece has stopped for good.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        self.motion.at_rest
    }

    /// Where the piece is now, how it moves and how warm it is.
    #[must_use]
    pub fn state(&self) -> State {
        let body = self.motion.body();
        let sphere = matches!(self.piece.shape(), crate::Shape::Sphere { .. });
        State {
            position: body.position,
            velocity: body.velocity,
            spin: body.angular_velocity,
            orientation: if sphere {
                self.start.orientation
            } else {
                body.orientation
            },
            temperature_k: self
                .cooling
                .as_ref()
                .map_or(self.start.temperature_k, Cooling::mean),
        }
    }

    /// Temperature at a point of the piece in its own coordinates, or `None`
    /// outside it.
    #[must_use]
    pub fn temperature_at(&self, point: [f64; 3]) -> Option<f64> {
        self.piece.shape().contains(point).then(|| {
            self.cooling
                .as_ref()
                .map_or(self.start.temperature_k, |cooling| cooling.at(point))
        })
    }

    /// Hits so far that were fast enough to bounce.
    #[must_use]
    pub fn hits(&self) -> &[Hit] {
        &self.motion.hits
    }

    /// Where the energy is and where it went.
    #[must_use]
    pub fn energy(&self) -> EnergyRecord {
        let ledger = self.motion.ledger;
        EnergyRecord {
            start: ledger.start,
            kinetic: self.motion.kinetic(),
            potential: self.motion.potential(),
            lost_in_hits: ledger.lost_in_hits,
            lost_in_contact: ledger.lost_in_contact,
            heat_to_air: self.cooling.as_ref().map_or(0.0, Cooling::to_air),
            heat_stored: self.cooling.as_ref().map_or(0.0, Cooling::stored),
        }
    }

    /// Everything worth knowing about the run so far.
    #[must_use]
    pub fn report(&self) -> Report {
        let energy = self.energy();
        Report {
            energy,
            hits: self.motion.hits.clone(),
            values: self.used_values(),
            effects: effects::list(&Facts {
                piece: &self.piece,
                surroundings: &self.surroundings,
                tolerances: &self.tolerances,
                materials: &self.library.materials,
                cooling: self.cooling.as_ref(),
                start_k: self.start.temperature_k,
                top_speed: self.motion.top_speed,
                touched: self.motion.touched,
                lost: energy.lost_in_hits + energy.lost_in_contact,
            }),
        }
    }

    fn used_values(&self) -> Vec<UsedValue> {
        let mut names = vec!["density"];
        if self.cooling.is_some() {
            names.extend(["specific_heat", "thermal_conductivity"]);
        }
        let material = self.piece.material();
        names
            .into_iter()
            .filter_map(|name| {
                let property = material.property(name)?;
                Some(UsedValue {
                    of: material.id.clone(),
                    name: name.to_string(),
                    value: property.value,
                    spread: Some(property.uncertainty),
                    unit: property.unit.clone(),
                    origin: Origin::Library(material.source_of(name)?.to_string()),
                })
            })
            .chain(
                self.motion
                    .surfaces()
                    .into_iter()
                    .flat_map(|surfaces| surfaces.used().iter().cloned()),
            )
            .collect()
    }
}
