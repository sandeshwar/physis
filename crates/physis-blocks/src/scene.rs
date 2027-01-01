//! Objects in their surroundings, moving through time.

use physis_materials::pairs::PairProperty;

use crate::effects::{self, Facts, HeatFlow};
use crate::field::{self, Field};
use crate::heat::{Cooling, Setup};
use crate::motion::{Motion, Split};
use crate::object::Part;
use crate::report::{Break, EnergyRecord, Hanging, Hit, Load, Origin, Report, UsedValue};
use crate::surfaces::Surfaces;
use crate::vector::{add, norm, rotate, sub};
use crate::{BlockError, Library, Object, Piece, Shape, invalid};

/// Standard gravity in m/s².
const STANDARD_GRAVITY: f64 = 9.806_65;

/// Position, motion and temperature of a piece or object.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    /// Balance point in m.
    pub position: [f64; 3],
    /// Velocity of the balance point in m/s.
    pub velocity: [f64; 3],
    /// Turning rate about the balance point in rad/s, in world axes.
    pub spin: [f64; 3],
    /// Unit quaternion `[w, x, y, z]` from the object's axes to world axes. It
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
        check_temperature("starting", self.temperature_k)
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

/// A pin around which two things turn.
///
/// Both ends of the pin are held, so nothing wobbles. It turns without friction,
/// has no mass and never breaks. The two things still touch each other elsewhere,
/// which is how a door finds its stop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hinge {
    /// Middle of the pin at the start, in m and world coordinates.
    pub at: [f64; 3],
    /// Direction of the pin at the start, of any length.
    pub axis: [f64; 3],
    /// Length of the pin in m. A short one has to pull harder to keep something
    /// from tilting.
    pub length: f64,
}

/// Everything around the objects.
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

/// Lowest and highest temperature among pieces and air, in K.
fn range(warmth: &[f64], air: Option<Air>) -> (f64, f64) {
    let all = || {
        warmth
            .iter()
            .copied()
            .chain(air.map(|air| air.temperature_k))
    };
    (
        all().fold(f64::INFINITY, f64::min),
        all().fold(f64::NEG_INFINITY, f64::max),
    )
}

/// An object in the scene.
#[derive(Clone, Debug)]
struct Thing {
    object: Object,
    start: State,
    /// Starting temperature of each piece in K.
    warmth: Vec<f64>,
    heat: Heat,
}

/// Temperature of an object.
#[derive(Clone, Debug)]
enum Heat {
    /// It stays at the starting temperature.
    Steady,
    /// One piece that started with one temperature.
    Piece(Cooling),
    /// Several glued pieces.
    Pieces(Field),
}

impl Heat {
    fn advance(&mut self, seconds: f64) {
        match self {
            Self::Steady => {}
            Self::Piece(cooling) => cooling.advance(seconds),
            Self::Pieces(field) => field.advance(seconds),
        }
    }

    fn to_air(&self) -> f64 {
        match self {
            Self::Steady => 0.0,
            Self::Piece(cooling) => cooling.to_air(),
            Self::Pieces(field) => field.to_air(),
        }
    }

    fn stored(&self) -> f64 {
        match self {
            Self::Steady => 0.0,
            Self::Piece(cooling) => cooling.stored(),
            Self::Pieces(field) => field.stored(),
        }
    }
}

impl Thing {
    /// Average temperature of each piece in K.
    fn kelvin(&self) -> Vec<f64> {
        match &self.heat {
            Heat::Steady => self.warmth.clone(),
            Heat::Piece(cooling) => vec![cooling.mean()],
            Heat::Pieces(field) => (0..self.warmth.len())
                .map(|piece| field.mean_of(piece))
                .collect(),
        }
    }

    /// Temperature in K at a point in the coordinates of a piece.
    fn at(&self, piece: usize, point: [f64; 3]) -> f64 {
        match &self.heat {
            Heat::Steady => self.warmth[piece],
            Heat::Piece(cooling) => cooling.at(point),
            Heat::Pieces(field) => field.at(piece, point),
        }
    }

    fn mean_k(&self) -> f64 {
        match &self.heat {
            Heat::Steady => {
                let pieces = || self.object.pieces().zip(&self.warmth);
                let mass: f64 = pieces().map(|((_, piece), _)| piece.mass()).sum();
                let above = |((_, piece), kelvin): ((_, &Piece), &f64)| {
                    piece.mass() / mass * (kelvin - self.warmth[0])
                };
                self.warmth[0] + pieces().map(above).sum::<f64>()
            }
            Heat::Piece(cooling) => cooling.mean(),
            Heat::Pieces(field) => field.mean(),
        }
    }
}

/// Objects in their surroundings.
#[derive(Clone, Debug)]
pub struct Scene {
    things: Vec<Thing>,
    library: Library,
    surroundings: Surroundings,
    tolerances: Tolerances,
    motion: Motion,
    /// Heat given to the air and heat stored, in J, by objects before they broke.
    before: [f64; 2],
}

impl Scene {
    /// Put one piece or object into its surroundings, with the default
    /// tolerances.
    ///
    /// # Errors
    ///
    /// See [`Scene::empty`] and [`Scene::add`].
    pub fn new(
        object: impl Into<Object>,
        start: State,
        surroundings: Surroundings,
        library: Library,
    ) -> Result<Self, BlockError> {
        Self::with_tolerances(object, start, surroundings, library, Tolerances::default())
    }

    /// Put one piece or object into its surroundings.
    ///
    /// # Errors
    ///
    /// See [`Scene::empty`] and [`Scene::add`].
    pub fn with_tolerances(
        object: impl Into<Object>,
        start: State,
        surroundings: Surroundings,
        library: Library,
        tolerances: Tolerances,
    ) -> Result<Self, BlockError> {
        let mut scene = Self::empty(surroundings, library, tolerances)?;
        scene.add(object, start)?;
        Ok(scene)
    }

    /// Surroundings without any object yet.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::Invalid`] for impossible surroundings or
    /// tolerances, and [`BlockError::Material`] when the floor material is
    /// unknown.
    pub fn empty(
        surroundings: Surroundings,
        library: Library,
        tolerances: Tolerances,
    ) -> Result<Self, BlockError> {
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
        let ground = match &surroundings.floor {
            Some(floor) => Some(library.materials.get(&floor.material)?.clone()),
            None => None,
        };
        let motion = Motion::new(
            surroundings.gravity,
            surroundings.floor.clone(),
            ground,
            Surfaces::new(library.pairs.clone()),
            tolerances.rebound_height,
        );
        Ok(Self {
            things: Vec::new(),
            library,
            surroundings,
            tolerances,
            motion,
            before: [0.0; 2],
        })
    }

    /// Add a piece or an object before time starts, and return its number:
    /// zero for the first one.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::Invalid`] for an impossible state, a name that is
    /// taken, an object that starts inside the floor or another object, and
    /// after time has moved. Returns [`BlockError::Material`] when cooling
    /// needs a value that a material does not have.
    pub fn add(&mut self, object: impl Into<Object>, start: State) -> Result<usize, BlockError> {
        let object = object.into();
        start.validate()?;
        if self.motion.time > 0.0 {
            return Err(invalid("objects must be added before time moves"));
        }
        if self
            .things
            .iter()
            .any(|thing| thing.object.name() == object.name())
        {
            return Err(invalid(format!(
                "the scene already has an object called {}",
                object.name()
            )));
        }
        let warmth = vec![start.temperature_k; object.pieces().count()];
        let heat = self.heat_of(&object, &warmth)?;
        self.motion.add(&object, &start)?;
        self.things.push(Thing {
            object,
            start,
            warmth,
            heat,
        });
        Ok(self.things.len() - 1)
    }

    /// Let an object turn on a hinge, before time starts. `base` is the object
    /// that holds it, or `None` for the ground that the floor belongs to.
    ///
    /// ```
    /// use physis_blocks::*;
    ///
    /// // A steel bar of 1 m that hangs from one end, held level at first.
    /// let library = Library::builtin()?;
    /// let bar = Piece::new(Shape::Box { size: [1.0, 0.02, 0.02] }, "structural_steel", &library)?;
    /// let surroundings = Surroundings {
    ///     floor: Some(Floor::level("structural_steel", 0.0)),
    ///     ..Surroundings::earth()
    /// };
    /// let start = State::at([0.0, 0.0, 2.0], 293.15);
    /// let mut scene = Scene::new(bar, start, surroundings, library)?;
    /// let pin = Hinge { at: [-0.5, 0.0, 2.0], axis: [0.0, 1.0, 0.0], length: 0.04 };
    /// scene.hinge(0, None, pin)?;
    ///
    /// scene.advance(1.0)?;
    /// let end = scene.world_point(0, [-0.5, 0.0, 0.0]);
    /// assert!((end[0] + 0.5).abs() < 1e-9 && (end[2] - 2.0).abs() < 1e-9);
    /// # Ok::<(), BlockError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::Invalid`] after time has moved, for an impossible
    /// hinge, for one on a ball or farther from an object than its own length,
    /// without a floor or object to hold it, and if the two sides start with
    /// speeds that tear it apart.
    ///
    /// # Panics
    ///
    /// Panics if [`Scene::add`] did not return these numbers.
    pub fn hinge(
        &mut self,
        index: usize,
        base: Option<usize>,
        hinge: Hinge,
    ) -> Result<(), BlockError> {
        if self.motion.time > 0.0 {
            return Err(invalid("hinges must be added before time moves"));
        }
        if base == Some(index) {
            return Err(invalid(format!(
                "{} cannot hang from itself",
                self.things[index].object.name()
            )));
        }
        self.motion.hinge(index, base, &hinge)
    }

    /// Give one piece of an object its own starting temperature, before time
    /// starts.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::Invalid`] for an impossible temperature, a piece
    /// that does not exist, and after time has moved. Returns
    /// [`BlockError::Material`] when the heat flow needs a value that a material
    /// does not have.
    ///
    /// # Panics
    ///
    /// Panics if [`Scene::add`] did not return this number.
    pub fn set_temperature(
        &mut self,
        index: usize,
        piece: &str,
        kelvin: f64,
    ) -> Result<(), BlockError> {
        check_temperature("starting", kelvin)?;
        if self.motion.time > 0.0 {
            return Err(invalid("temperatures must be set before time moves"));
        }
        let thing = &self.things[index];
        let position = thing.object.pieces().position(|(name, _)| name == piece);
        let position = position
            .ok_or_else(|| invalid(format!("{} has no piece {piece}", thing.object.name())))?;
        let mut warmth = thing.warmth.clone();
        warmth[position] = kelvin;
        let heat = self.heat_of(&thing.object, &warmth)?;
        let thing = &mut self.things[index];
        thing.warmth = warmth;
        thing.heat = heat;
        Ok(())
    }

    fn heat_of(&self, object: &Object, warmth: &[f64]) -> Result<Heat, BlockError> {
        for ((_, piece), &kelvin) in object.pieces().zip(warmth) {
            piece.material().property_at("density", kelvin)?;
        }
        let air = self.surroundings.air;
        let (lowest, highest) = range(warmth, air);
        // The temperature inside a shard is no product of simple profiles.
        let shard = |piece: &Piece| matches!(piece.shape(), Shape::Shard { .. });
        let single =
            object.pieces().count() == 1 && !object.pieces().any(|(_, piece)| shard(piece));
        if highest - lowest <= self.tolerances.temperature {
            return Ok(Heat::Steady);
        }
        let middle = 0.5 * (lowest + highest);
        if let (true, Some(air)) = (single, air) {
            let (_, piece) = object.pieces().next().ok_or_else(|| invalid("no piece"))?;
            // The piece ends at the air temperature, so both must be valid.
            let material = piece.material();
            material.property_at("density", air.temperature_k)?;
            return Ok(Heat::Piece(Cooling::new(Setup {
                shape: piece.shape(),
                mass: piece.mass(),
                conductivity: material.require_at("thermal_conductivity", middle)?,
                specific_heat: material.require_at("specific_heat", middle)?,
                heat_transfer: air.heat_transfer,
                start_k: warmth[0],
                air_k: air.temperature_k,
            })));
        }
        for material in object.materials() {
            material.property_at("density", lowest)?;
            material.property_at("density", highest)?;
        }
        Ok(Heat::Pieces(self.field_of(object, warmth, middle)?))
    }

    /// Cells for the temperature inside an object, with material values at
    /// `middle`.
    fn field_of(&self, object: &Object, warmth: &[f64], middle: f64) -> Result<Field, BlockError> {
        let air = self.surroundings.air;
        let all = |solids: &mut dyn Iterator<Item = &Piece>| {
            solids
                .map(|piece| field::values(piece, middle))
                .collect::<Result<Vec<_>, _>>()
        };
        let pieces = all(&mut object.parts().iter().map(|part| &part.piece))?;
        let layers = all(&mut object.layers().iter().map(|layer| &layer.piece))?;
        let remains = all(&mut object.remains().iter().map(|left| &left.piece))?;
        Ok(Field::new(&field::Setup {
            object,
            pieces: &pieces,
            layers: &layers,
            remains: &remains,
            start_k: warmth,
            air: air.map(|air| (air.temperature_k, air.heat_transfer)),
        }))
    }

    /// Replace an object by its parts. Each takes over the temperatures of
    /// its place in the whole.
    fn split(&mut self, split: Split) -> Result<(), BlockError> {
        let old = self.things[split.index].clone();
        let (lowest, highest) = range(&old.warmth, self.surroundings.air);
        let kelvin = old.kelvin();
        let mut parts = Vec::new();
        let mut fields = Vec::new();
        for (k, fragment) in split.fragments.into_iter().enumerate() {
            let warmth: Vec<f64> = fragment.from.iter().map(|&(p, _)| old.warmth[p]).collect();
            if !matches!(old.heat, Heat::Steady) {
                let now: Vec<f64> = fragment.from.iter().map(|&(p, _)| kelvin[p]).collect();
                let middle = 0.5 * (lowest + highest);
                let mut field = self.field_of(&fragment.object, &now, middle)?;
                field.take_over(|piece, point| {
                    let (whole, place) = &fragment.from[piece];
                    old.at(*whole, place.outward(point))
                });
                fields.push(field);
            }
            let number = if k == 0 {
                split.index
            } else {
                self.things.len()
            };
            let thing = Thing {
                object: fragment.object,
                start: old.start,
                warmth,
                heat: Heat::Steady,
            };
            parts.push((number, thing));
        }
        if !fields.is_empty() {
            // The cells lie elsewhere now, so a little heat is missing or too
            // much. The parts together must hold what the whole did.
            let capacity: f64 = fields.iter().map(Field::capacity).sum();
            let heat: f64 = fields.iter().map(|f| f.capacity() * f.mean()).sum();
            let shift = old.mean_k() - heat / capacity;
            for field in &mut fields {
                field.shift(shift);
            }
        }
        self.before[0] += old.heat.to_air();
        self.before[1] += old.heat.stored();
        let heats = fields.into_iter().map(Heat::Pieces);
        for ((_, thing), heat) in parts.iter_mut().zip(heats) {
            thing.heat = heat;
        }
        for (number, thing) in parts {
            self.motion.set_warmth(number, thing.kelvin());
            if number < self.things.len() {
                self.things[number] = thing;
            } else {
                self.things.push(thing);
            }
        }
        Ok(())
    }

    /// Supply a friction or bounce value when only one pair of materials can
    /// touch, such as one piece on a floor. It is used only where the library
    /// has none, and the report marks it.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::Invalid`] when no two materials or several pairs
    /// of them can touch, for a negative or non-finite value, or for a
    /// restitution above 1.
    pub fn assume(&mut self, property: PairProperty, value: f64) -> Result<(), BlockError> {
        let pairs = self.touching_pairs();
        match pairs.as_slice() {
            [] => Err(invalid("friction and bounce need two things that touch")),
            [(a, b)] => self.motion.surfaces.assume(a, b, property, value),
            _ => Err(invalid(format!(
                "several pairs of materials can touch, so use assume_between for one of: {}",
                pairs
                    .iter()
                    .map(|(a, b)| format!("{a} + {b}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))),
        }
    }

    /// Supply a friction or bounce value for two materials, in any order. It is
    /// used only where the library has none, and the report marks it.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::Material`] for an unknown material, and
    /// [`BlockError::Invalid`] for a negative or non-finite value, or a
    /// restitution above 1.
    pub fn assume_between(
        &mut self,
        a: &str,
        b: &str,
        property: PairProperty,
        value: f64,
    ) -> Result<(), BlockError> {
        self.library.materials.get(a)?;
        self.library.materials.get(b)?;
        self.motion.surfaces.assume(a, b, property, value)
    }

    /// Supply the stiffness or strength of a material, in SI units:
    /// `youngs_modulus`, `poisson_ratio`, `yield_strength`, `tensile_strength`,
    /// `flexural_strength`, `compressive_strength`, `fracture_toughness` (in
    /// Pa m^(1/2)) or `fracture_energy` (in J/m²). It is used only where the
    /// library has none for the temperature at hand, and the report marks it.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::Material`] for an unknown material, and
    /// [`BlockError::Invalid`] for another property or an impossible value.
    pub fn assume_of(
        &mut self,
        material: &str,
        property: &str,
        value: f64,
    ) -> Result<(), BlockError> {
        self.library.materials.get(material)?;
        self.motion.solids_mut().assume(material, property, value)
    }

    /// Materials that can touch each other, once each. Pieces of one object
    /// cannot.
    fn touching_pairs(&self) -> Vec<(String, String)> {
        let materials = |thing: &Thing| -> Vec<String> {
            let pieces = thing.object.pieces();
            pieces
                .map(|(_, piece)| piece.material().id.clone())
                .collect()
        };
        let mut pairs: Vec<(String, String)> = Vec::new();
        for (index, thing) in self.things.iter().enumerate() {
            let floor = self.surroundings.floor.iter();
            let others: Vec<String> = floor
                .map(|floor| floor.material.clone())
                .chain(self.things[index + 1..].iter().flat_map(materials))
                .collect();
            for a in materials(thing) {
                for b in &others {
                    let known = pairs
                        .iter()
                        .any(|(x, y)| (x, y) == (&a, b) || (y, x) == (&a, b));
                    if !known {
                        pairs.push((a.clone(), b.clone()));
                    }
                }
            }
        }
        pairs
    }

    /// Move time forward by `seconds`.
    ///
    /// # Errors
    ///
    /// Returns [`BlockError::Material`] when a value is needed that the library
    /// does not have and nobody assumed. Time then stops just before it was
    /// needed, and the run can go on after [`Scene::assume`] or
    /// [`Scene::assume_between`]. Returns [`BlockError::Solver`] if the contact
    /// solver fails, and [`BlockError::Invalid`] for a duration that is not
    /// finite and positive.
    ///
    /// Objects can break on the way; see [`Scene::breaks`].
    pub fn advance(&mut self, seconds: f64) -> Result<(), BlockError> {
        if !(seconds.is_finite() && seconds > 0.0) {
            return Err(invalid(format!(
                "duration {seconds} s must be finite and positive"
            )));
        }
        let end = self.motion.time + seconds;
        for index in 0..self.things.len() {
            let kelvin = self.things[index].kelvin();
            self.motion.set_warmth(index, kelvin);
        }
        loop {
            let before = self.motion.time;
            let result = self.motion.advance(end);
            let elapsed = self.motion.time - before;
            if elapsed > 0.0 {
                for thing in &mut self.things {
                    thing.heat.advance(elapsed);
                }
            }
            match result? {
                Some(split) => self.split(split)?,
                None => return Ok(()),
            }
        }
    }

    /// Time since the start in s.
    #[must_use]
    pub fn time(&self) -> f64 {
        self.motion.time
    }

    /// Whether everything has stopped for good.
    #[must_use]
    pub fn is_at_rest(&self) -> bool {
        (0..self.things.len()).all(|index| self.motion.at_rest(index))
    }

    /// The object with this number.
    ///
    /// # Panics
    ///
    /// Panics if [`Scene::add`] did not return this number.
    #[must_use]
    pub fn object(&self, index: usize) -> &Object {
        &self.things[index].object
    }

    /// State of the first object; see [`Scene::state_of`].
    #[must_use]
    pub fn state(&self) -> State {
        self.state_of(0)
    }

    /// Where an object is now, how it moves and how warm it is. The position is
    /// that of its balance point.
    ///
    /// # Panics
    ///
    /// Panics if [`Scene::add`] did not return this number.
    #[must_use]
    pub fn state_of(&self, index: usize) -> State {
        let thing = &self.things[index];
        let body = self.motion.body(index);
        let (_, first) = thing.object.pieces().next().expect("an object has a piece");
        let sphere = matches!(first.shape(), crate::Shape::Sphere { .. });
        State {
            position: body.position,
            velocity: body.velocity,
            spin: body.angular_velocity,
            orientation: if sphere {
                thing.start.orientation
            } else {
                body.orientation
            },
            temperature_k: thing.mean_k(),
        }
    }

    /// World position of a point given in an object's own coordinates.
    ///
    /// # Panics
    ///
    /// Panics if [`Scene::add`] did not return this number.
    #[must_use]
    pub fn world_point(&self, index: usize, point: [f64; 3]) -> [f64; 3] {
        let state = self.state_of(index);
        let from_balance = sub(point, self.things[index].object.balance_point());
        add(state.position, rotate(state.orientation, from_balance))
    }

    /// Temperature at a point of the first object; see
    /// [`Scene::temperature_in`].
    #[must_use]
    pub fn temperature_at(&self, point: [f64; 3]) -> Option<f64> {
        self.temperature_in(0, point)
    }

    /// Temperature at a point in an object's own coordinates, or `None` outside
    /// its pieces.
    ///
    /// # Panics
    ///
    /// Panics if [`Scene::add`] did not return this number.
    #[must_use]
    pub fn temperature_in(&self, index: usize, point: [f64; 3]) -> Option<f64> {
        let thing = &self.things[index];
        let inside = |part: &Part| part.piece.shape().contains(part.place.inward(point));
        let piece = thing.object.parts().iter().position(inside)?;
        let local = thing.object.parts()[piece].place.inward(point);
        Some(thing.at(piece, local))
    }

    /// Hits so far that were fast enough to bounce.
    #[must_use]
    pub fn hits(&self) -> &[Hit] {
        &self.motion.hits
    }

    /// What broke so far. The first part of a broken object keeps its number and
    /// its name, and the second one gets the next free number.
    #[must_use]
    pub fn breaks(&self) -> &[Break] {
        &self.motion.breaks
    }

    /// Highest load so far of each piece and layer of glue that could be
    /// checked.
    #[must_use]
    pub fn loads(&self) -> &[Load] {
        &self.motion.loads
    }

    /// The hinges, in the order in which they were added, and the highest force on
    /// each. After a break, a hinge stays with the part that is nearest to it.
    #[must_use]
    pub fn hinges(&self) -> Vec<Hanging> {
        self.motion.hanging()
    }

    /// Number of objects, parts of broken ones included.
    #[must_use]
    pub fn count(&self) -> usize {
        self.things.len()
    }

    /// Where the energy is and where it went.
    #[must_use]
    pub fn energy(&self) -> EnergyRecord {
        let ledger = self.motion.ledger;
        let sum =
            |of: fn(&Heat) -> f64| -> f64 { self.things.iter().map(|thing| of(&thing.heat)).sum() };
        EnergyRecord {
            start: ledger.start,
            kinetic: self.motion.kinetic(),
            potential: self.motion.potential(),
            lost_in_hits: ledger.lost_in_hits,
            lost_in_contact: ledger.lost_in_contact,
            lost_in_breaks: ledger.lost_in_breaks,
            heat_to_air: self.before[0] + sum(Heat::to_air),
            heat_stored: self.before[1] + sum(Heat::stored),
        }
    }

    /// Everything worth knowing about the run so far.
    #[must_use]
    pub fn report(&self) -> Report {
        let energy = self.energy();
        Report {
            energy,
            hits: self.motion.hits.clone(),
            breaks: self.motion.breaks.clone(),
            loads: self.motion.loads.clone(),
            hinges: self.motion.hanging(),
            values: self.used_values(),
            effects: self
                .things
                .iter()
                .enumerate()
                .flat_map(|(index, thing)| {
                    effects::list(&Facts {
                        object: &thing.object,
                        surroundings: &self.surroundings,
                        tolerances: &self.tolerances,
                        materials: &self.library.materials,
                        heat: match &thing.heat {
                            Heat::Steady => HeatFlow::Off,
                            Heat::Piece(cooling) => HeatFlow::Piece(cooling),
                            Heat::Pieces(_) => HeatFlow::Pieces,
                        },
                        difference: {
                            let (lowest, highest) = range(&thing.warmth, self.surroundings.air);
                            highest - lowest
                        },
                        top_speed: self.motion.top_speed(index),
                        hangs: self.motion.hangs(index),
                        touched: self.motion.touched(index),
                        lost: energy.lost_in_hits + energy.lost_in_contact + energy.lost_in_breaks,
                        strength: self.motion.strength(index),
                        no_force: self.motion.no_force(index),
                    })
                })
                .collect(),
        }
    }

    fn used_values(&self) -> Vec<UsedValue> {
        let mut values: Vec<UsedValue> = Vec::new();
        for thing in &self.things {
            let mut names = vec!["density"];
            if !matches!(thing.heat, Heat::Steady) {
                names.extend(["specific_heat", "thermal_conductivity"]);
            }
            for material in thing.object.materials() {
                for name in &names {
                    let (Some(property), Some(source)) =
                        (material.property(name), material.source_of(name))
                    else {
                        continue;
                    };
                    let value = UsedValue {
                        of: material.id.clone(),
                        name: (*name).to_string(),
                        value: property.value,
                        spread: Some(property.uncertainty),
                        unit: property.unit.clone(),
                        origin: Origin::Library(source.to_string()),
                    };
                    if !values.contains(&value) {
                        values.push(value);
                    }
                }
            }
        }
        values.extend(self.motion.surfaces.used().iter().cloned());
        values
    }
}
