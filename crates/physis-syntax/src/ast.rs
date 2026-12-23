//! AST nodes for the seven declaration forms in the language reference.

// TODO(stage1): replace the placeholders with the parsed declaration bodies.

/// A top-level declaration.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Placeholder,
}

/// `domain Tank : Volume3D<m> [box: ..., adaptive: ...]`
#[derive(Debug, Clone, PartialEq)]
pub struct Domain;

/// `material Water { rho0: 998.0<kg/m³>, ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct Material;

/// `species O2 in O2_blood { ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct Species;

/// `field T : Scalar<K> @Cell over Tank = 293.15<K>`
#[derive(Debug, Clone, PartialEq)]
pub struct Field;

/// `body Sphere : RigidBody<Steel> { ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct Body;

/// `population Cells : Agents<...> over Tissue { ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct Population;

/// `law FluidThermal(m: Water) over Tank conserves energy { ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct Law;

/// `reaction AerobicRespiration over Tissue conserves atoms, energy { ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct Reaction;

/// `couple FluidSolid on S = ∂(Tank ∩ Sphere) { ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct Couple;

/// `solve ThermalDrop for 5.0<s> { ... }`
#[derive(Debug, Clone, PartialEq)]
pub struct Solve;
