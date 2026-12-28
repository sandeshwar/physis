//! Geometric optics in three dimensions, with distances in metres. Each
//! dielectric has a real, positive, uniform index of refraction. Interfaces
//! are smooth, lossless and nonmagnetic. Use [interface] for a single
//! encounter, or [Scene] for repeated refractions and reflections.
//!
//! [Scene::trace] follows the transmitted ray wherever one exists. Fresnel
//! reflection reduces that ray's power. Each [Bounce] also records the other
//! branch's direction and power. Reflections from mirrors and total internal
//! reflections retain all incident power. The unpolarized approximation is
//! reapplied at each encounter. These rays do not model interference,
//! diffraction, polarization history, scattering or a coherent electric field.
//!
//! Use disjoint or strictly nested solids. Do not start on a surface or aim
//! at a polygon edge, tangent or shared boundary where the material change
//! or surface normal is ambiguous.

use crate::geometry::{Mesh, along, cross, dot, finite, norm, sub, unit};
type Vec3 = [f64; 3];

/// Unit outgoing directions and the fraction of incident power reflected.
/// The transmitted direction is absent at and beyond the critical angle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Split {
    pub reflected: Vec3,
    pub transmitted: Option<Vec3>,
    pub reflectance: f64,
}

fn check_index(index: f64) -> Result<(), String> {
    if !index.is_finite() || index <= 0. {
        return Err("optical index must be positive and finite".into());
    }
    Ok(())
}

fn normalized(v: Vec3) -> Result<Vec3, String> {
    unit(v).ok_or_else(|| "expected a finite nonzero optical direction or normal".into())
}

fn reflect(d: Vec3, n: Vec3) -> Result<Vec3, String> {
    normalized(along(d, n, -2. * dot(d, n)))
}

/// Snell refraction and unpolarized Fresnel power at an interface. Supply
/// the direction of travel and either sign of the geometric surface normal.
/// `n_from` is the index in the incident medium and `n_to` the one across it.
pub fn interface(incident: Vec3, normal: Vec3, n_from: f64, n_to: f64) -> Result<Split, String> {
    check_index(n_from)?;
    check_index(n_to)?;
    let d = normalized(incident)?;
    let mut n = normalized(normal)?;
    if dot(n, d) > 0. {
        n = n.map(|x| -x);
    }
    let reflected = reflect(d, n)?;
    if n_from == n_to {
        return Ok(Split {
            reflected,
            transmitted: Some(d),
            reflectance: 0.,
        });
    }
    let ratio = n_from / n_to;
    if !ratio.is_finite() || ratio == 0. {
        return Err("refractive-index ratio is out of range".into());
    }
    // (n × d) × n is the tangential component. Using its magnitude
    // directly retains the small angle of nearly axial rays through lenses.
    let plane = cross(n, d);
    let sin_t = ratio * norm(plane);
    if sin_t >= 1. {
        return Ok(Split {
            reflected,
            transmitted: None,
            reflectance: 1.,
        });
    }
    let ci = (-dot(d, n)).clamp(0., 1.);
    let ct = ((1. - sin_t) * (1. + sin_t)).sqrt();
    let tangent = cross(plane, n).map(|x| ratio * x);
    let transmitted = normalized(along(tangent, n, -ct))?;
    let scale = n_from.max(n_to);
    let (a, b) = (n_from / scale, n_to / scale);
    let fresnel = |x: f64, y: f64| ((x - y) / (x + y)).powi(2);
    let reflectance = 0.5 * (fresnel(a * ci, b * ct) + fresnel(a * ct, b * ci));
    if !reflectance.is_finite() {
        return Err("Fresnel coefficient out of range".into());
    }
    Ok(Split {
        reflected,
        transmitted: Some(transmitted),
        reflectance,
    })
}

/// A surface encounter. The object index refers to scene insertion order.
/// Reflected power is a fraction of the original incident beam. When the
/// path follows a reflection, that power remains on the primary ray.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounce {
    pub object: usize,
    pub point: Vec3,
    /// Unit normal directed toward the incident medium.
    pub normal: Vec3,
    pub incoming: Vec3,
    pub outgoing: Vec3,
    /// True when the path follows the reflected branch.
    pub reflected: bool,
    pub reflected_direction: Vec3,
    pub reflected_power: f64,
    /// Fraction of power reflected at this particular surface.
    pub reflectance: f64,
}

/// Primary path and its remaining power. A path cut off by the hit budget
/// reports `escaped == false` only when another surface is in its path.
#[derive(Debug, Clone, PartialEq)]
pub struct Trace {
    pub hits: Vec<Bounce>,
    pub direction: Vec3,
    pub power: f64,
    pub escaped: bool,
}

#[derive(Debug, Clone)]
enum Surface {
    Sphere { center: Vec3, radius: f64 },
    Triangles(Mesh),
}

#[derive(Debug, Clone)]
struct Object {
    shape: Surface,
    index: Option<f64>,
}

#[derive(Debug, Copy, Clone)]
struct Crossing {
    distance: f64,
    point: Vec3,
    normal: Vec3,
}

impl Surface {
    fn contains(&self, p: Vec3) -> Result<bool, String> {
        match self {
            Self::Sphere { center, radius } => Ok(norm(sub(p, *center)) < *radius),
            Self::Triangles(m) => m.contains(p),
        }
    }
    fn first(&self, p: Vec3, d: Vec3) -> Option<Crossing> {
        match self {
            Self::Triangles(m) => m.ray_hit(p, d).map(|h| Crossing {
                distance: h.distance,
                point: h.point,
                normal: h.normal,
            }),
            Self::Sphere { center, radius } => {
                let offset = sub(*center, p);
                let mid = dot(offset, d);
                // Work with perpendicular distance to avoid subtracting
                // squared distances from a distant light source.
                let separation = norm(cross(offset, d));
                if separation >= *radius {
                    return None;
                }
                let half = ((radius - separation) * (radius + separation)).sqrt();
                let tol = 64. * f64::EPSILON * radius.max(mid.abs());
                let distance = if mid - half > tol {
                    mid - half
                } else {
                    mid + half
                };
                if !distance.is_finite() || distance <= tol {
                    return None;
                }
                let point = along(p, d, distance);
                let normal = unit(sub(point, *center))?;
                Some(Crossing {
                    distance,
                    point,
                    normal,
                })
            }
        }
    }
}

/// Objects embedded in a transparent background. Non-intersecting spheres
/// and arbitrary closed meshes can serve as lenses or prisms. Mirrors can
/// also be open triangle surfaces.
#[derive(Debug, Clone)]
pub struct Scene {
    ambient: f64,
    objects: Vec<Object>,
}

impl Scene {
    pub fn new(ambient_index: f64) -> Result<Self, String> {
        check_index(ambient_index)?;
        Ok(Self {
            ambient: ambient_index,
            objects: Vec::new(),
        })
    }
    pub fn add_sphere(&mut self, center: Vec3, radius: f64, index: f64) -> Result<(), String> {
        check_index(index)?;
        if !finite(center)
            || radius <= 0.
            || !(radius * radius).is_finite()
            || radius * radius == 0.
            || center.iter().any(|&x| x + radius == x || x - radius == x)
        {
            return Err("invalid optical sphere center or radius".into());
        }
        self.objects.push(Object {
            shape: Surface::Sphere { center, radius },
            index: Some(index),
        });
        Ok(())
    }
    pub fn add_mesh(&mut self, mesh: Mesh, index: f64) -> Result<(), String> {
        check_index(index)?;
        mesh.validate_solid()?;
        self.objects.push(Object {
            shape: Surface::Triangles(mesh),
            index: Some(index),
        });
        Ok(())
    }
    pub fn add_mirror(&mut self, mesh: Mesh) {
        self.objects.push(Object {
            shape: Surface::Triangles(mesh),
            index: None,
        });
    }
    fn first(&self, p: Vec3, d: Vec3) -> Option<(usize, Crossing)> {
        self.objects
            .iter()
            .enumerate()
            .filter_map(|(id, obj)| obj.shape.first(p, d).map(|hit| (id, hit)))
            .min_by(|a, b| a.1.distance.total_cmp(&b.1.distance))
    }
    fn medium(&self, stack: &[usize]) -> f64 {
        stack
            .last()
            .and_then(|&id| self.objects[id].index)
            .unwrap_or(self.ambient)
    }

    /// Trace a unit-power ray, recording at most `max_hits` interfaces.
    /// The input direction is normalized. An origin inside nested solids
    /// starts in the innermost medium.
    pub fn trace(&self, origin: Vec3, direction: Vec3, max_hits: usize) -> Result<Trace, String> {
        if !finite(origin) {
            return Err("ray origin must be finite".into());
        }
        let mut p = origin;
        let mut d = normalized(direction)?;
        // For nested objects a ray exits the innermost one first.
        let mut enclosing = Vec::new();
        for (id, obj) in self.objects.iter().enumerate() {
            if obj.index.is_some() && obj.shape.contains(p)? {
                let exit = obj
                    .shape
                    .first(p, d)
                    .ok_or("ray starts on an ambiguous boundary")?;
                enclosing.push((id, exit.distance));
            }
        }
        enclosing.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut media: Vec<_> = enclosing.into_iter().map(|(id, _)| id).collect();
        let mut hits = Vec::new();
        let mut power = 1.;
        while let Some((id, hit)) = self.first(p, d) {
            if hits.len() == max_hits {
                return Ok(Trace {
                    hits,
                    direction: d,
                    power,
                    escaped: false,
                });
            }
            let normal = if dot(d, hit.normal) > 0. {
                hit.normal.map(|x| -x)
            } else {
                hit.normal
            };
            let split = if let Some(index) = self.objects[id].index {
                let leaving = media.last() == Some(&id);
                let to = if leaving {
                    self.medium(&media[..media.len() - 1])
                } else if media.contains(&id) {
                    return Err("dielectric surfaces overlap".into());
                } else {
                    index
                };
                let split = interface(d, normal, self.medium(&media), to)?;
                if split.transmitted.is_some() {
                    if leaving {
                        media.pop();
                    } else {
                        media.push(id);
                    }
                }
                split
            } else {
                Split {
                    reflected: reflect(d, normal)?,
                    transmitted: None,
                    reflectance: 1.,
                }
            };
            let outgoing = split.transmitted.unwrap_or(split.reflected);
            let reflected = split.transmitted.is_none();
            hits.push(Bounce {
                object: id,
                point: hit.point,
                normal,
                incoming: d,
                outgoing,
                reflected,
                reflected_direction: split.reflected,
                reflected_power: power * split.reflectance,
                reflectance: split.reflectance,
            });
            if !reflected {
                power *= 1. - split.reflectance;
            }
            d = outgoing;
            // Start just into the selected medium, to avoid re-intersecting
            // this surface after rounding a ray/triangle or ray/sphere hit.
            let eps = 128.
                * f64::EPSILON
                * hit
                    .point
                    .iter()
                    .map(|x| x.abs())
                    .fold(hit.distance, f64::max);
            p = along(hit.point, normal, if reflected { eps } else { -eps });
        }
        if !media.is_empty() {
            return Err("ray did not find an exit from its dielectric".into());
        }
        Ok(Trace {
            hits,
            direction: d,
            power,
            escaped: true,
        })
    }
}
