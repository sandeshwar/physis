//! Rigid-joint, prismatic Euler–Bernoulli beam with cubic bending
//! interpolation in both principal planes and linear extension and twist.
use super::{Beam, Node, band::Band};

type Matrix = [[f64; 12]; 12];

#[derive(Clone, Debug)]
pub(super) struct Element {
    beam: Beam,
    length: f64,
    /// Local axes as rows, so local vector = axes × global vector.
    axes: [[f64; 3]; 3],
    ids: [usize; 12],
}

fn normalize(v: [f64; 3]) -> Result<([f64; 3], f64), String> {
    let len = v[0].hypot(v[1]).hypot(v[2]);
    if !len.is_normal() {
        return Err("beam axis must have a finite nonzero length".into());
    }
    Ok((v.map(|x| x / len), len))
}

fn cross([a, b, c]: [f64; 3], [d, e, f]: [f64; 3]) -> [f64; 3] {
    [b * f - c * e, c * d - a * f, a * e - b * d]
}

impl Element {
    pub fn new(nodes: &[Node], beam: Beam, map: &[[usize; 6]]) -> Result<Self, String> {
        let [a, b] = beam.ends;
        if a >= nodes.len() || b >= nodes.len() {
            return Err("beam refers to a missing node".into());
        }
        if [
            beam.area,
            beam.iy,
            beam.iz,
            beam.torsion,
            beam.young,
            beam.shear,
        ]
        .iter()
        .any(|&x| !x.is_normal() || x <= 0.)
        {
            return Err("beam section and moduli must be positive and finite".into());
        }
        let (x, length) = normalize(std::array::from_fn(|i| {
            nodes[b].position[i] - nodes[a].position[i]
        }))?;
        let (z, sine) = normalize(cross(x, normalize(beam.local_y)?.0))?;
        if sine < 1e-8 {
            return Err("beam local y direction nearly parallel to its axis".into());
        }
        let y = cross(z, x);
        let axes = [x, y, z];
        let ids = std::array::from_fn(|i| map[beam.ends[i / 6]][i % 6]);
        let element = Self {
            beam,
            length,
            axes,
            ids,
        };
        let k = element.elastic();
        if (0..12).any(|i| !k[i][i].is_normal()) || k.iter().flatten().any(|v| !v.is_finite()) {
            return Err("beam stiffness outside numerical range".into());
        }
        Ok(element)
    }

    pub fn width(&self) -> usize {
        let mut free = self.ids.iter().copied().filter(|&i| i != usize::MAX);
        let Some(first) = free.next() else { return 1 };
        let (a, b) = free.fold((first, first), |(lo, hi), i| (lo.min(i), hi.max(i)));
        b - a + 1
    }

    fn elastic(&self) -> Matrix {
        let b = self.beam;
        let l = self.length;
        let mut k = [[0.; 12]; 12];
        for (i, s) in [(0, b.young * b.area / l), (3, b.shear * b.torsion / l)] {
            k[i][i] = s;
            k[i + 6][i + 6] = s;
            k[i][i + 6] = -s;
            k[i + 6][i] = -s;
        }
        // The z displacement slope is -theta_y, the y slope is theta_z.
        for (d, r, sign, inertia) in [(1, 5, 1., b.iz), (2, 4, -1., b.iy)] {
            let t = b.young * inertia / l;
            bending(
                &mut k,
                d,
                r,
                [12. * t / l / l, sign * 6. * t / l, 4. * t, 2. * t],
            );
        }
        k
    }

    /// N times the integral of the two transverse slope shape functions'
    /// outer products. Axial tension stiffens and compression softens.
    fn geometric(&self, axial: f64) -> Matrix {
        let mut g = [[0.; 12]; 12];
        let t = axial / 30.;
        for (d, r, sign) in [(1, 5, 1.), (2, 4, -1.)] {
            bending(
                &mut g,
                d,
                r,
                [
                    36. * t / self.length,
                    sign * 3. * t,
                    4. * t * self.length,
                    -t * self.length,
                ],
            );
        }
        g
    }

    /// Accumulate Tᵀ k T in the reduced matrix, leaving restrained rows out.
    pub fn assemble(&self, target: &mut Band, axial: Option<f64>) {
        let matrix = axial.map_or_else(|| self.elastic(), |n| self.geometric(n));
        for (i, row) in matrix.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                if value == 0. {
                    continue;
                }
                for (a, &ta) in self.axes[i % 3].iter().enumerate() {
                    let u = self.ids[(i / 3) * 3 + a];
                    if u == usize::MAX || ta == 0. {
                        continue;
                    }
                    for (b, &tb) in self.axes[j % 3].iter().enumerate() {
                        let v = self.ids[(j / 3) * 3 + b];
                        if v <= u {
                            target.add(u, v, ta * value * tb);
                        }
                    }
                }
            }
        }
    }

    /// Recover member actions in the section frame, accumulating the
    /// corresponding contributions to K u − f in the world frame.
    pub fn recover(&self, u: &[[f64; 6]], residual: &mut [[f64; 6]]) -> [[f64; 6]; 2] {
        let mut local = [0.; 12];
        let mut forces = [[0.; 6]; 2];
        for (i, v) in local.iter_mut().enumerate() {
            let node = self.beam.ends[i / 6];
            for a in 0..3 {
                *v += self.axes[i % 3][a] * u[node][i % 6 / 3 * 3 + a];
            }
        }
        for (i, row) in self.elastic().iter().enumerate() {
            let force = row.iter().zip(local).map(|(k, d)| k * d).sum::<f64>();
            forces[i / 6][i % 6] = force;
            let node = self.beam.ends[i / 6];
            for a in 0..3 {
                residual[node][i % 6 / 3 * 3 + a] += self.axes[i % 3][a] * force;
            }
        }
        forces
    }
}

fn bending(k: &mut Matrix, d: usize, r: usize, [a, b, c, e]: [f64; 4]) {
    let ids = [d, r, d + 6, r + 6];
    let block = [[a, b, -a, b], [b, c, -b, e], [-a, -b, a, -b], [b, e, -b, c]];
    for (i, u) in ids.into_iter().enumerate() {
        for (j, v) in ids.into_iter().enumerate() {
            k[u][v] = block[i][j];
        }
    }
}
