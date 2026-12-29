//! Rigid-body rotational attitude: quaternion kinematics coupled to
//! Euler equations for the body angular velocity, integrated with RK4.
//!
//! The quaternion is [w, x, y, z] (scalar first) and maps body vectors to
//! the world frame: v_world = R(q) v_body. Angular velocity and torque
//! are expressed in the body frame; inertia is diagonal in the body
//! frame. No gravity, aerodynamic or control model: torque is an input.
//! Standard library only.

use std::error::Error;
use std::fmt;

/// Errors from the aero6dof module.
#[derive(Clone, Debug, PartialEq)]
pub enum AeroError {
    InvalidInput(String),
}

impl fmt::Display for AeroError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "{msg}"),
        }
    }
}

impl Error for AeroError {}

/// Result alias for the aero6dof module.
pub type AeroResult<T> = Result<T, AeroError>;

fn invalid(msg: &str) -> AeroError {
    AeroError::InvalidInput(msg.to_string())
}

/// Attitude and rotational state of a rigid body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidBodyAttitude {
    /// Unit quaternion [w, x, y, z], body to world.
    pub quaternion: [f64; 4],
    /// Angular velocity in the body frame, rad/s.
    pub angular_velocity_body: [f64; 3],
    /// Principal moments of inertia about body x, y, z (kg m^2).
    pub inertia: [f64; 3],
}

fn quat_multiply(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let (aw, ax, ay, az) = (a[0], a[1], a[2], a[3]);
    let (bw, bx, by, bz) = (b[0], b[1], b[2], b[3]);
    [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]
}

fn normalize_quat(mut q: [f64; 4]) -> AeroResult<[f64; 4]> {
    let n: f64 = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !n.is_finite() || n <= 0.0 {
        return Err(invalid("quaternion must be finite and non-zero"));
    }
    for v in &mut q {
        *v /= n;
    }
    Ok(q)
}

impl RigidBodyAttitude {
    /// New attitude from a quaternion (normalised here), body angular
    /// velocity (rad/s) and principal inertias.
    pub fn new(
        quaternion: [f64; 4],
        angular_velocity_body: [f64; 3],
        inertia: [f64; 3],
    ) -> AeroResult<Self> {
        if quaternion.iter().any(|v| !v.is_finite()) {
            return Err(invalid("quaternion must be finite"));
        }
        if angular_velocity_body.iter().any(|v| !v.is_finite()) {
            return Err(invalid("angular velocity must be finite"));
        }
        if inertia.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(invalid("inertia components must be positive and finite"));
        }
        Ok(Self {
            quaternion: normalize_quat(quaternion)?,
            angular_velocity_body,
            inertia,
        })
    }

    /// Identity attitude with the given spin and inertias.
    pub fn identity(angular_velocity_body: [f64; 3], inertia: [f64; 3]) -> AeroResult<Self> {
        Self::new([1.0, 0.0, 0.0, 0.0], angular_velocity_body, inertia)
    }

    /// Rotation matrix R(q) mapping body vectors to the world frame.
    pub fn rotation_matrix(&self) -> [[f64; 3]; 3] {
        let [w, x, y, z] = self.quaternion;
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]
    }

    /// Angular momentum in the world frame, R (I omega_body).
    pub fn angular_momentum_world(&self) -> [f64; 3] {
        let l_body = [
            self.inertia[0] * self.angular_velocity_body[0],
            self.inertia[1] * self.angular_velocity_body[1],
            self.inertia[2] * self.angular_velocity_body[2],
        ];
        let r = self.rotation_matrix();
        [
            r[0][0] * l_body[0] + r[0][1] * l_body[1] + r[0][2] * l_body[2],
            r[1][0] * l_body[0] + r[1][1] * l_body[1] + r[1][2] * l_body[2],
            r[2][0] * l_body[0] + r[2][1] * l_body[1] + r[2][2] * l_body[2],
        ]
    }

    /// Rotational kinetic energy, 1/2 omega . I omega.
    pub fn rotational_kinetic_energy(&self) -> f64 {
        0.5 * (0..3)
            .map(|i| self.inertia[i] * self.angular_velocity_body[i].powi(2))
            .sum::<f64>()
    }

    fn derivatives(&self, state: [f64; 7], torque_body: [f64; 3]) -> [f64; 7] {
        let q = [state[0], state[1], state[2], state[3]];
        let w = [state[4], state[5], state[6]];
        let qdot = quat_multiply(q, [0.0, w[0], w[1], w[2]]);
        let mut wdot = [0.0; 3];
        for i in 0..3 {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            wdot[i] = (torque_body[i] - (self.inertia[k] - self.inertia[j]) * w[j] * w[k])
                / self.inertia[i];
        }
        [
            0.5 * qdot[0],
            0.5 * qdot[1],
            0.5 * qdot[2],
            0.5 * qdot[3],
            wdot[0],
            wdot[1],
            wdot[2],
        ]
    }

    /// Advance by dt under a body torque held constant over the step,
    /// with classic RK4 on the coupled (quaternion, omega) state. The
    /// quaternion is renormalised after the step.
    pub fn step_torque(&mut self, dt: f64, torque_body: [f64; 3]) -> AeroResult<()> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(invalid("dt must be positive and finite"));
        }
        if torque_body.iter().any(|v| !v.is_finite()) {
            return Err(invalid("torque must be finite"));
        }
        let state = [
            self.quaternion[0],
            self.quaternion[1],
            self.quaternion[2],
            self.quaternion[3],
            self.angular_velocity_body[0],
            self.angular_velocity_body[1],
            self.angular_velocity_body[2],
        ];
        let add = |s: [f64; 7], d: [f64; 7], h: f64| -> [f64; 7] {
            std::array::from_fn(|i| s[i] + h * d[i])
        };
        let k1 = self.derivatives(state, torque_body);
        let k2 = self.derivatives(add(state, k1, 0.5 * dt), torque_body);
        let k3 = self.derivatives(add(state, k2, 0.5 * dt), torque_body);
        let k4 = self.derivatives(add(state, k3, dt), torque_body);
        let mut next = [0.0; 7];
        for i in 0..7 {
            next[i] = state[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        if next.iter().any(|v| !v.is_finite()) {
            return Err(invalid("attitude step became non-finite"));
        }
        self.quaternion = normalize_quat([next[0], next[1], next[2], next[3]])?;
        self.angular_velocity_body = [next[4], next[5], next[6]];
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quat_norm(q: [f64; 4]) -> f64 {
        q.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    #[test]
    fn torque_free_spherical_top_rotates_steadily() {
        let mut body = RigidBodyAttitude::identity([0.3, -0.8, 1.2], [2.0, 2.0, 2.0]).unwrap();
        let w0 = body.angular_velocity_body;
        for _ in 0..500 {
            body.step_torque(0.01, [0.0, 0.0, 0.0]).unwrap();
        }
        for (i, (got, want)) in body.angular_velocity_body.iter().zip(w0.iter()).enumerate() {
            assert!((got - want).abs() < 1e-12, "omega[{i}] {got} vs {want}");
        }
        assert!((quat_norm(body.quaternion) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn torque_free_symmetric_top_conserves_angular_momentum() {
        // I1 = I2 != I3: torque-free precession (wobble). World angular
        // momentum must be conserved by the exact dynamics.
        let mut body = RigidBodyAttitude::identity([1.0, 0.4, 0.7], [2.0, 2.0, 5.0]).unwrap();
        let l0 = body.angular_momentum_world();
        let e0 = body.rotational_kinetic_energy();
        for _ in 0..1000 {
            body.step_torque(0.002, [0.0, 0.0, 0.0]).unwrap();
        }
        let l1 = body.angular_momentum_world();
        let drift: f64 = (0..3).map(|i| (l1[i] - l0[i]).abs()).fold(0.0f64, f64::max);
        assert!(
            drift < 1e-9,
            "angular momentum drift {drift}: {l0:?} -> {l1:?}"
        );
        let e1 = body.rotational_kinetic_energy();
        assert!((e1 - e0).abs() < 1e-9, "energy drift {}", (e1 - e0).abs());
        assert!((quat_norm(body.quaternion) - 1.0).abs() < 1e-12);
        // The body rate genuinely wobbles: w1/w2 are not constant.
        assert!((body.angular_velocity_body[0] - 1.0).abs() > 1e-6);
    }

    #[test]
    fn constant_torque_spins_up_spherical_body() {
        let mut body = RigidBodyAttitude::identity([0.0, 0.0, 0.0], [3.0, 3.0, 3.0]).unwrap();
        let dt = 0.01;
        for _ in 0..100 {
            body.step_torque(dt, [0.0, 0.0, 6.0]).unwrap();
        }
        // omega_z = tau * t / I = 6 * 1 / 3 = 2 exactly for a sphere.
        assert!(
            (body.angular_velocity_body[2] - 2.0).abs() < 1e-12,
            "omega_z {}",
            body.angular_velocity_body[2]
        );
        assert!(body.angular_velocity_body[0].abs() < 1e-12);
        assert!(body.angular_velocity_body[1].abs() < 1e-12);
        assert!((quat_norm(body.quaternion) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn rotation_matrix_is_orthogonal_for_tilted_attitude() {
        let body = RigidBodyAttitude::new([0.8, 0.3, -0.2, 0.45], [0.0, 0.0, 0.0], [1.0, 2.0, 3.0])
            .unwrap();
        let r = body.rotation_matrix();
        for i in 0..3 {
            let n: f64 = r[i].iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!((n - 1.0).abs() < 1e-12, "row {i} norm {n}");
            for j in (i + 1)..3 {
                let d: f64 = (0..3).map(|k| r[i][k] * r[j][k]).sum();
                assert!(d.abs() < 1e-12, "rows {i},{j} dot {d}");
            }
        }
        // Identity attitude gives the identity matrix.
        let id = RigidBodyAttitude::identity([0.0; 3], [1.0; 3]).unwrap();
        assert_eq!(
            id.rotation_matrix(),
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        );
    }

    #[test]
    fn rejects_bad_inputs() {
        assert!(RigidBodyAttitude::new([0.0; 4], [0.0; 3], [1.0; 3]).is_err());
        assert!(RigidBodyAttitude::identity([0.0; 3], [1.0, 0.0, 1.0]).is_err());
        let mut body = RigidBodyAttitude::identity([0.0; 3], [1.0; 3]).unwrap();
        assert!(body.step_torque(0.0, [0.0; 3]).is_err());
        assert!(body.step_torque(0.1, [f64::NAN; 3]).is_err());
    }
}
