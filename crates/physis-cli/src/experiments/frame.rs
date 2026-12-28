//! Linear static and proportional buckling analysis of 3D beams.
use super::{Recorder, mechanics::components};
use clap::Args;
use physis_sim::frame::{Beam, Frame, Node};

#[derive(Debug, Args)]
pub(super) struct Options {
    /// Position (m) and six restraint flags for translation and rotation
    #[arg(long,required=true,value_name="X,Y,Z,UX,UY,UZ,RX,RY,RZ",value_parser=components::<9>)]
    node: Vec<[f64; 9]>,
    /// Node IDs, area (m²), principal second moments and torsion constant (m⁴), local y hint
    #[arg(long,required=true,value_name="A,B,AREA,IY,IZ,J,YX,YY,YZ",value_parser=components::<9>)]
    beam: Vec<[f64; 9]>,
    /// Node ID, world force (N) and moment (N m). Loads add at a node
    #[arg(long,required=true,value_name="NODE,FX,FY,FZ,MX,MY,MZ",value_parser=components::<7>)]
    load: Vec<[f64; 7]>,
    /// Young's modulus (Pa)
    #[arg(long, default_value_t = 200e9)]
    young: f64,
    /// Shear modulus (Pa)
    #[arg(long, default_value_t = 80e9)]
    shear: f64,
    /// Upper bound on the multiplier in the buckling search
    #[arg(long, default_value_t = 1e6)]
    max_factor: f64,
}

impl Options {
    pub(super) fn run(&self, out: &mut Recorder) -> Result<String, String> {
        let mut nodes = Vec::with_capacity(self.node.len());
        for &[x, y, z, u, v, w, rx, ry, rz] in &self.node {
            let flags = [u, v, w, rx, ry, rz];
            if flags.iter().any(|&x| x != 0. && x != 1.) {
                return Err("frame flags must be 0 or 1".into());
            }
            nodes.push(Node {
                position: [x, y, z],
                fixed: flags.map(|x| x == 1.),
            });
        }
        let index = |v: f64| {
            if v.fract() == 0. && v >= 0. && v < nodes.len() as f64 {
                Ok(v as usize)
            } else {
                Err("invalid frame node index")
            }
        };
        let mut beams = Vec::with_capacity(self.beam.len());
        for &[a, b, area, iy, iz, torsion, x, y, z] in &self.beam {
            beams.push(Beam {
                ends: [index(a)?, index(b)?],
                area,
                iy,
                iz,
                torsion,
                local_y: [x, y, z],
                young: self.young,
                shear: self.shear,
            });
        }
        let mut loads = vec![[0.; 6]; nodes.len()];
        for &[id, fx, fy, fz, mx, my, mz] in &self.load {
            for (v, f) in loads[index(id)?].iter_mut().zip([fx, fy, fz, mx, my, mz]) {
                *v += f;
            }
        }
        let result = Frame::new(&nodes, &beams)?.analyze(&loads, self.max_factor)?;
        if out.enabled() {
            out.row(format_args!("beam,end,node,ux_m,uy_m,uz_m,rx_rad,ry_rad,rz_rad,support_fx_N,support_fy_N,support_fz_N,support_mx_Nm,support_my_Nm,support_mz_Nm,local_fx_N,local_fy_N,local_fz_N,local_mx_Nm,local_my_Nm,local_mz_Nm,mode_ux,mode_uy,mode_uz,mode_rx,mode_ry,mode_rz,critical_factor,tangent_ux_m,tangent_uy_m,tangent_uz_m,tangent_rx_rad,tangent_ry_rad,tangent_rz_rad"))?;
            for (i, beam) in beams.iter().enumerate() {
                for (j, &node) in beam.ends.iter().enumerate() {
                    let [u, v, w, rx, ry, rz] = result.displacement[node];
                    let [fx, fy, fz, mx, my, mz] = result.reactions[node];
                    let [a, b, c, d, e, f] = result.end_forces[i][j];
                    let mode = if let Some(buckling) = &result.buckling {
                        let [h, k, l, p, q, r] = buckling.mode[node];
                        format!("{h},{k},{l},{p},{q},{r},{}", buckling.factor)
                    } else {
                        ",,,,,,".into()
                    };
                    let tangent = if let Some(displacement) = &result.tangent_displacement {
                        let [a, b, c, d, e, f] = displacement[node];
                        format!("{a},{b},{c},{d},{e},{f}")
                    } else {
                        ",,,,,".into()
                    };
                    out.row(format_args!("{i},{j},{node},{u},{v},{w},{rx},{ry},{rz},{fx},{fy},{fz},{mx},{my},{mz},{a},{b},{c},{d},{e},{f},{mode},{tangent}"))?;
                }
            }
        }
        let maximum = |solution: &[[f64; 6]]| {
            solution
                .iter()
                .map(|u| u[0].hypot(u[1]).hypot(u[2]))
                .fold(0., f64::max)
        };
        let travel = maximum(&result.displacement);
        let tangent = match result.tangent_displacement {
            Some(u) => format!("tangent maximum displacement {:.8e} m", maximum(&u)),
            None => "reference load reaches or exceeds elastic buckling".into(),
        };
        let stability = match result.buckling {
            Some(b) => format!("critical factor {:.8e}", b.factor),
            None => format!("no elastic buckling through factor {:.8e}", self.max_factor),
        };
        Ok(format!(
            "frame | {} nodes | {} beams | first-order maximum displacement {travel:.8e} m | {tangent} | {stability}",
            nodes.len(),
            beams.len()
        ))
    }
}
