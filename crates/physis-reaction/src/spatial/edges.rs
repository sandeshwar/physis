//! Integer diffusion across cell edges, shared by the 2D and 3D solvers.

/// One interior edge between two slots.
pub(crate) struct Edge {
    /// Axis the edge crosses; budgets are cut in axis order.
    pub axis: usize,
    /// Slot on the low side.
    pub left: usize,
    /// Slot on the high side.
    pub right: usize,
    /// Offset of the edge's first species in `residuals`.
    pub residual: usize,
}

/// Moves whole molecules across `edges` for one step.
///
/// `alpha[kind]` is `D dt / h^2`. Every flux is taken from the counts at the
/// start of the step, so no edge sees another's transfer and the result does
/// not depend on the sweep order. The fraction of a molecule that does not move
/// stays in the edge's residual. A slot that would send more than it holds
/// sends less, and the rest also waits in the residual. A pinned slot sends and
/// receives without changing. This is the algorithm of the GPU kernel
/// `spatial3d_diffusion.wgsl`.
pub(crate) fn exchange(
    edges: &[Edge],
    alpha: &[f64],
    pinned: &[bool],
    counts: &mut [u64],
    residuals: &mut [f64],
    touched: &mut Vec<usize>,
) {
    let species = alpha.len();
    let mut moved = vec![0.0_f64; edges.len() * species];
    let mut outflow = vec![0.0_f64; counts.len()];
    for (edge, moved) in edges.iter().zip(moved.chunks_exact_mut(species)) {
        for (kind, moved) in moved.iter_mut().enumerate() {
            let (left, right) = (edge.left * species + kind, edge.right * species + kind);
            let (source, sink) = (counts[left] as f64, counts[right] as f64);
            if source == 0.0 && sink == 0.0 {
                continue;
            }
            let residual = &mut residuals[edge.residual + kind];
            *residual += alpha[kind] * (source - sink);
            *moved = residual.trunc().clamp(-sink, source);
            *residual -= *moved;
            let sender = if *moved > 0.0 { left } else { right };
            outflow[sender] += moved.abs();
        }
    }

    let mut excess = outflow;
    let mut over = false;
    for (index, excess) in excess.iter_mut().enumerate() {
        *excess = if pinned[index / species] {
            0.0
        } else {
            (*excess - counts[index] as f64).max(0.0)
        };
        over |= *excess > 0.0;
    }
    if over {
        let axes = edges.iter().map(|edge| edge.axis + 1).max().unwrap_or(0);
        for axis in 0..axes {
            for forward in [true, false] {
                for (edge, moved) in edges.iter().zip(moved.chunks_exact_mut(species)) {
                    if edge.axis != axis {
                        continue;
                    }
                    let sender = if forward { edge.left } else { edge.right };
                    for (kind, moved) in moved.iter_mut().enumerate() {
                        if *moved == 0.0 || (*moved > 0.0) != forward {
                            continue;
                        }
                        let excess = &mut excess[sender * species + kind];
                        let cut = excess.min(moved.abs()).copysign(*moved);
                        *moved -= cut;
                        residuals[edge.residual + kind] += cut;
                        *excess -= cut.abs();
                    }
                }
            }
        }
    }

    // Arrivals first, so that no partial sum is negative.
    let mut changed = vec![false; pinned.len()];
    for arrivals in [true, false] {
        for (edge, moved) in edges.iter().zip(moved.chunks_exact(species)) {
            for (kind, &moved) in moved.iter().enumerate() {
                if moved == 0.0 {
                    continue;
                }
                let amount = moved.abs() as u64;
                let (from, to) = if moved > 0.0 {
                    (edge.left, edge.right)
                } else {
                    (edge.right, edge.left)
                };
                if arrivals {
                    changed[from] = true;
                    changed[to] = true;
                    if !pinned[to] {
                        counts[to * species + kind] += amount;
                    }
                } else if !pinned[from] {
                    counts[from * species + kind] -= amount;
                }
            }
        }
    }
    touched.extend((0..changed.len()).filter(|&slot| changed[slot]));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(counts: &mut [u64], residuals: &mut [f64], alpha: f64) {
        let edges: Vec<Edge> = (0..counts.len() - 1)
            .map(|left| Edge {
                axis: 0,
                left,
                right: left + 1,
                residual: left,
            })
            .collect();
        let pinned = vec![false; counts.len()];
        exchange(&edges, &[alpha], &pinned, counts, residuals, &mut vec![]);
    }

    /// A symmetric start has to stay symmetric; a sweep that reads the counts
    /// it just wrote carries molecules along with it.
    #[test]
    fn a_symmetric_state_stays_symmetric() {
        let mut counts = [0, 0, 1_000_000, 0, 0];
        let mut residuals = [0.0; 4];
        line(&mut counts, &mut residuals, 0.25);
        assert_eq!(counts, [0, 250_000, 500_000, 250_000, 0]);
        for _ in 0..50 {
            line(&mut counts, &mut residuals, 0.25);
            assert_eq!(counts[0], counts[4]);
            assert_eq!(counts[1], counts[3]);
            assert_eq!(counts.iter().sum::<u64>(), 1_000_000);
        }
    }

    #[test]
    fn a_slot_never_sends_more_than_it_holds() {
        let mut counts = [0, 3, 0];
        let mut residuals = [-0.9, 0.9];
        line(&mut counts, &mut residuals, 0.5);
        assert_eq!(counts.iter().sum::<u64>(), 3);
        let carried = residuals[1] - residuals[0];
        assert!((carried + (3 - counts[1]) as f64 - 4.8).abs() < 1e-12);
    }
}
