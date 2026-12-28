//! Stability-bounded tau-leaping alongside the exact 3D Gillespie path.
//!
//! [`SpatialSsa3::tau_step`] advances the same integer state with the standard
//! explicit tau-leap: at the start of a leap every stochastic cell's reaction,
//! hop and wall propensities are frozen and each channel fires a
//! Poisson-distributed number of times. The leap size is bounded so no
//! propensity changes by more than a small fraction over the step, and a leap
//! that would drive any population negative is redrawn from the same RNG state
//! with `tau` halved, up to a fixed attempt budget.
//!
//! Every firing materialises an integer stoichiometry change or an integer
//! molecule transfer, so the molecule ledger is the same [`SpatialStep`] ledger
//! the exact solver reports, with exact integer conservation. The exact
//! [`SpatialSsa3::step`] path is untouched: the two can be interleaved on the
//! same state.

use super::*;
use crate::sampling::poisson;

/// Largest relative change of a species count allowed over one leap.
///
/// The textbook tau-selection criterion: for every species and every channel
/// that consumes it, the expected change over the leap is at most this
/// fraction of the current count, which keeps the frozen propensity
/// approximation accurate.
const TAU_RELATIVE_CHANGE: f64 = 0.03;

/// Halving budget when a drawn leap would drive a count negative.
const MAX_LEAP_ATTEMPTS: usize = 32;

impl SpatialSsa3 {
    /// Fills `out` with every channel propensity of the stochastic region,
    /// zero for slots that are above the hybrid threshold.
    fn fill_stochastic_propensities(&self, out: &mut [f64]) -> Result<(), SpatialError3> {
        let channels = self.channels_per_slot();
        for slot in 0..self.slots.len() {
            let block = &mut out[slot * channels..(slot + 1) * channels];
            if self.stochastic[slot] {
                self.slot_values(slot, block)?;
            } else {
                block.fill(0.0);
            }
        }
        Ok(())
    }

    /// Relative-change stability bound from a frozen propensity buffer.
    ///
    /// For every stochastic cell and species, the expected consumption (or
    /// production, when the species is already present) over `tau` is limited
    /// to [`TAU_RELATIVE_CHANGE`] of its count.
    fn leap_limit(&self, propensities: &[f64], channels: usize, dt: f64) -> f64 {
        let species = self.net.species_count();
        let reactions = self.net.reactions().len();
        let wall_base = reactions + 6 * species;
        let mut limit = dt;
        let stability = self.grid.max_stable_dt().min(self.wall_max_dt());
        if stability.is_finite() {
            limit = limit.min(stability);
        }
        let mut consume = vec![0.0_f64; species];
        let mut produce = vec![0.0_f64; species];
        for slot in 0..self.slots.len() {
            let state = &self.slots[slot];
            if state.total == 0 || !self.stochastic[slot] || state.pinned {
                continue;
            }
            consume.fill(0.0);
            produce.fill(0.0);
            let block = &propensities[slot * channels..(slot + 1) * channels];
            for (reaction, propensity) in self.net.reactions().iter().zip(&block[..reactions]) {
                if *propensity <= 0.0 {
                    continue;
                }
                for &(kind, delta) in reaction.net() {
                    if delta < 0 {
                        consume[kind] += delta.unsigned_abs() as f64 * propensity;
                    } else if delta > 0 {
                        produce[kind] += delta as f64 * propensity;
                    }
                }
            }
            for dir in 0..6 {
                for kind in 0..species {
                    consume[kind] += block[reactions + dir * species + kind];
                }
            }
            if channels > wall_base {
                for kind in 0..species {
                    produce[kind] += block[wall_base + kind];
                    consume[kind] += block[wall_base + species + kind];
                }
            }
            for kind in 0..species {
                let count = state.counts[kind] as f64;
                if count <= 0.0 {
                    continue;
                }
                if consume[kind] > 0.0 {
                    limit = limit.min(TAU_RELATIVE_CHANGE * count / consume[kind]);
                }
                if produce[kind] > 0.0 {
                    limit = limit.min(TAU_RELATIVE_CHANGE * count / produce[kind]);
                }
            }
        }
        limit
    }

    /// Largest leap `tau`, never above `dt`, for the current state.
    ///
    /// The bound is the smaller of the explicit diffusion stability limit and
    /// the relative-change criterion: for every stochastic cell and species,
    /// the expected consumption (or production, when the species is already
    /// present) over `tau` is at most [`TAU_RELATIVE_CHANGE`] of its count.
    /// An empty domain has no propensities to bound and returns `dt`.
    pub fn tau_limit(&self, dt: f64) -> Result<f64, SpatialError3> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(SpatialError3::InvalidTime(dt));
        }
        let channels = self.channels_per_slot();
        let mut propensities = vec![0.0_f64; self.slots.len() * channels];
        self.fill_stochastic_propensities(&mut propensities)?;
        Ok(self.leap_limit(&propensities, channels, dt))
    }

    /// Advances one tau-leaping step of size `dt` and reports the same
    /// [`SpatialStep`] ledger as [`SpatialSsa3::step`].
    ///
    /// `dt` is an outer ceiling: the step is subdivided into stability-bounded
    /// leaps of at most [`SpatialSsa3::tau_limit`]. Reaction, hop and wall
    /// channels of every stochastic cell are drawn from independent Poisson
    /// distributions at the propensities frozen at the start of each leap, and
    /// every firing changes the integer counts by its net stoichiometry or one
    /// molecule per transfer. Cells at or above the hybrid threshold (if a
    /// threshold is configured) are advanced with the same deterministic
    /// continuum update and fractional-residual ledger as the exact `step`.
    pub fn tau_step(&mut self, dt: f64) -> Result<SpatialStep, SpatialError3> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(SpatialError3::InvalidTime(dt));
        }
        let species = self.net.species_count();
        let reactions = self.net.reactions().len();
        let start = self.time;
        let end = start + dt;
        if !end.is_finite() || end <= start {
            return Err(SpatialError3::InvalidTime(dt));
        }
        self.expand_frontier()?;
        let mut region_flips = if self.threshold.is_some() {
            self.reclassify()?
        } else {
            0
        };
        let totals_before = self.species_totals();
        let active_cells = self.occupied_cells();
        let active_tiles = self.active_tiles();
        let mut events_by_reaction = vec![0_u64; reactions];
        let mut hops_by_species = vec![0_u64; species];
        let mut continuum_by_reaction = vec![0_u64; reactions];
        let mut wall_inflow = vec![0_u64; species];
        let mut wall_outflow = vec![0_u64; species];
        let mut stochastic_cells = 0;
        let mut continuum_cells = 0;
        for (slot, state) in self.slots.iter().enumerate() {
            if state.total == 0 {
                continue;
            }
            if self.stochastic[slot] {
                stochastic_cells += 1;
            } else {
                continuum_cells += 1;
            }
        }
        let max_dt = self.grid.max_stable_dt().min(self.wall_max_dt());
        if continuum_cells > 0 && dt > max_dt {
            return Err(SpatialError3::CflViolated { dt, max_dt });
        }

        let channels = self.channels_per_slot();
        let slots = self.slots.len();
        let wall_base = reactions + 6 * species;
        let mut propensities = vec![0.0_f64; slots * channels];
        let mut firings = vec![0_u64; slots * channels];
        let mut removed = vec![0_u64; species];
        let mut changed = vec![false; slots];
        let mut continuum_touched = Vec::new();

        while self.time < end {
            if self.threshold.is_some() {
                region_flips += self.reclassify()?;
            }
            let any_continuum = self
                .slots
                .iter()
                .enumerate()
                .any(|(slot, state)| state.total > 0 && !self.stochastic[slot]);
            let remaining = end - self.time;
            self.fill_stochastic_propensities(&mut propensities)?;
            let mut tau = self.leap_limit(&propensities, channels, remaining);
            if any_continuum {
                tau = tau.min(max_dt);
            }
            if !(tau.is_finite() && tau > 0.0) {
                return Err(SpatialError3::LeapRejected {
                    time: self.time,
                    tau,
                });
            }

            let mut accepted = false;
            for _attempt in 0..MAX_LEAP_ATTEMPTS {
                let saved = self.rng.clone();
                firings.fill(0);
                for slot in 0..self.slots.len() {
                    if !self.stochastic[slot] {
                        continue;
                    }
                    let base = slot * channels;
                    let block = &propensities[base..base + channels];
                    for (offset, propensity) in block.iter().enumerate() {
                        if *propensity > 0.0 {
                            firings[base + offset] = poisson(&mut self.rng, propensity * tau);
                        }
                    }
                }

                let mut valid = true;
                'validate: for slot in 0..self.slots.len() {
                    let state = &self.slots[slot];
                    if !self.stochastic[slot] || state.pinned {
                        continue;
                    }
                    removed.fill(0);
                    let base = slot * channels;
                    for (reaction, spec) in self.net.reactions().iter().enumerate() {
                        let fired = firings[base + reaction];
                        if fired == 0 {
                            continue;
                        }
                        for &(kind, delta) in spec.net() {
                            if delta < 0 {
                                let Some(term) = delta.unsigned_abs().checked_mul(fired) else {
                                    valid = false;
                                    break 'validate;
                                };
                                let Some(sum) = removed[kind].checked_add(term) else {
                                    valid = false;
                                    break 'validate;
                                };
                                removed[kind] = sum;
                            }
                        }
                    }
                    for dir in 0..6 {
                        for kind in 0..species {
                            let fired = firings[base + reactions + dir * species + kind];
                            let Some(sum) = removed[kind].checked_add(fired) else {
                                valid = false;
                                break 'validate;
                            };
                            removed[kind] = sum;
                        }
                    }
                    if channels > wall_base {
                        for kind in 0..species {
                            let fired = firings[base + wall_base + species + kind];
                            let Some(sum) = removed[kind].checked_add(fired) else {
                                valid = false;
                                break 'validate;
                            };
                            removed[kind] = sum;
                        }
                    }
                    if (0..species).any(|kind| removed[kind] > state.counts[kind]) {
                        valid = false;
                        break 'validate;
                    }
                }

                if !valid {
                    self.rng = saved;
                    tau *= 0.5;
                    if tau <= 0.0 {
                        break;
                    }
                    continue;
                }

                let prev_time = self.time;
                let next = if prev_time + tau >= end {
                    end
                } else {
                    prev_time + tau
                };
                if next <= prev_time {
                    return Err(SpatialError3::LeapRejected {
                        time: prev_time,
                        tau,
                    });
                }
                let step_dt = next - prev_time;
                self.flush_all(next);
                changed.fill(false);
                for slot in 0..self.slots.len() {
                    if !self.stochastic[slot] {
                        continue;
                    }
                    let base = slot * channels;
                    for reaction in 0..reactions {
                        let fired = firings[base + reaction];
                        if fired == 0 {
                            continue;
                        }
                        events_by_reaction[reaction] += fired;
                        for &(kind, delta) in self.net.reactions()[reaction].net() {
                            if delta >= 0 {
                                self.slots[slot].counts[kind] += delta as u64 * fired;
                            } else {
                                self.slots[slot].counts[kind] -= delta.unsigned_abs() * fired;
                            }
                        }
                        changed[slot] = true;
                    }
                    for dir in 0..6 {
                        let Some(target) = self.neighbours[slot][dir] else {
                            continue;
                        };
                        for kind in 0..species {
                            let fired = firings[base + reactions + dir * species + kind];
                            if fired == 0 {
                                continue;
                            }
                            hops_by_species[kind] += fired;
                            if !self.slots[slot].pinned {
                                self.slots[slot].counts[kind] -= fired;
                            }
                            if !self.slots[target].pinned {
                                self.slots[target].counts[kind] += fired;
                            }
                            changed[slot] = true;
                            changed[target] = true;
                        }
                    }
                    if channels > wall_base {
                        for kind in 0..species {
                            let inward = firings[base + wall_base + kind];
                            if inward > 0 {
                                self.slots[slot].counts[kind] += inward;
                                wall_inflow[kind] += inward;
                                changed[slot] = true;
                            }
                            let outward = firings[base + wall_base + species + kind];
                            if outward > 0 {
                                self.slots[slot].counts[kind] -= outward;
                                wall_outflow[kind] += outward;
                                changed[slot] = true;
                            }
                        }
                    }
                }
                for (slot, touched) in changed.iter().enumerate() {
                    if *touched {
                        self.slots[slot].total = self.slots[slot].counts.iter().sum();
                    }
                }
                if any_continuum {
                    self.advance_continuum(
                        step_dt,
                        &mut continuum_by_reaction,
                        &mut wall_inflow,
                        &mut wall_outflow,
                        &mut continuum_touched,
                        None::<&mut dyn EdgeDiffuser>,
                    )?;
                }
                self.time = next;
                accepted = true;
                break;
            }
            if !accepted {
                return Err(SpatialError3::LeapRejected {
                    time: self.time,
                    tau,
                });
            }
        }

        if self.threshold.is_some() {
            region_flips += self.reclassify()?;
        }
        self.time = end;
        self.flush_all(end);
        self.integrated += dt;
        for slot in 0..self.slots.len() {
            self.refresh_slot(slot)?;
        }

        Ok(SpatialStep {
            start_time: start,
            end_time: end,
            active_cells,
            active_tiles,
            stochastic_cells,
            continuum_cells,
            region_flips,
            events_by_reaction,
            hops_by_species,
            continuum_by_reaction,
            totals_before,
            totals_after: self.species_totals(),
            wall_inflow,
            wall_outflow,
        })
    }

    /// Advances to `t_end` with tau-leaps whose outer size is at most `dt`.
    ///
    /// Each outer step is a [`SpatialSsa3::tau_step`], so the report has the
    /// same ledger and conservation checks as [`SpatialSsa3::run`].
    pub fn run_tau(&mut self, t_end: f64, dt: f64) -> Result<SpatialRunReport, SpatialError3> {
        if !(t_end.is_finite() && t_end > self.time) {
            return Err(SpatialError3::InvalidTime(t_end));
        }
        if !(dt.is_finite() && dt > 0.0) {
            return Err(SpatialError3::InvalidTime(dt));
        }
        let totals_start = self.species_totals();
        let mut steps = Vec::new();
        while self.time < t_end {
            let step = dt.min(t_end - self.time);
            steps.push(self.tau_step(step)?);
        }
        Ok(SpatialRunReport {
            steps,
            totals_start,
            totals_end: self.species_totals(),
        })
    }
}
