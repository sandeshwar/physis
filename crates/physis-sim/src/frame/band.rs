//! Symmetric positive-definite band algebra for the frame solver. Store
//! only the diagonal and lower band, with the diagonal first in each row.

#[derive(Clone, Debug)]
pub(super) struct Band {
    width: usize,
    entries: Vec<f64>,
}

impl Band {
    pub fn new(n: usize, width: usize) -> Result<Self, String> {
        // A buckling search may need four bands and dozens of factorizations.
        if n.saturating_mul(width) > 4_000_000 || n * width > 100_000_000 / width {
            return Err("frame bandwidth too large, number neighbouring nodes consecutively or reduce the model".into());
        }
        Ok(Self {
            width,
            entries: vec![0.; n * width],
        })
    }

    pub fn clear(&mut self) {
        self.entries.fill(0.);
    }

    pub fn add(&mut self, i: usize, j: usize, value: f64) {
        debug_assert!(i >= j && i - j < self.width);
        self.entries[i * self.width + i - j] += value;
    }

    pub fn product(&self, x: &[f64]) -> Vec<f64> {
        let mut result = vec![0.; x.len()];
        for (i, row) in self.entries.chunks_exact(self.width).enumerate() {
            result[i] += row[0] * x[i];
            for d in 1..=i.min(self.width - 1) {
                result[i] += row[d] * x[i - d];
                result[i - d] += row[d] * x[i];
            }
        }
        result
    }

    /// Factor K + scale G = L Lᵀ into this workspace. Return the first
    /// non-positive pivot, or None on success. Use K as the pivot scale
    /// because the tangent diagonal itself can vanish at a bifurcation.
    pub fn factor(&mut self, k: &Self, g: &Self, scale: f64) -> Result<Option<usize>, String> {
        let b = self.width;
        let a = &mut self.entries;
        for i in 0..a.len() / b {
            let start = i.saturating_sub(b - 1);
            for j in start..=i {
                let offset = i * b + i - j;
                let mut v = k.entries[offset] + scale * g.entries[offset];
                for p in start..j {
                    v -= a[i * b + i - p] * a[j * b + j - p];
                }
                if !v.is_finite() {
                    return Err("non-finite frame tangent, check units and load magnitudes".into());
                }
                if i == j {
                    if v <= 1e-13 * k.entries[offset] {
                        return Ok(Some(i));
                    }
                    a[offset] = v.sqrt();
                } else {
                    a[offset] = v / a[j * b];
                }
            }
        }
        Ok(None)
    }

    /// Forward and backward substitution. The matrix must already be factored.
    pub fn solve(&self, x: &mut [f64]) -> Result<(), String> {
        let b = self.width;
        for i in 0..x.len() {
            for d in 1..=i.min(b - 1) {
                x[i] -= self.entries[i * b + d] * x[i - d];
            }
            x[i] /= self.entries[i * b];
        }
        for i in (0..x.len()).rev() {
            x[i] /= self.entries[i * b];
            for d in 1..=i.min(b - 1) {
                x[i - d] -= self.entries[i * b + d] * x[i];
            }
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err("frame solution outside numerical range".into());
        }
        Ok(())
    }
}
