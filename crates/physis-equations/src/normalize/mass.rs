//! Eliminate a constant linear combination of time derivatives once, before
//! stepping. Disconnected blocks have independent units and scales. Ordinary
//! one-field rows retain their original spatially varying capacity.
use super::{Equation, Error, Row, Scalar, Term, finish};

pub(crate) fn isolate(rows: Vec<Row>, names: &[String]) -> Result<Vec<Equation>, Error> {
    let mut by_field = vec![Vec::new(); names.len()];
    for (i, row) in rows.iter().enumerate() {
        for (id, _) in &row.derivative {
            by_field[*id].push(i);
        }
    }
    let mut pending: Vec<_> = rows.into_iter().map(Some).collect();
    let mut result = Vec::new();
    for i in 0..pending.len() {
        let Some(mut row) = pending[i].take() else {
            continue;
        };
        if row.derivative.len() == 1 && by_field[row.derivative[0].0].len() == 1 {
            let (id, mass) = row.derivative.pop().unwrap();
            result.push(finish(row, id, mass)?);
            continue;
        }
        let span = row.span;
        let mut block = vec![row];
        let mut ids = Vec::new();
        let mut next = 0;
        while next < block.len() {
            let columns: Vec<_> = block[next].derivative.iter().map(|(id, _)| *id).collect();
            for id in columns {
                for j in std::mem::take(&mut by_field[id]) {
                    if let Some(other) = pending[j].take() {
                        block.push(other);
                    }
                }
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            next += 1;
        }
        let n = ids.len();
        if n == 1 {
            return Err(Error::new(
                block[1].span,
                format!("multiple evolution equations for '{}'", names[ids[0]]),
            ));
        }
        if block.len() != n {
            return Err(Error::new(
                span,
                format!(
                    "coupled derivatives require a square system, found {} equations for {n} fields",
                    block.len()
                ),
            ));
        }
        // Bound the number of copies of each expression tree during lowering.
        if n > 32 {
            return Err(Error::new(
                span,
                "coupled derivatives support up to 32 fields per connected block",
            ));
        }
        ids.sort_unstable();
        let mut matrix = vec![vec![0.; 2 * n]; n];
        for (k, row) in block.iter().enumerate() {
            for (id, weight) in &row.derivative {
                let Scalar::Const(v) = weight else {
                    return Err(Error::new(
                        row.span,
                        "coupled derivatives require constant coefficients",
                    ));
                };
                matrix[k][ids.binary_search(id).unwrap()] = *v;
            }
            let scale = matrix[k][..n]
                .iter()
                .copied()
                .map(f64::abs)
                .fold(0., f64::max);
            matrix[k][n + k] = 1.;
            for value in &mut matrix[k] {
                *value /= scale;
            }
        }
        // Row scaling above makes a change in the units of a whole balance
        // irrelevant to pivot selection. Pivot without reordering the fields.
        for col in 0..n {
            let pivot = (col..n)
                .max_by(|&a, &b| matrix[a][col].abs().total_cmp(&matrix[b][col].abs()))
                .unwrap();
            matrix.swap(col, pivot);
            let d = matrix[col][col];
            if !d.is_finite() || d.abs() <= 64. * n as f64 * f64::EPSILON {
                return Err(Error::new(
                    span,
                    "singular or ill-conditioned mass matrix for coupled derivatives",
                ));
            }
            for x in &mut matrix[col] {
                *x /= d;
            }
            let pivot_row = matrix[col].clone();
            for (k, r) in matrix.iter_mut().enumerate() {
                if k == col {
                    continue;
                }
                let a = r[col];
                if a == 0. {
                    continue;
                }
                for (x, &y) in r.iter_mut().zip(&pivot_row) {
                    *x = (-a).mul_add(y, *x);
                }
            }
        }
        for (field, weights) in ids.into_iter().zip(matrix) {
            let mut source = Scalar::Const(0.);
            let mut terms = Vec::new();
            for (r, &weight) in block.iter().zip(&weights[n..]) {
                if weight == 0. {
                    continue;
                }
                if !weight.is_finite() {
                    return Err(Error::new(
                        span,
                        "mass matrix inverse outside numerical range",
                    ));
                }
                if r.source != Scalar::Const(0.) {
                    source = source.plus(Scalar::Const(weight).times(r.source.clone()));
                }
                for mut term in r.terms.iter().cloned() {
                    let scale = match &mut term {
                        Term::Diffusion { scale, .. } | Term::Advection { scale, .. } => scale,
                    };
                    *scale =
                        Scalar::Const(weight).times(std::mem::replace(scale, Scalar::Const(0.)));
                    terms.push(term);
                }
            }
            result.push(finish(
                Row {
                    span,
                    derivative: Vec::new(),
                    source,
                    terms,
                },
                field,
                Scalar::Const(1.),
            )?);
        }
    }
    Ok(result)
}
