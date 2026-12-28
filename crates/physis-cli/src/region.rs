//! Rasterize imported solids once during compilation, before selecting a
//! backend or opening any output files. Coordinates and spacing are in SI.
use crate::lower::Config;
use physis_discir::Grid3D;
use physis_sim::geometry::Mesh;
use std::path::Path;

pub(super) fn restrict(config: Config, path: &Path) -> Result<Config, String> {
    let Config::Equations(mut equations) = config else {
        return Err("requires a compiled 3D equation system".into());
    };
    let program = equations.program;
    let grid = program.grid();
    if grid.dim != 3 {
        return Err("requires a compiled 3D equation system".into());
    }
    let [x, y, z] = grid.origin;
    let [nx, ny, nz] = grid.shape;
    let [hx, hy, hz] = grid.spacing;
    let cells = Grid3D::new(
        x,
        y,
        z,
        x + nx as f64 * hx,
        y + ny as f64 * hy,
        z + nz as f64 * hz,
        nx,
        ny,
        nz,
    )
    .map_err(|e| e.to_string())?;
    let region = Mesh::load(path)?.rasterize(&cells)?;
    // A module's own mask may contain holes that the imported solid covers.
    // Preserve both constraints by intersecting their active sets.
    let mut mask = vec![false; cells.cell_count()];
    for (i, j, k) in region.cells() {
        let cell = cells.flat_index(i, j, k);
        mask[cell] = program.active_mask().is_none_or(|active| active[cell]);
    }
    equations.program = program.with_active_mask(mask)?;
    Ok(Config::Equations(equations))
}
