//! Material assignments: pinning named material records (at a specific
//! record revision) to simulation elements, with provenance validation
//! against a MaterialLibrary.
//!
//! An assignment is only valid against the exact library revision it
//! was made with: if the library record is later bumped to a new
//! revision, the old assignment is stale and rejected. A set of
//! assignments covers a mesh when every element is assigned exactly
//! once (no overlaps, no gaps).

use std::collections::HashSet;

use crate::materials::MaterialError;
use crate::registry::MaterialLibrary;

/// A pinning of one material (at one record revision) to a set of
/// element ids.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialAssignment {
    /// Id of the material record in the library.
    pub material_id: String,
    /// Revision of that record the assignment was made against.
    pub revision: u32,
    /// Element ids this material applies to. Must be nonempty, free of
    /// duplicates, and within range for the mesh being validated.
    pub element_ids: Vec<usize>,
}

fn invalid(message: impl Into<String>) -> MaterialError {
    MaterialError::InvalidRecord(message.into())
}

/// Validate one assignment against a library and a mesh size.
///
/// Rejected, in order: an empty element list, an unknown material id
/// (MaterialError::NotFound from the library lookup), a revision that
/// does not match the library record (stale/outdated assignment), an
/// element id at or beyond num_elements, and duplicate element ids.
/// All except the NotFound case are MaterialError::InvalidRecord.
pub fn validate_assignment(
    lib: &MaterialLibrary,
    assignment: &MaterialAssignment,
    num_elements: usize,
) -> Result<(), MaterialError> {
    if assignment.element_ids.is_empty() {
        return Err(invalid(format!(
            "assignment for material '{}' has empty element_ids (0 elements assigned)",
            assignment.material_id
        )));
    }
    let record = lib.get(&assignment.material_id)?;
    if assignment.revision != record.revision {
        return Err(invalid(format!(
            "outdated: assignment rev {} vs library rev {} for material '{}'",
            assignment.revision, record.revision, assignment.material_id
        )));
    }
    for element_id in &assignment.element_ids {
        if *element_id >= num_elements {
            return Err(invalid(format!(
                "element id {element_id} out of range in assignment for material '{}': \
                 mesh has {num_elements} elements (valid range 0..{num_elements})",
                assignment.material_id
            )));
        }
    }
    let mut seen: HashSet<usize> = HashSet::new();
    for element_id in &assignment.element_ids {
        if !seen.insert(*element_id) {
            return Err(invalid(format!(
                "duplicate element id {element_id} in assignment for material '{}' \
                 ({} element ids, {} distinct)",
                assignment.material_id,
                assignment.element_ids.len(),
                seen.len()
            )));
        }
    }
    Ok(())
}

/// Validate a set of assignments and check that together they cover
/// every element exactly once.
///
/// Each assignment is first checked with validate_assignment. Then an
/// element assigned more than once is reported as an overlap, and an
/// element assigned never is reported as uncovered; both messages
/// carry the relevant counts. With zero elements and zero assignments
/// the cover is trivially exact.
pub fn assignments_cover(
    lib: &MaterialLibrary,
    assignments: &[MaterialAssignment],
    num_elements: usize,
) -> Result<(), MaterialError> {
    for assignment in assignments {
        validate_assignment(lib, assignment, num_elements)?;
    }
    let mut counts = vec![0usize; num_elements];
    for assignment in assignments {
        for element_id in &assignment.element_ids {
            counts[*element_id] += 1;
        }
    }
    if let Some(element_id) = counts.iter().position(|count| *count > 1) {
        return Err(invalid(format!(
            "overlap: element {element_id} is assigned {} times across {} assignments; \
             each of {num_elements} elements must be covered exactly once",
            counts[element_id],
            assignments.len()
        )));
    }
    let covered = counts.iter().filter(|count| **count > 0).count();
    if let Some(element_id) = counts.iter().position(|count| *count == 0) {
        return Err(invalid(format!(
            "uncovered: element {element_id} is covered by no assignment \
             ({covered} of {num_elements} elements covered across {} assignments)",
            assignments.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::materials::{MaterialRecord, builtin_library};

    fn steel_record() -> MaterialRecord {
        builtin_library()
            .into_iter()
            .find(|record| {
                record.id.contains("steel") || record.name.to_lowercase().contains("steel")
            })
            .expect("builtin steel record")
    }

    fn steel_library() -> (MaterialLibrary, MaterialRecord) {
        let steel = steel_record();
        let library = MaterialLibrary::new(vec![steel.clone()]).expect("steel library");
        (library, steel)
    }

    fn assignment(record: &MaterialRecord, element_ids: Vec<usize>) -> MaterialAssignment {
        MaterialAssignment {
            material_id: record.id.clone(),
            revision: record.revision,
            element_ids,
        }
    }

    fn invalid_message(result: Result<(), MaterialError>) -> String {
        match result {
            Err(MaterialError::InvalidRecord(message)) => message,
            other => panic!("expected InvalidRecord, got {other:?}"),
        }
    }

    #[test]
    fn valid_assignment_for_steel_elements_0_and_2_of_3() {
        let (library, steel) = steel_library();
        let assigned = assignment(&steel, vec![0, 2]);
        assert_eq!(validate_assignment(&library, &assigned, 3), Ok(()));
    }

    #[test]
    fn empty_element_ids_rejected() {
        let (library, steel) = steel_library();
        let assigned = assignment(&steel, Vec::new());
        let message = invalid_message(validate_assignment(&library, &assigned, 3));
        assert!(message.contains("empty"), "{message}");
    }

    #[test]
    fn unknown_material_propagates_not_found() {
        let (library, steel) = steel_library();
        let mut assigned = assignment(&steel, vec![0]);
        assigned.material_id = "materials-assignment-missing".to_string();
        match validate_assignment(&library, &assigned, 3) {
            Err(MaterialError::NotFound(found)) => {
                assert_eq!(found, "materials-assignment-missing")
            }
            other => panic!("expected NotFound, got {other:?}"),
        }
    }

    #[test]
    fn out_of_range_element_rejected() {
        let (library, steel) = steel_library();
        let assigned = assignment(&steel, vec![0, 3]);
        let message = invalid_message(validate_assignment(&library, &assigned, 3));
        assert!(message.contains("out of range"), "{message}");
        assert!(message.contains('3'), "{message}");
    }

    #[test]
    fn duplicate_elements_rejected() {
        let (library, steel) = steel_library();
        let assigned = assignment(&steel, vec![1, 1]);
        let message = invalid_message(validate_assignment(&library, &assigned, 3));
        assert!(message.contains("duplicate"), "{message}");
    }

    #[test]
    fn stale_assignment_rejected_after_bump_revision() {
        let (mut library, steel) = steel_library();
        let assigned = assignment(&steel, vec![0, 2]);
        assert_eq!(validate_assignment(&library, &assigned, 3), Ok(()));
        let new_revision = library
            .bump_revision(&steel.id)
            .expect("bump steel revision");
        assert_eq!(new_revision, steel.revision + 1);
        let message = invalid_message(validate_assignment(&library, &assigned, 3));
        assert!(message.contains("outdated"), "{message}");
        assert!(
            message.contains(&format!("assignment rev {}", steel.revision)),
            "{message}"
        );
        assert!(
            message.contains(&format!("library rev {}", steel.revision + 1)),
            "{message}"
        );
        let refreshed = MaterialAssignment {
            revision: new_revision,
            ..assigned
        };
        assert_eq!(validate_assignment(&library, &refreshed, 3), Ok(()));
    }

    #[test]
    fn exact_cover_accepted() {
        let (library, steel) = steel_library();
        let assignments = vec![assignment(&steel, vec![0, 1]), assignment(&steel, vec![2])];
        assert_eq!(assignments_cover(&library, &assignments, 3), Ok(()));
        assert_eq!(assignments_cover(&library, &[], 0), Ok(()));
    }

    #[test]
    fn overlapping_cover_rejected() {
        let (library, steel) = steel_library();
        let assignments = vec![
            assignment(&steel, vec![0, 1]),
            assignment(&steel, vec![1, 2]),
        ];
        let message = invalid_message(assignments_cover(&library, &assignments, 3));
        assert!(message.contains("overlap"), "{message}");
        assert!(message.contains('2'), "{message}");
    }

    #[test]
    fn gapped_cover_rejected() {
        let (library, steel) = steel_library();
        let assignments = vec![assignment(&steel, vec![0])];
        let message = invalid_message(assignments_cover(&library, &assignments, 3));
        assert!(message.contains("uncovered"), "{message}");
        assert!(message.contains("1 of 3"), "{message}");
    }

    #[test]
    fn cover_propagates_invalid_assignment() {
        let (library, steel) = steel_library();
        let mut stale = assignment(&steel, vec![0, 1, 2]);
        stale.revision += 1;
        let message = invalid_message(assignments_cover(&library, &[stale], 3));
        assert!(message.contains("outdated"), "{message}");
    }
}
