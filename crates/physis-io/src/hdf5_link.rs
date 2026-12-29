//! Minimal direct bindings to the system HDF5 C library.
//!
//! This module is the only `unsafe` in the crate, and it exists only
//! under the optional `hdf5` feature. It declares just the HDF5 entry
//! points the writer needs, by hand, from the installed headers
//! (HDF5 2.3.1 under `/opt/homebrew`); no binding-generator crate is
//! involved. Every identifier or status the library returns is
//! checked: a negative `hid_t` (the failure sentinel) or a negative
//! `herr_t` becomes [`FormatError::Io`] naming the failing call.
//!
//! Constants used, as the installed headers actually define them:
//!
//! - `H5P_DEFAULT` is the macro `0` (`H5Ppublic.h`), the default
//!   property-list identifier passed wherever one is required.
//! - `H5S_ALL` is the macro `0` (`H5Spublic.h`), the whole-dataspace
//!   selection passed as both memory and file space to `H5Dwrite`.
//!   It is a macro, not an `H5S_ALL_g` variable, in this version.
//! - `H5F_ACC_TRUNC` is `0x0002u` (`H5Fpublic.h`), so `H5Fcreate`
//!   overwrites an existing file.
//! - `H5T_NATIVE_DOUBLE` is the macro `(H5OPEN H5T_NATIVE_DOUBLE_g)`
//!   (`H5Tpublic.h`), whose `H5OPEN` guard initialises the library on
//!   first use. The underlying predefined-datatype identifier is the
//!   extern variable `H5T_NATIVE_DOUBLE_g`, declared below and read
//!   only after a successful `H5Fcreate`, by which point the library
//!   has been opened and the variable holds its identifier.
//! - `hid_t` is `int64_t` (`H5Ipublic.h`), `herr_t` is `int` and
//!   `hsize_t` is `uint64_t` (`H5Public.h`).
//!
//! Trailing singleton extents are trimmed exactly as the NetCDF
//! Classic writer trims them: `[nx, ny, 1]` becomes a 2D dataset,
//! `[nx, 1, 1]` a 1D one and `[1, 1, 1]` a scalar.
#![allow(unsafe_code)]

use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::path::{Path, PathBuf};
use std::ptr;

use crate::formats::{FieldData, FormatError};

/// `hid_t`: `typedef int64_t hid_t;` (`H5Ipublic.h`).
type HidT = i64;
/// `herr_t`: `typedef int herr_t;` (`H5Public.h`).
type HerrT = c_int;
/// `hsize_t`: `typedef uint64_t hsize_t;` (`H5Public.h`).
type HSizeT = u64;

/// `H5P_DEFAULT`, the macro `0` (`H5Ppublic.h`).
const H5P_DEFAULT: HidT = 0;
/// `H5S_ALL`, the macro `0` (`H5Spublic.h`): whole-dataspace selection.
const H5S_ALL: HidT = 0;
/// `H5F_ACC_TRUNC`, `0x0002u` (`H5Fpublic.h`): overwrite existing files.
const H5F_ACC_TRUNC: c_uint = 0x0002;

#[allow(non_snake_case)]
unsafe extern "C" {
    /// `hid_t H5Fcreate(const char *filename, unsigned flags, hid_t fcpl_id, hid_t fapl_id);` (`H5Fpublic.h`).
    fn H5Fcreate(filename: *const c_char, flags: c_uint, fcpl_id: HidT, fapl_id: HidT) -> HidT;
    /// `herr_t H5Fclose(hid_t file_id);` (`H5Fpublic.h`).
    fn H5Fclose(file_id: HidT) -> HerrT;
    /// `hid_t H5Screate_simple(int rank, const hsize_t dims[], const hsize_t maxdims[]);` (`H5Spublic.h`).
    fn H5Screate_simple(rank: c_int, dims: *const HSizeT, maxdims: *const HSizeT) -> HidT;
    /// `herr_t H5Sclose(hid_t space_id);` (`H5Spublic.h`).
    fn H5Sclose(space_id: HidT) -> HerrT;
    /// `hid_t H5Dcreate2(hid_t loc_id, const char *name, hid_t type_id, hid_t space_id, hid_t lcpl_id, hid_t dcpl_id, hid_t dapl_id);` (`H5Dpublic.h`).
    fn H5Dcreate2(
        loc_id: HidT,
        name: *const c_char,
        type_id: HidT,
        space_id: HidT,
        lcpl_id: HidT,
        dcpl_id: HidT,
        dapl_id: HidT,
    ) -> HidT;
    /// `herr_t H5Dwrite(hid_t dset_id, hid_t mem_type_id, hid_t mem_space_id, hid_t file_space_id, hid_t dxpl_id, const void *buf);` (`H5Dpublic.h`).
    fn H5Dwrite(
        dset_id: HidT,
        mem_type_id: HidT,
        mem_space_id: HidT,
        file_space_id: HidT,
        dxpl_id: HidT,
        buf: *const c_void,
    ) -> HerrT;
    /// `herr_t H5Dclose(hid_t dset_id);` (`H5Dpublic.h`).
    fn H5Dclose(dset_id: HidT) -> HerrT;
    /// Predefined native-double datatype identifier: `H5_DLLVAR hid_t H5T_NATIVE_DOUBLE_g;` (`H5Tpublic.h`), behind the `H5T_NATIVE_DOUBLE` macro.
    static H5T_NATIVE_DOUBLE_g: HidT;
}

/// A field converted for the C calls: dataset name plus trimmed extents.
struct PreparedDataset {
    name: CString,
    dims: Vec<HSizeT>,
    rank: c_int,
}

/// Maps a negative identifier return to [`FormatError::Io`].
fn check_hid(call: &'static str, id: HidT) -> Result<HidT, FormatError> {
    if id < 0 {
        Err(FormatError::Io(format!(
            "HDF5 {call} failed: returned identifier {id}"
        )))
    } else {
        Ok(id)
    }
}

/// Maps a negative status return to [`FormatError::Io`].
fn check_herr(call: &'static str, status: HerrT) -> Result<(), FormatError> {
    if status < 0 {
        Err(FormatError::Io(format!(
            "HDF5 {call} failed with status {status}"
        )))
    } else {
        Ok(())
    }
}

/// Number of dimensions after trimming trailing singleton extents,
/// matching the NetCDF writer: `[nx, ny, 1]` is 2, `[nx, 1, 1]` is 1
/// and `[1, 1, 1]` is a scalar (0).
fn effective_ndims(dims: [usize; 3]) -> usize {
    let mut ndims = dims.len();
    while ndims > 0 && dims[ndims - 1] == 1 {
        ndims -= 1;
    }
    ndims
}

/// Writes `fields` as datasets in a new HDF5 file at `path`.
///
/// Callers validate the field list (non-empty, unique names, payload
/// lengths) before delegating; this function additionally rejects
/// zero extents and converts every name, extent and rank before
/// `H5Fcreate` touches the filesystem, so a rejected list creates
/// no file. Parent directories are created after validation,
/// matching `write_netcdf_classic`.
///
/// # Errors
///
/// Returns [`FormatError::InvalidInput`] for a zero extent, a name or
/// path containing a NUL byte, or an extent/rank that does not fit
/// the C types. Every negative return from the HDF5 library is
/// [`FormatError::Io`] naming the failing call.
pub fn write(path: &Path, fields: &[FieldData]) -> Result<PathBuf, FormatError> {
    // Conversion and validation first: nothing below this block may
    // run for a field list that cannot be written.
    let path_c = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| {
        FormatError::InvalidInput(format!("HDF5 file path {path:?} contains a NUL byte"))
    })?;
    let mut prepared: Vec<PreparedDataset> = Vec::with_capacity(fields.len());
    for field in fields {
        if field.dims.contains(&0) {
            return Err(FormatError::InvalidInput(format!(
                "field {:?} has a zero extent in dims {:?}; HDF5 extents must be positive",
                field.name, field.dims
            )));
        }
        let ndims = effective_ndims(field.dims);
        let mut dims: Vec<HSizeT> = Vec::with_capacity(ndims);
        for &extent in &field.dims[..ndims] {
            dims.push(HSizeT::try_from(extent).map_err(|_| {
                FormatError::InvalidInput(format!(
                    "field {:?} extent {extent} does not fit an HDF5 hsize_t",
                    field.name
                ))
            })?);
        }
        let rank = c_int::try_from(ndims).map_err(|_| {
            FormatError::InvalidInput(format!(
                "field {:?} rank {ndims} does not fit a C int",
                field.name
            ))
        })?;
        let name = CString::new(field.name.as_str()).map_err(|_| {
            FormatError::InvalidInput(format!(
                "field name {:?} contains a NUL byte and cannot be an HDF5 dataset name",
                field.name
            ))
        })?;
        prepared.push(PreparedDataset { name, dims, rank });
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = check_hid("H5Fcreate", unsafe {
        H5Fcreate(path_c.as_ptr(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)
    })?;
    // The file exists now, so the library is initialised and the
    // predefined-datatype variable holds its identifier (see the
    // module docs on `H5T_NATIVE_DOUBLE`).
    let mut result = Ok(());
    let type_id = unsafe { H5T_NATIVE_DOUBLE_g };
    if type_id < 0 {
        result = Err(FormatError::Io(format!(
            "HDF5 H5T_NATIVE_DOUBLE_g failed: returned identifier {type_id}"
        )));
    } else {
        for (field, dataset) in fields.iter().zip(&prepared) {
            if let Err(error) = write_dataset(file, type_id, field, dataset) {
                result = Err(error);
                break;
            }
        }
    }
    let close_status = unsafe { H5Fclose(file) };
    if result.is_ok() {
        check_herr("H5Fclose", close_status)?;
    }
    result?;
    Ok(path.to_path_buf())
}

/// Creates one dataset in `file`, writes the payload, and closes the
/// dataset and its dataspace on every path.
fn write_dataset(
    file: HidT,
    type_id: HidT,
    field: &FieldData,
    dataset: &PreparedDataset,
) -> Result<(), FormatError> {
    // A NULL maxdims makes the dataspace fixed-size at `dims`; both
    // pointers are NULL for a scalar (rank 0) dataspace.
    let dims_ptr = if dataset.dims.is_empty() {
        ptr::null()
    } else {
        dataset.dims.as_ptr()
    };
    let space = check_hid("H5Screate_simple", unsafe {
        H5Screate_simple(dataset.rank, dims_ptr, ptr::null())
    })?;
    let dset = match check_hid("H5Dcreate2", unsafe {
        H5Dcreate2(
            file,
            dataset.name.as_ptr(),
            type_id,
            space,
            H5P_DEFAULT,
            H5P_DEFAULT,
            H5P_DEFAULT,
        )
    }) {
        Ok(dset) => dset,
        Err(error) => {
            let _ = unsafe { H5Sclose(space) };
            return Err(error);
        }
    };
    // `H5S_ALL` for both spaces selects the whole dataset, and the
    // payload length was validated against the trimmed extents, so
    // the buffer holds exactly one value per dataset element.
    let write_status = unsafe {
        H5Dwrite(
            dset,
            type_id,
            H5S_ALL,
            H5S_ALL,
            H5P_DEFAULT,
            field.values.as_ptr().cast::<c_void>(),
        )
    };
    let dset_status = unsafe { H5Dclose(dset) };
    let space_status = unsafe { H5Sclose(space) };
    check_herr("H5Dwrite", write_status)?;
    check_herr("H5Dclose", dset_status)?;
    check_herr("H5Sclose", space_status)?;
    Ok(())
}
