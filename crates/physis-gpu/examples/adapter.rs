//! Print the backend selected by the same adapter picker the CLI uses.
//! The clean-build script compares this value with both GPU run reports.
use std::process::ExitCode;

fn main() -> ExitCode {
    match physis_gpu::Device::new() {
        Ok(device) => {
            println!("backend: gpu ({})", device.info().backend);
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("no usable GPU adapter: {error}");
            ExitCode::from(3)
        }
    }
}
