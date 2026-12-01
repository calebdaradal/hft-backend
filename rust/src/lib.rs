//! Rust accelerators. The Python implementations are the reference; these must match bit-for-bit
//! (tested in tests/test_rust_parity.py). Only hot, deterministic kernels live here.
use pyo3::prelude::*;

/// FNV-1a 64-bit over raw bytes: the canonical-hash primitive (spec 2.5). Stable across platforms.
#[pyfunction]
fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in data {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[pymodule]
fn hft_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fnv1a64, m)?)?;
    Ok(())
}
