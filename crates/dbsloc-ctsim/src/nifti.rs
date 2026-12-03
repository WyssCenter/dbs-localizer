// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

use std::path::Path;

use crate::error::{Result, SimError};

fn put_i16(b: &mut [u8], at: usize, v: i16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

fn put_f32(b: &mut [u8], at: usize, v: f32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// Uncompressed NIfTI-1 (`.nii`), `int16`, sform only (code 1, scanner).
pub fn encode_i16(
    dims: [usize; 3],
    affine: &[[f64; 4]; 3],
    data: &[i16],
    descrip: &str,
) -> Vec<u8> {
    let mut h = vec![0u8; 352];
    h[0..4].copy_from_slice(&348i32.to_le_bytes());
    h[38] = b'r';
    put_i16(&mut h, 40, 3);
    for (k, d) in dims.iter().enumerate() {
        put_i16(&mut h, 42 + 2 * k, *d as i16);
    }
    for k in 3..7 {
        put_i16(&mut h, 42 + 2 * k, 1);
    }
    put_i16(&mut h, 70, 4);
    put_i16(&mut h, 72, 16);
    put_f32(&mut h, 76, 1.0);
    let norms = [0, 1, 2]
        .map(|k| (affine[0][k].powi(2) + affine[1][k].powi(2) + affine[2][k].powi(2)).sqrt());
    for (k, n) in norms.iter().enumerate() {
        put_f32(&mut h, 80 + 4 * k, *n as f32);
    }
    put_f32(&mut h, 108, 352.0);
    put_f32(&mut h, 112, 1.0);
    h[123] = 2;
    let d = descrip.as_bytes();
    let n = d.len().min(79);
    h[148..148 + n].copy_from_slice(&d[..n]);
    put_i16(&mut h, 254, 1);
    for (r, row) in affine.iter().enumerate() {
        for (c, v) in row.iter().enumerate() {
            put_f32(&mut h, 280 + 16 * r + 4 * c, *v as f32);
        }
    }
    h[344..348].copy_from_slice(b"n+1\0");
    h.reserve(2 * data.len());
    for v in data {
        h.extend_from_slice(&v.to_le_bytes());
    }
    h
}

pub fn write_i16(
    path: &Path,
    dims: [usize; 3],
    affine: &[[f64; 4]; 3],
    data: &[i16],
    descrip: &str,
) -> Result<()> {
    std::fs::write(path, encode_i16(dims, affine, data, descrip)).map_err(|source| {
        SimError::Write {
            path: path.to_owned(),
            source,
        }
    })
}

pub struct NiftiI16 {
    pub dims: [usize; 3],
    pub affine: [[f64; 4]; 3],
    pub data: Vec<i16>,
}

/// Reads back what `encode_i16` writes (tests and the bench).
pub fn decode_i16(b: &[u8]) -> Option<NiftiI16> {
    let i16_at = |at: usize| b.get(at..at + 2).map(|s| i16::from_le_bytes([s[0], s[1]]));
    let f32_at = |at: usize| {
        b.get(at..at + 4)
            .map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    if b.get(344..347)? != b"n+1" || i16_at(70)? != 4 {
        return None;
    }
    let dims = [
        usize::try_from(i16_at(42)?).ok()?,
        usize::try_from(i16_at(44)?).ok()?,
        usize::try_from(i16_at(46)?).ok()?,
    ];
    let mut affine = [[0.0; 4]; 3];
    for (r, row) in affine.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = f64::from(f32_at(280 + 16 * r + 4 * c)?);
        }
    }
    let off = f32_at(108)? as usize;
    let n = dims[0] * dims[1] * dims[2];
    let raw = b.get(off..off + 2 * n)?;
    let data = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|s| i16::from_le_bytes(*s))
        .collect();
    Some(NiftiI16 { dims, affine, data })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let a = [
            [0.5, 0.0, 0.0, -3.0],
            [0.0, 0.5, 0.1, 2.0],
            [0.0, 0.0, 1.0, 7.0],
        ];
        let data: Vec<i16> = (0..24).map(|v| v * 100 - 1024).collect();
        let b = encode_i16([2, 3, 4], &a, &data, "test");
        assert_eq!(b.len(), 352 + 48);
        let r = decode_i16(&b).unwrap();
        assert_eq!(r.dims, [2, 3, 4]);
        assert_eq!(r.data, data);
        assert!((r.affine[1][2] - 0.1).abs() < 1e-6);
    }
}
