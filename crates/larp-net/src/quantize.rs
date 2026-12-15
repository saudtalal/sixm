//! Fixed-point quantization and idle deadzone filtering for OneSync entity updates.

use serde::{Deserialize, Serialize};

use crate::entity::Vec3;

/// Grid resolution for fixed-point positions (`1 / 128 m ≈ 7.8125 mm`).
pub const POS_SCALE: f32 = 128.0;
/// Maximum representable linear velocity per axis in meters per second (`±150 m/s`).
pub const MAX_VEL: f32 = 150.0;
/// Maximum representable Euler rotation per axis in degrees (`±180°`).
pub const MAX_ROT_DEG: f32 = 180.0;
/// Maximum representable vehicle steering angle in degrees (`±45°`).
pub const MAX_STEERING_DEG: f32 = 45.0;
/// Speeds strictly below `0.05 m/s` are snapped to zero to suppress idle jitter.
pub const IDLE_VEL_DEADZONE: f32 = 0.05;
/// Position deltas strictly below `2` grid units (`~1.56 cm`) are suppressed when idle.
pub const IDLE_POS_DEADZONE_UNITS: i32 = 2;

const I16_MAX_F32: f32 = i16::MAX as f32;
const I8_MAX_F32: f32 = i8::MAX as f32;

/// Quantized 3D position scaled by [`POS_SCALE`] (`128.0`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct QuantizedPos {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl QuantizedPos {
    /// Quantizes a finite [`Vec3`] into fixed-point coordinates, returning `None` on `NaN`/`Inf`.
    pub fn from_vec3(v: Vec3) -> Option<Self> {
        if !v.is_finite() {
            return None;
        }
        Some(Self {
            x: quantize_pos_axis(v.x),
            y: quantize_pos_axis(v.y),
            z: quantize_pos_axis(v.z),
        })
    }

    /// Converts quantized coordinates back to world-space meters.
    pub fn to_vec3(self) -> Vec3 {
        Vec3 {
            x: self.x as f32 / POS_SCALE,
            y: self.y as f32 / POS_SCALE,
            z: self.z as f32 / POS_SCALE,
        }
    }

    /// Computes a compact `[i16; 3]` offset from `baseline` if all axes fit within `i16` (`±255.99 m`).
    pub fn delta_from(self, baseline: Self) -> Option<[i16; 3]> {
        let dx = i16::try_from(i64::from(self.x) - i64::from(baseline.x)).ok()?;
        let dy = i16::try_from(i64::from(self.y) - i64::from(baseline.y)).ok()?;
        let dz = i16::try_from(i64::from(self.z) - i64::from(baseline.z)).ok()?;
        Some([dx, dy, dz])
    }

    /// Applies a relative `[i16; 3]` delta using saturating arithmetic.
    pub fn apply_delta(self, delta: [i16; 3]) -> Self {
        Self {
            x: self.x.saturating_add(i32::from(delta[0])),
            y: self.y.saturating_add(i32::from(delta[1])),
            z: self.z.saturating_add(i32::from(delta[2])),
        }
    }

    /// Returns `true` if every axis differs from `other` by strictly fewer than [`IDLE_POS_DEADZONE_UNITS`].
    pub fn within_deadzone(self, other: Self) -> bool {
        let limit = i64::from(IDLE_POS_DEADZONE_UNITS);
        (i64::from(self.x) - i64::from(other.x)).abs() < limit
            && (i64::from(self.y) - i64::from(other.y)).abs() < limit
            && (i64::from(self.z) - i64::from(other.z)).abs() < limit
    }
}

fn quantize_pos_axis(value: f32) -> i32 {
    let scaled = (f64::from(value) * f64::from(POS_SCALE)).round();
    scaled.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
}

/// Quantized 3D velocity mapped symmetrically to `±150.0 m/s`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct QuantizedVel {
    pub x: i16,
    pub y: i16,
    pub z: i16,
}

impl QuantizedVel {
    /// Quantizes a finite velocity vector, clamping components to `±150.0 m/s`.
    pub fn from_vec3(v: Vec3) -> Option<Self> {
        if !v.is_finite() {
            return None;
        }
        Some(Self {
            x: quantize_symmetric_i16(v.x, MAX_VEL),
            y: quantize_symmetric_i16(v.y, MAX_VEL),
            z: quantize_symmetric_i16(v.z, MAX_VEL),
        })
    }

    /// Converts back to meters per second.
    pub fn to_vec3(self) -> Vec3 {
        Vec3 {
            x: dequantize_symmetric_i16(self.x, MAX_VEL),
            y: dequantize_symmetric_i16(self.y, MAX_VEL),
            z: dequantize_symmetric_i16(self.z, MAX_VEL),
        }
    }
}

/// Quantized 3D Euler rotation mapped symmetrically to `±180.0°`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct QuantizedRot3 {
    pub x: i16,
    pub y: i16,
    pub z: i16,
}

impl QuantizedRot3 {
    /// Quantizes a finite Euler rotation vector, clamping components to `±180.0°`.
    pub fn from_vec3(v: Vec3) -> Option<Self> {
        if !v.is_finite() {
            return None;
        }
        Some(Self {
            x: quantize_symmetric_i16(v.x, MAX_ROT_DEG),
            y: quantize_symmetric_i16(v.y, MAX_ROT_DEG),
            z: quantize_symmetric_i16(v.z, MAX_ROT_DEG),
        })
    }

    /// Converts back to degrees (`±180.0°`).
    pub fn to_vec3(self) -> Vec3 {
        Vec3 {
            x: dequantize_symmetric_i16(self.x, MAX_ROT_DEG),
            y: dequantize_symmetric_i16(self.y, MAX_ROT_DEG),
            z: dequantize_symmetric_i16(self.z, MAX_ROT_DEG),
        }
    }
}

fn quantize_symmetric_i16(value: f32, max_abs: f32) -> i16 {
    let clamped = value.clamp(-max_abs, max_abs);
    let scaled = ((clamped / max_abs) * I16_MAX_F32).round();
    scaled.clamp(-I16_MAX_F32, I16_MAX_F32) as i16
}

fn dequantize_symmetric_i16(q: i16, max_abs: f32) -> f32 {
    // Clamp `i16::MIN` (-32768) to -32767 so corrupted wire values stay within `±max_abs`.
    let clamped = q.max(-i16::MAX);
    (f32::from(clamped) / I16_MAX_F32) * max_abs
}

/// Quantizes a heading in degrees to `u16` over `[0°, 360°)` (`~0.0055°` resolution).
/// Returns `None` if `deg` is not finite.
pub fn quantize_heading(deg: f32) -> Option<u16> {
    if !deg.is_finite() {
        return None;
    }
    let normalized = deg.rem_euclid(360.0);
    let steps = ((f64::from(normalized) / 360.0) * 65536.0).round() as u32;
    Some((steps % 65536) as u16)
}

/// Dequantizes a `u16` heading back to degrees in `[0.0, 360.0)`.
pub fn dequantize_heading(q: u16) -> f32 {
    (f32::from(q) / 65536.0) * 360.0
}

/// Quantizes a vehicle steering angle in degrees (`±45.0°`) to `i8`.
/// Returns `None` if `deg` is not finite.
pub fn quantize_steering(deg: f32) -> Option<i8> {
    if !deg.is_finite() {
        return None;
    }
    let clamped = deg.clamp(-MAX_STEERING_DEG, MAX_STEERING_DEG);
    let scaled = ((clamped / MAX_STEERING_DEG) * I8_MAX_F32).round();
    Some(scaled.clamp(-I8_MAX_F32, I8_MAX_F32) as i8)
}

/// Dequantizes an `i8` steering angle back to degrees (`±45.0°`).
pub fn dequantize_steering(q: i8) -> f32 {
    let clamped = q.max(-i8::MAX);
    (f32::from(clamped) / I8_MAX_F32) * MAX_STEERING_DEG
}

/// Zeros out velocity vectors whose speed is strictly below [`IDLE_VEL_DEADZONE`] (`0.05 m/s`).
pub fn apply_idle_vel_deadzone(vel: Vec3) -> Vec3 {
    if !vel.is_finite() || vel.length_sq() < IDLE_VEL_DEADZONE * IDLE_VEL_DEADZONE {
        Vec3::ZERO
    } else {
        vel
    }
}

/// Suppresses position jitter smaller than [`IDLE_POS_DEADZONE_UNITS`] (`2` grid units ≈ `1.56 cm`).
pub fn suppress_idle_pos_delta(prev: QuantizedPos, next: QuantizedPos) -> QuantizedPos {
    if next.within_deadzone(prev) {
        prev
    } else {
        next
    }
}

/// Applies both the position and velocity idle deadzones in a single step.
pub fn apply_idle_deadzone(
    prev_pos: Option<QuantizedPos>,
    pos: QuantizedPos,
    vel: Vec3,
) -> (QuantizedPos, Vec3) {
    let filtered_pos = match prev_pos {
        Some(prev) => suppress_idle_pos_delta(prev, pos),
        None => pos,
    };
    let filtered_vel = apply_idle_vel_deadzone(vel);
    (filtered_pos, filtered_vel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantized_pos_round_trip_and_delta_range() {
        let orig = Vec3::new(-1234.56, 7890.125, 42.333);
        let q = QuantizedPos::from_vec3(orig).unwrap();
        let back = q.to_vec3();
        let max_err = 0.5 / POS_SCALE + 1e-4;
        assert!((orig.x - back.x).abs() <= max_err);
        assert!((orig.y - back.y).abs() <= max_err);
        assert!((orig.z - back.z).abs() <= max_err);

        // Within ±255 m fits in [i16; 3].
        let moved =
            QuantizedPos::from_vec3(Vec3::new(orig.x + 120.5, orig.y - 200.25, orig.z + 10.0))
                .unwrap();
        let d = moved.delta_from(q).unwrap();
        assert_eq!(q.apply_delta(d), moved);

        // Beyond ±256 m returns None so delta encoder falls back to absolute coords.
        let far = QuantizedPos::from_vec3(Vec3::new(orig.x + 300.0, orig.y, orig.z)).unwrap();
        assert!(far.delta_from(q).is_none());
    }

    #[test]
    fn quantized_vel_and_rot_precision_and_clamping() {
        let vel = Vec3::new(12.34, -99.5, 0.0);
        let qv = QuantizedVel::from_vec3(vel).unwrap();
        let bv = qv.to_vec3();
        assert!((vel.x - bv.x).abs() < 0.01);
        assert!((vel.y - bv.y).abs() < 0.01);
        assert_eq!(bv.z, 0.0);

        // Clamping out-of-range velocity to ±150 m/s.
        let extreme_vel = QuantizedVel::from_vec3(Vec3::new(500.0, -999.0, 150.0)).unwrap();
        assert_eq!(extreme_vel.x, i16::MAX);
        assert_eq!(extreme_vel.y, -i16::MAX);
        assert_eq!(extreme_vel.z, i16::MAX);
        let clamped_back = extreme_vel.to_vec3();
        assert!((clamped_back.x - MAX_VEL).abs() < 1e-4);
        assert!((clamped_back.y + MAX_VEL).abs() < 1e-4);

        // Wire i16::MIN (-32768) still stays within ±MAX_VEL.
        let min_wire = QuantizedVel {
            x: i16::MIN,
            y: 0,
            z: 0,
        };
        assert!((min_wire.to_vec3().x + MAX_VEL).abs() < 1e-4);

        // Rotation ±180 deg round-trip & clamping.
        let rot = Vec3::new(-45.25, 179.5, 0.0);
        let qr = QuantizedRot3::from_vec3(rot).unwrap();
        let br = qr.to_vec3();
        assert!((rot.x - br.x).abs() < 0.01);
        assert!((rot.y - br.y).abs() < 0.01);
        assert_eq!(br.z, 0.0);

        let extreme_rot = QuantizedRot3::from_vec3(Vec3::new(250.0, -300.0, 0.0)).unwrap();
        assert_eq!(extreme_rot.x, i16::MAX);
        assert_eq!(extreme_rot.y, -i16::MAX);
    }

    #[test]
    fn heading_and_steering_round_trip_and_wrap() {
        for deg in [0.0f32, 45.0, 90.0, 180.0, 270.0, 359.5] {
            let q = quantize_heading(deg).unwrap();
            let back = dequantize_heading(q);
            assert!((deg - back).abs() < 0.01, "deg={deg}, back={back}");
        }
        // Negative and >360 wrap cleanly.
        assert_eq!(quantize_heading(-90.0), quantize_heading(270.0));
        assert_eq!(quantize_heading(450.0), quantize_heading(90.0));
        assert_eq!(quantize_heading(360.0), Some(0));
        assert_eq!(quantize_heading(359.999), Some(0));

        // Steering ±45 deg precision & clamping.
        for deg in [-45.0f32, -22.5, 0.0, 15.0, 45.0] {
            let q = quantize_steering(deg).unwrap();
            let back = dequantize_steering(q);
            assert!((deg - back).abs() < 0.4, "deg={deg}, back={back}");
        }
        assert_eq!(quantize_steering(90.0), Some(i8::MAX));
        assert_eq!(quantize_steering(-90.0), Some(-i8::MAX));
        assert!((dequantize_steering(i8::MIN) + MAX_STEERING_DEG).abs() < 1e-4);
    }

    #[test]
    fn quantizers_reject_nan_and_infinity() {
        let nan_vec = Vec3::new(f32::NAN, 0.0, 0.0);
        let inf_vec = Vec3::new(0.0, f32::INFINITY, 0.0);
        assert!(QuantizedPos::from_vec3(nan_vec).is_none());
        assert!(QuantizedPos::from_vec3(inf_vec).is_none());
        assert!(QuantizedVel::from_vec3(nan_vec).is_none());
        assert!(QuantizedRot3::from_vec3(inf_vec).is_none());
        assert!(quantize_heading(f32::NAN).is_none());
        assert!(quantize_heading(f32::NEG_INFINITY).is_none());
        assert!(quantize_steering(f32::NAN).is_none());
        assert!(quantize_steering(f32::INFINITY).is_none());
    }

    #[test]
    fn idle_deadzone_suppresses_jitter_and_preserves_real_motion() {
        let base = QuantizedPos {
            x: 1000,
            y: 2000,
            z: 3000,
        };
        // 1 grid unit (~7.8 mm) is suppressed.
        let jitter = QuantizedPos {
            x: 1001,
            y: 1999,
            z: 3000,
        };
        let (pos_out, vel_out) =
            apply_idle_deadzone(Some(base), jitter, Vec3::new(0.02, -0.02, 0.01));
        assert_eq!(pos_out, base);
        assert_eq!(vel_out, Vec3::ZERO);

        // 2 grid units (~1.56 cm) or >= 0.05 m/s velocity passes through.
        let real_move = QuantizedPos {
            x: 1002,
            y: 2000,
            z: 3000,
        };
        let real_vel = Vec3::new(0.05, 0.0, 0.0);
        let (pos_out, vel_out) = apply_idle_deadzone(Some(base), real_move, real_vel);
        assert_eq!(pos_out, real_move);
        assert_eq!(vel_out, real_vel);
    }
}
