//! Compact little-endian bitmask delta encoding/decoding and keyframe-anchored history.

use serde::{Deserialize, Serialize};

use crate::entity::{EntityKind, NetId, PedState, PedVehicleSeat, VehicleState};
use crate::quantize::{
    QuantizedPos, QuantizedRot3, QuantizedVel, apply_idle_vel_deadzone, dequantize_heading,
    dequantize_steering, quantize_heading, quantize_steering, suppress_idle_pos_delta,
};

/// Ring-buffer slot count for [`DeltaHistory`].
pub const DELTA_HISTORY_CAPACITY: usize = 32;

/// Number of sequence ticks between forced full keyframes (`20` ticks = `1.0 s` at `20 Hz`).
pub const KEYFRAME_INTERVAL: u32 = 20;

const VEH_HEALTH_SCALE: f32 = 4.0;
const AIM_FLAG_IS_AIMING: u8 = 1 << 0;
const AIM_FLAG_IS_SHOOTING: u8 = 1 << 1;
const AIM_FLAG_HAS_TARGET: u8 = 1 << 2;
const AIM_FLAG_KNOWN: u8 = AIM_FLAG_IS_AIMING | AIM_FLAG_IS_SHOOTING | AIM_FLAG_HAS_TARGET;

const VEH_VITAL_ENGINE_ON: u8 = 1 << 0;
const VEH_VITAL_SIREN_ON: u8 = 1 << 1;
const VEH_VITAL_KNOWN: u8 = VEH_VITAL_ENGINE_ON | VEH_VITAL_SIREN_ON;

/// Bitmask flags for [`CompressedEntityDelta`] payloads carrying [`EntityKind::Ped`] updates.
pub mod ped_mask {
    pub const FULL_KEYFRAME: u16 = 1 << 0;
    pub const POS: u16 = 1 << 1;
    pub const POS_ABS: u16 = 1 << 2;
    pub const VEL: u16 = 1 << 3;
    pub const HEADING: u16 = 1 << 4;
    pub const HEALTH: u16 = 1 << 5;
    pub const WEAPON: u16 = 1 << 6;
    pub const AIM: u16 = 1 << 7;
    pub const SEAT: u16 = 1 << 8;
    pub const FLAGS: u16 = 1 << 9;
    pub const ALL_KNOWN: u16 = (1 << 10) - 1;
}

/// Bitmask flags for [`CompressedEntityDelta`] payloads carrying [`EntityKind::Vehicle`] updates.
pub mod veh_mask {
    pub const FULL_KEYFRAME: u16 = 1 << 0;
    pub const POS: u16 = 1 << 1;
    pub const POS_ABS: u16 = 1 << 2;
    pub const VEL: u16 = 1 << 3;
    pub const ROT: u16 = 1 << 4;
    pub const HEADING: u16 = 1 << 5;
    pub const STEERING: u16 = 1 << 6;
    pub const VITALS: u16 = 1 << 7;
    pub const ALL_KNOWN: u16 = (1 << 8) - 1;
}

/// Errors produced when quantizing, encoding, or decoding entity deltas.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DeltaError {
    #[error("non-finite floating point value in entity state")]
    NonFiniteFloat,
    #[error("missing baseline snapshot for non-keyframe delta (expected baseline_seq {expected})")]
    MissingBaseline { expected: u32 },
    #[error("unexpected end of delta payload (needed {needed} bytes, remaining {remaining})")]
    TruncatedPayload { needed: usize, remaining: usize },
    #[error("trailing unread bytes in delta payload ({remaining} bytes)")]
    TrailingBytes { remaining: usize },
    #[error("unknown mask bits set: 0x{mask:04x}")]
    UnknownMaskBits { mask: u16 },
    #[error("entity kind mismatch: expected {expected:?}, got {actual:?}")]
    EntityKindMismatch {
        expected: EntityKind,
        actual: EntityKind,
    },
    #[error("invalid delta payload field: {0}")]
    InvalidField(&'static str),
}

/// Quantized, wire-ready snapshot of a ped's dynamic state.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct QuantizedPedSnapshot {
    pub pos: QuantizedPos,
    pub vel: QuantizedVel,
    pub heading: u16,
    pub health: u16,
    pub weapon_hash: u32,
    pub is_aiming: bool,
    pub is_shooting: bool,
    pub aim_target: Option<QuantizedPos>,
    pub in_vehicle: Option<PedVehicleSeat>,
    pub flags: u16,
}

impl QuantizedPedSnapshot {
    /// Quantizes a [`PedState`], rejecting any non-finite floats and applying the velocity deadzone.
    pub fn from_state(state: &PedState) -> Result<Self, DeltaError> {
        let pos = QuantizedPos::from_vec3(state.pos).ok_or(DeltaError::NonFiniteFloat)?;
        if !state.vel.is_finite() {
            return Err(DeltaError::NonFiniteFloat);
        }
        let filtered_vel = apply_idle_vel_deadzone(state.vel);
        let vel = QuantizedVel::from_vec3(filtered_vel).ok_or(DeltaError::NonFiniteFloat)?;
        let heading = quantize_heading(state.heading).ok_or(DeltaError::NonFiniteFloat)?;
        let aim_target = match state.aim_target {
            Some(target) => {
                Some(QuantizedPos::from_vec3(target).ok_or(DeltaError::NonFiniteFloat)?)
            }
            None => None,
        };
        Ok(Self {
            pos,
            vel,
            heading,
            health: state.health,
            weapon_hash: state.weapon_hash,
            is_aiming: state.is_aiming,
            is_shooting: state.is_shooting,
            aim_target,
            in_vehicle: state.in_vehicle,
            flags: state.flags,
        })
    }

    /// Applies this quantized snapshot into a mutable [`PedState`], preserving spawn/task metadata.
    pub fn apply_to_state(&self, state: &mut PedState) {
        state.pos = self.pos.to_vec3();
        state.vel = self.vel.to_vec3();
        state.heading = dequantize_heading(self.heading);
        state.health = self.health;
        state.weapon_hash = self.weapon_hash;
        state.is_aiming = self.is_aiming;
        state.is_shooting = self.is_shooting;
        state.aim_target = self.aim_target.map(QuantizedPos::to_vec3);
        state.in_vehicle = self.in_vehicle;
        state.flags = self.flags;
    }
}

/// Quantized, wire-ready snapshot of a vehicle's dynamic state.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct QuantizedVehSnapshot {
    pub pos: QuantizedPos,
    pub vel: QuantizedVel,
    pub rot: QuantizedRot3,
    pub heading: u16,
    pub steering: i8,
    /// Engine health quantized at `0.25` resolution (`-8192.0..=+8191.75`).
    pub engine_health_q: i16,
    /// Body health quantized at `0.25` resolution (`-8192.0..=+8191.75`).
    pub body_health_q: i16,
    pub engine_on: bool,
    pub siren_on: bool,
    pub flags: u16,
}

impl QuantizedVehSnapshot {
    /// Quantizes a [`VehicleState`], rejecting any non-finite floats and applying the velocity deadzone.
    pub fn from_state(state: &VehicleState) -> Result<Self, DeltaError> {
        let pos = QuantizedPos::from_vec3(state.pos).ok_or(DeltaError::NonFiniteFloat)?;
        if !state.vel.is_finite() {
            return Err(DeltaError::NonFiniteFloat);
        }
        let filtered_vel = apply_idle_vel_deadzone(state.vel);
        let vel = QuantizedVel::from_vec3(filtered_vel).ok_or(DeltaError::NonFiniteFloat)?;
        let rot = QuantizedRot3::from_vec3(state.rot).ok_or(DeltaError::NonFiniteFloat)?;
        let heading = quantize_heading(state.heading).ok_or(DeltaError::NonFiniteFloat)?;
        let steering = quantize_steering(state.steering_angle).ok_or(DeltaError::NonFiniteFloat)?;
        let engine_health_q = quantize_veh_health(state.engine_health)?;
        let body_health_q = quantize_veh_health(state.body_health)?;
        Ok(Self {
            pos,
            vel,
            rot,
            heading,
            steering,
            engine_health_q,
            body_health_q,
            engine_on: state.engine_on,
            siren_on: state.siren_on,
            flags: state.flags,
        })
    }

    /// Applies this quantized snapshot into a mutable [`VehicleState`], preserving model and seats.
    pub fn apply_to_state(&self, state: &mut VehicleState) {
        state.pos = self.pos.to_vec3();
        state.vel = self.vel.to_vec3();
        state.rot = self.rot.to_vec3();
        state.heading = dequantize_heading(self.heading);
        state.steering_angle = dequantize_steering(self.steering);
        state.engine_health = dequantize_veh_health(self.engine_health_q);
        state.body_health = dequantize_veh_health(self.body_health_q);
        state.engine_on = self.engine_on;
        state.siren_on = self.siren_on;
        state.flags = self.flags;
    }
}

fn quantize_veh_health(health: f32) -> Result<i16, DeltaError> {
    if !health.is_finite() {
        return Err(DeltaError::NonFiniteFloat);
    }
    let scaled = (f64::from(health) * f64::from(VEH_HEALTH_SCALE)).round();
    Ok(scaled.clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16)
}

fn dequantize_veh_health(q: i16) -> f32 {
    f32::from(q) / VEH_HEALTH_SCALE
}

/// Wire representation of a single keyframe or delta update for one entity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompressedEntityDelta {
    pub net_id: NetId,
    pub owner_epoch: u32,
    pub seq: u32,
    pub baseline_seq: u32,
    pub entity_kind: EntityKind,
    pub mask: u16,
    pub payload: Vec<u8>,
}

impl CompressedEntityDelta {
    /// Returns `true` if bit `0` (`FULL_KEYFRAME`) is set.
    pub fn is_keyframe(&self) -> bool {
        (self.mask & ped_mask::FULL_KEYFRAME) != 0
    }

    /// Returns `true` when no fields changed relative to the baseline.
    pub fn is_empty_delta(&self) -> bool {
        self.mask == 0 && self.payload.is_empty()
    }
}

/// Encodes a [`QuantizedPedSnapshot`] as either a full keyframe (`baseline == None`)
/// or a compact delta against `baseline`.
pub fn encode_ped_delta(
    net_id: NetId,
    owner_epoch: u32,
    seq: u32,
    current: &QuantizedPedSnapshot,
    baseline: Option<(u32, &QuantizedPedSnapshot)>,
) -> CompressedEntityDelta {
    let mut payload = Vec::with_capacity(48);
    let mut mask: u16 = 0;

    let baseline_seq = match baseline {
        None => {
            mask = ped_mask::FULL_KEYFRAME
                | ped_mask::POS
                | ped_mask::VEL
                | ped_mask::HEADING
                | ped_mask::HEALTH
                | ped_mask::WEAPON
                | ped_mask::AIM
                | ped_mask::SEAT
                | ped_mask::FLAGS;
            write_pos_abs(&mut payload, current.pos);
            write_vel(&mut payload, current.vel);
            payload.extend_from_slice(&current.heading.to_le_bytes());
            payload.extend_from_slice(&current.health.to_le_bytes());
            payload.extend_from_slice(&current.weapon_hash.to_le_bytes());
            write_ped_aim(&mut payload, current);
            write_ped_seat(&mut payload, current.in_vehicle);
            payload.extend_from_slice(&current.flags.to_le_bytes());
            0
        }
        Some((base_seq, base)) => {
            let effective_pos = suppress_idle_pos_delta(base.pos, current.pos);
            if effective_pos != base.pos {
                mask |= ped_mask::POS;
                if let Some(rel) = effective_pos.delta_from(base.pos) {
                    write_pos_rel(&mut payload, rel);
                } else {
                    mask |= ped_mask::POS_ABS;
                    write_pos_abs(&mut payload, effective_pos);
                }
            }
            if current.vel != base.vel {
                mask |= ped_mask::VEL;
                write_vel(&mut payload, current.vel);
            }
            if current.heading != base.heading {
                mask |= ped_mask::HEADING;
                payload.extend_from_slice(&current.heading.to_le_bytes());
            }
            if current.health != base.health {
                mask |= ped_mask::HEALTH;
                payload.extend_from_slice(&current.health.to_le_bytes());
            }
            if current.weapon_hash != base.weapon_hash {
                mask |= ped_mask::WEAPON;
                payload.extend_from_slice(&current.weapon_hash.to_le_bytes());
            }
            if (current.is_aiming, current.is_shooting, current.aim_target)
                != (base.is_aiming, base.is_shooting, base.aim_target)
            {
                mask |= ped_mask::AIM;
                write_ped_aim(&mut payload, current);
            }
            if current.in_vehicle != base.in_vehicle {
                mask |= ped_mask::SEAT;
                write_ped_seat(&mut payload, current.in_vehicle);
            }
            if current.flags != base.flags {
                mask |= ped_mask::FLAGS;
                payload.extend_from_slice(&current.flags.to_le_bytes());
            }
            base_seq
        }
    };

    CompressedEntityDelta {
        net_id,
        owner_epoch,
        seq,
        baseline_seq,
        entity_kind: EntityKind::Ped,
        mask,
        payload,
    }
}

/// Decodes a [`CompressedEntityDelta`] for a ped against an optional baseline snapshot.
pub fn decode_ped_delta(
    delta: &CompressedEntityDelta,
    baseline: Option<&QuantizedPedSnapshot>,
) -> Result<QuantizedPedSnapshot, DeltaError> {
    if delta.entity_kind != EntityKind::Ped {
        return Err(DeltaError::EntityKindMismatch {
            expected: EntityKind::Ped,
            actual: delta.entity_kind,
        });
    }
    if (delta.mask & !ped_mask::ALL_KNOWN) != 0 {
        return Err(DeltaError::UnknownMaskBits { mask: delta.mask });
    }
    if (delta.mask & ped_mask::POS_ABS) != 0 && (delta.mask & ped_mask::POS) == 0 {
        return Err(DeltaError::InvalidField("POS_ABS set without POS"));
    }

    let mut reader = PayloadReader::new(&delta.payload);
    let is_keyframe = delta.is_keyframe();

    let mut out = if is_keyframe {
        let pos = read_pos_abs(&mut reader)?;
        let vel = read_vel(&mut reader)?;
        let heading = reader.read_u16()?;
        let health = reader.read_u16()?;
        let weapon_hash = reader.read_u32()?;
        let (is_aiming, is_shooting, aim_target) = read_ped_aim(&mut reader)?;
        let in_vehicle = read_ped_seat(&mut reader)?;
        let flags = reader.read_u16()?;
        QuantizedPedSnapshot {
            pos,
            vel,
            heading,
            health,
            weapon_hash,
            is_aiming,
            is_shooting,
            aim_target,
            in_vehicle,
            flags,
        }
    } else {
        let base = baseline.ok_or(DeltaError::MissingBaseline {
            expected: delta.baseline_seq,
        })?;
        let mut snap = base.clone();
        if (delta.mask & ped_mask::POS) != 0 {
            if (delta.mask & ped_mask::POS_ABS) != 0 {
                snap.pos = read_pos_abs(&mut reader)?;
            } else {
                let rel = read_pos_rel(&mut reader)?;
                snap.pos = snap.pos.apply_delta(rel);
            }
        }
        if (delta.mask & ped_mask::VEL) != 0 {
            snap.vel = read_vel(&mut reader)?;
        }
        if (delta.mask & ped_mask::HEADING) != 0 {
            snap.heading = reader.read_u16()?;
        }
        if (delta.mask & ped_mask::HEALTH) != 0 {
            snap.health = reader.read_u16()?;
        }
        if (delta.mask & ped_mask::WEAPON) != 0 {
            snap.weapon_hash = reader.read_u32()?;
        }
        if (delta.mask & ped_mask::AIM) != 0 {
            let (is_aiming, is_shooting, aim_target) = read_ped_aim(&mut reader)?;
            snap.is_aiming = is_aiming;
            snap.is_shooting = is_shooting;
            snap.aim_target = aim_target;
        }
        if (delta.mask & ped_mask::SEAT) != 0 {
            snap.in_vehicle = read_ped_seat(&mut reader)?;
        }
        if (delta.mask & ped_mask::FLAGS) != 0 {
            snap.flags = reader.read_u16()?;
        }
        snap
    };

    reader.finish()?;
    // Keep clippy happy when `out` is moved directly.
    let _ = &mut out;
    Ok(out)
}

/// Encodes a [`QuantizedVehSnapshot`] as either a full keyframe (`baseline == None`)
/// or a compact delta against `baseline`.
pub fn encode_veh_delta(
    net_id: NetId,
    owner_epoch: u32,
    seq: u32,
    current: &QuantizedVehSnapshot,
    baseline: Option<(u32, &QuantizedVehSnapshot)>,
) -> CompressedEntityDelta {
    let mut payload = Vec::with_capacity(40);
    let mut mask: u16 = 0;

    let baseline_seq = match baseline {
        None => {
            mask = veh_mask::FULL_KEYFRAME
                | veh_mask::POS
                | veh_mask::VEL
                | veh_mask::ROT
                | veh_mask::HEADING
                | veh_mask::STEERING
                | veh_mask::VITALS;
            write_pos_abs(&mut payload, current.pos);
            write_vel(&mut payload, current.vel);
            write_rot(&mut payload, current.rot);
            payload.extend_from_slice(&current.heading.to_le_bytes());
            payload.push(current.steering as u8);
            write_veh_vitals(&mut payload, current);
            0
        }
        Some((base_seq, base)) => {
            let effective_pos = suppress_idle_pos_delta(base.pos, current.pos);
            if effective_pos != base.pos {
                mask |= veh_mask::POS;
                if let Some(rel) = effective_pos.delta_from(base.pos) {
                    write_pos_rel(&mut payload, rel);
                } else {
                    mask |= veh_mask::POS_ABS;
                    write_pos_abs(&mut payload, effective_pos);
                }
            }
            if current.vel != base.vel {
                mask |= veh_mask::VEL;
                write_vel(&mut payload, current.vel);
            }
            if current.rot != base.rot {
                mask |= veh_mask::ROT;
                write_rot(&mut payload, current.rot);
            }
            if current.heading != base.heading {
                mask |= veh_mask::HEADING;
                payload.extend_from_slice(&current.heading.to_le_bytes());
            }
            if current.steering != base.steering {
                mask |= veh_mask::STEERING;
                payload.push(current.steering as u8);
            }
            if (
                current.engine_health_q,
                current.body_health_q,
                current.engine_on,
                current.siren_on,
                current.flags,
            ) != (
                base.engine_health_q,
                base.body_health_q,
                base.engine_on,
                base.siren_on,
                base.flags,
            ) {
                mask |= veh_mask::VITALS;
                write_veh_vitals(&mut payload, current);
            }
            base_seq
        }
    };

    CompressedEntityDelta {
        net_id,
        owner_epoch,
        seq,
        baseline_seq,
        entity_kind: EntityKind::Vehicle,
        mask,
        payload,
    }
}

/// Decodes a [`CompressedEntityDelta`] for a vehicle against an optional baseline snapshot.
pub fn decode_veh_delta(
    delta: &CompressedEntityDelta,
    baseline: Option<&QuantizedVehSnapshot>,
) -> Result<QuantizedVehSnapshot, DeltaError> {
    if delta.entity_kind != EntityKind::Vehicle {
        return Err(DeltaError::EntityKindMismatch {
            expected: EntityKind::Vehicle,
            actual: delta.entity_kind,
        });
    }
    if (delta.mask & !veh_mask::ALL_KNOWN) != 0 {
        return Err(DeltaError::UnknownMaskBits { mask: delta.mask });
    }
    if (delta.mask & veh_mask::POS_ABS) != 0 && (delta.mask & veh_mask::POS) == 0 {
        return Err(DeltaError::InvalidField("POS_ABS set without POS"));
    }

    let mut reader = PayloadReader::new(&delta.payload);
    let is_keyframe = delta.is_keyframe();

    let out = if is_keyframe {
        let pos = read_pos_abs(&mut reader)?;
        let vel = read_vel(&mut reader)?;
        let rot = read_rot(&mut reader)?;
        let heading = reader.read_u16()?;
        let steering = reader.read_i8()?;
        let (engine_health_q, body_health_q, engine_on, siren_on, flags) =
            read_veh_vitals(&mut reader)?;
        QuantizedVehSnapshot {
            pos,
            vel,
            rot,
            heading,
            steering,
            engine_health_q,
            body_health_q,
            engine_on,
            siren_on,
            flags,
        }
    } else {
        let base = baseline.ok_or(DeltaError::MissingBaseline {
            expected: delta.baseline_seq,
        })?;
        let mut snap = base.clone();
        if (delta.mask & veh_mask::POS) != 0 {
            if (delta.mask & veh_mask::POS_ABS) != 0 {
                snap.pos = read_pos_abs(&mut reader)?;
            } else {
                let rel = read_pos_rel(&mut reader)?;
                snap.pos = snap.pos.apply_delta(rel);
            }
        }
        if (delta.mask & veh_mask::VEL) != 0 {
            snap.vel = read_vel(&mut reader)?;
        }
        if (delta.mask & veh_mask::ROT) != 0 {
            snap.rot = read_rot(&mut reader)?;
        }
        if (delta.mask & veh_mask::HEADING) != 0 {
            snap.heading = reader.read_u16()?;
        }
        if (delta.mask & veh_mask::STEERING) != 0 {
            snap.steering = reader.read_i8()?;
        }
        if (delta.mask & veh_mask::VITALS) != 0 {
            let (engine_health_q, body_health_q, engine_on, siren_on, flags) =
                read_veh_vitals(&mut reader)?;
            snap.engine_health_q = engine_health_q;
            snap.body_health_q = body_health_q;
            snap.engine_on = engine_on;
            snap.siren_on = siren_on;
            snap.flags = flags;
        }
        snap
    };

    reader.finish()?;
    Ok(out)
}

/// Fixed-capacity (`32`) ring buffer storing recent snapshots and the active keyframe anchor
/// (refreshed every [`KEYFRAME_INTERVAL`] = `20` ticks).
#[derive(Debug, Clone)]
pub struct DeltaHistory<T> {
    slots: Vec<Option<(u32, T)>>,
    current_keyframe: Option<(u32, T)>,
    last_seq: Option<u32>,
}

impl<T: Clone> Default for DeltaHistory<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone> DeltaHistory<T> {
    /// Creates an empty history with capacity [`DELTA_HISTORY_CAPACITY`] (`32`).
    pub fn new() -> Self {
        Self {
            slots: vec![None; DELTA_HISTORY_CAPACITY],
            current_keyframe: None,
            last_seq: None,
        }
    }

    /// Returns `true` if `seq` should be encoded as a `FULL_KEYFRAME`
    /// (either no keyframe exists yet, or at least [`KEYFRAME_INTERVAL`] ticks have elapsed).
    pub fn should_emit_keyframe(&self, seq: u32) -> bool {
        match &self.current_keyframe {
            None => true,
            Some((kf_seq, _)) => seq <= *kf_seq || seq.wrapping_sub(*kf_seq) >= KEYFRAME_INTERVAL,
        }
    }

    /// Records a snapshot at `seq`. When `is_keyframe` is `true`, updates the anchored keyframe.
    pub fn record(&mut self, seq: u32, snapshot: T, is_keyframe: bool) {
        let idx = (seq as usize) % DELTA_HISTORY_CAPACITY;
        if let Some(slot) = self.slots.get_mut(idx) {
            *slot = Some((seq, snapshot.clone()));
        }
        if is_keyframe {
            self.current_keyframe = Some((seq, snapshot));
        }
        self.last_seq = Some(seq);
    }

    /// Looks up the snapshot recorded at `seq`, checking the active keyframe anchor first.
    pub fn get(&self, seq: u32) -> Option<&T> {
        if let Some((kf_seq, ref snap)) = self.current_keyframe
            && kf_seq == seq
        {
            return Some(snap);
        }
        let idx = (seq as usize) % DELTA_HISTORY_CAPACITY;
        self.slots
            .get(idx)
            .and_then(|slot| slot.as_ref())
            .and_then(|(s, snap)| (*s == seq).then_some(snap))
    }

    /// Returns the active keyframe `(seq, snapshot)` used as the baseline for deltas in the current window.
    pub fn current_keyframe(&self) -> Option<(u32, &T)> {
        self.current_keyframe
            .as_ref()
            .map(|(seq, snap)| (*seq, snap))
    }

    /// Returns the most recently recorded sequence number, if any.
    pub fn last_seq(&self) -> Option<u32> {
        self.last_seq
    }

    /// Clears all retained snapshots and resets the keyframe anchor.
    pub fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
        self.current_keyframe = None;
        self.last_seq = None;
    }
}

fn write_pos_abs(out: &mut Vec<u8>, pos: QuantizedPos) {
    out.extend_from_slice(&pos.x.to_le_bytes());
    out.extend_from_slice(&pos.y.to_le_bytes());
    out.extend_from_slice(&pos.z.to_le_bytes());
}

fn write_pos_rel(out: &mut Vec<u8>, delta: [i16; 3]) {
    out.extend_from_slice(&delta[0].to_le_bytes());
    out.extend_from_slice(&delta[1].to_le_bytes());
    out.extend_from_slice(&delta[2].to_le_bytes());
}

fn write_vel(out: &mut Vec<u8>, vel: QuantizedVel) {
    out.extend_from_slice(&vel.x.to_le_bytes());
    out.extend_from_slice(&vel.y.to_le_bytes());
    out.extend_from_slice(&vel.z.to_le_bytes());
}

fn write_rot(out: &mut Vec<u8>, rot: QuantizedRot3) {
    out.extend_from_slice(&rot.x.to_le_bytes());
    out.extend_from_slice(&rot.y.to_le_bytes());
    out.extend_from_slice(&rot.z.to_le_bytes());
}

fn write_ped_aim(out: &mut Vec<u8>, snap: &QuantizedPedSnapshot) {
    let mut flags = 0u8;
    if snap.is_aiming {
        flags |= AIM_FLAG_IS_AIMING;
    }
    if snap.is_shooting {
        flags |= AIM_FLAG_IS_SHOOTING;
    }
    if snap.aim_target.is_some() {
        flags |= AIM_FLAG_HAS_TARGET;
    }
    out.push(flags);
    if let Some(target) = snap.aim_target {
        write_pos_abs(out, target);
    }
}

fn write_ped_seat(out: &mut Vec<u8>, seat: Option<PedVehicleSeat>) {
    match seat {
        None => out.push(0),
        Some(s) => {
            out.push(1);
            out.extend_from_slice(&s.vehicle_net_id.to_le_bytes());
            out.push(s.seat_index as u8);
        }
    }
}

fn write_veh_vitals(out: &mut Vec<u8>, snap: &QuantizedVehSnapshot) {
    let mut vital_bits = 0u8;
    if snap.engine_on {
        vital_bits |= VEH_VITAL_ENGINE_ON;
    }
    if snap.siren_on {
        vital_bits |= VEH_VITAL_SIREN_ON;
    }
    out.extend_from_slice(&snap.engine_health_q.to_le_bytes());
    out.extend_from_slice(&snap.body_health_q.to_le_bytes());
    out.push(vital_bits);
    out.extend_from_slice(&snap.flags.to_le_bytes());
}

fn read_pos_abs(r: &mut PayloadReader<'_>) -> Result<QuantizedPos, DeltaError> {
    Ok(QuantizedPos {
        x: r.read_i32()?,
        y: r.read_i32()?,
        z: r.read_i32()?,
    })
}

fn read_pos_rel(r: &mut PayloadReader<'_>) -> Result<[i16; 3], DeltaError> {
    Ok([r.read_i16()?, r.read_i16()?, r.read_i16()?])
}

fn read_vel(r: &mut PayloadReader<'_>) -> Result<QuantizedVel, DeltaError> {
    Ok(QuantizedVel {
        x: r.read_i16()?,
        y: r.read_i16()?,
        z: r.read_i16()?,
    })
}

fn read_rot(r: &mut PayloadReader<'_>) -> Result<QuantizedRot3, DeltaError> {
    Ok(QuantizedRot3 {
        x: r.read_i16()?,
        y: r.read_i16()?,
        z: r.read_i16()?,
    })
}

fn read_ped_aim(
    r: &mut PayloadReader<'_>,
) -> Result<(bool, bool, Option<QuantizedPos>), DeltaError> {
    let flags = r.read_u8()?;
    if (flags & !AIM_FLAG_KNOWN) != 0 {
        return Err(DeltaError::InvalidField("unknown ped aim flag bits"));
    }
    let is_aiming = (flags & AIM_FLAG_IS_AIMING) != 0;
    let is_shooting = (flags & AIM_FLAG_IS_SHOOTING) != 0;
    let aim_target = if (flags & AIM_FLAG_HAS_TARGET) != 0 {
        Some(read_pos_abs(r)?)
    } else {
        None
    };
    Ok((is_aiming, is_shooting, aim_target))
}

fn read_ped_seat(r: &mut PayloadReader<'_>) -> Result<Option<PedVehicleSeat>, DeltaError> {
    match r.read_u8()? {
        0 => Ok(None),
        1 => {
            let vehicle_net_id = r.read_u32()?;
            let seat_index = r.read_i8()?;
            Ok(Some(PedVehicleSeat {
                vehicle_net_id,
                seat_index,
            }))
        }
        _ => Err(DeltaError::InvalidField("invalid ped seat presence flag")),
    }
}

fn read_veh_vitals(r: &mut PayloadReader<'_>) -> Result<(i16, i16, bool, bool, u16), DeltaError> {
    let engine_health_q = r.read_i16()?;
    let body_health_q = r.read_i16()?;
    let vital_bits = r.read_u8()?;
    if (vital_bits & !VEH_VITAL_KNOWN) != 0 {
        return Err(DeltaError::InvalidField("unknown vehicle vital flag bits"));
    }
    let flags = r.read_u16()?;
    Ok((
        engine_health_q,
        body_health_q,
        (vital_bits & VEH_VITAL_ENGINE_ON) != 0,
        (vital_bits & VEH_VITAL_SIREN_ON) != 0,
        flags,
    ))
}

struct PayloadReader<'a> {
    buf: &'a [u8],
    cursor: usize,
}

impl<'a> PayloadReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, cursor: 0 }
    }

    fn take<const N: usize>(&mut self) -> Result<[u8; N], DeltaError> {
        let remaining = self.buf.len().saturating_sub(self.cursor);
        let slice =
            self.buf
                .get(self.cursor..self.cursor + N)
                .ok_or(DeltaError::TruncatedPayload {
                    needed: N,
                    remaining,
                })?;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        self.cursor += N;
        Ok(out)
    }

    fn read_u8(&mut self) -> Result<u8, DeltaError> {
        Ok(self.take::<1>()?[0])
    }

    fn read_i8(&mut self) -> Result<i8, DeltaError> {
        Ok(self.take::<1>()?[0] as i8)
    }

    fn read_u16(&mut self) -> Result<u16, DeltaError> {
        Ok(u16::from_le_bytes(self.take::<2>()?))
    }

    fn read_i16(&mut self) -> Result<i16, DeltaError> {
        Ok(i16::from_le_bytes(self.take::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32, DeltaError> {
        Ok(u32::from_le_bytes(self.take::<4>()?))
    }

    fn read_i32(&mut self) -> Result<i32, DeltaError> {
        Ok(i32::from_le_bytes(self.take::<4>()?))
    }

    fn finish(self) -> Result<(), DeltaError> {
        let remaining = self.buf.len().saturating_sub(self.cursor);
        if remaining != 0 {
            return Err(DeltaError::TrailingBytes { remaining });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entity::Vec3;

    #[test]
    fn ped_keyframe_and_delta_round_trip() {
        let ped_state_1 = PedState {
            model_hash: 0xABCD_1234_5678_90EF,
            pos: Vec3::new(100.25, -250.5, 31.0),
            vel: Vec3::new(1.5, -0.75, 0.0),
            heading: 135.0,
            health: 100,
            weapon_hash: 0x1B06_D571,
            is_aiming: true,
            is_shooting: false,
            aim_target: Some(Vec3::new(115.0, -240.0, 32.0)),
            in_vehicle: None,
            flags: 0x0005,
            ..Default::default()
        };
        let snap1 = QuantizedPedSnapshot::from_state(&ped_state_1).unwrap();

        // Full keyframe (no baseline needed).
        let kf = encode_ped_delta(42, 3, 1, &snap1, None);
        assert!(kf.is_keyframe());
        assert_eq!(kf.baseline_seq, 0);
        let decoded1 = decode_ped_delta(&kf, None).unwrap();
        assert_eq!(decoded1, snap1);

        // Incremental delta: ped moves 3.5 m and takes damage, everything else unchanged.
        let mut ped_state_2 = ped_state_1.clone();
        ped_state_2.pos = Vec3::new(103.75, -250.5, 31.0);
        ped_state_2.health = 72;
        let snap2 = QuantizedPedSnapshot::from_state(&ped_state_2).unwrap();

        let delta = encode_ped_delta(42, 3, 2, &snap2, Some((1, &snap1)));
        assert!(!delta.is_keyframe());
        assert_eq!(delta.baseline_seq, 1);
        assert_eq!(delta.mask, ped_mask::POS | ped_mask::HEALTH);
        // 6 bytes relative pos + 2 bytes health = 8 bytes!
        assert_eq!(delta.payload.len(), 8);

        let decoded2 = decode_ped_delta(&delta, Some(&decoded1)).unwrap();
        assert_eq!(decoded2, snap2);

        // Applying back to PedState preserves spawn metadata like model_hash.
        let mut applied = PedState {
            model_hash: ped_state_1.model_hash,
            ..Default::default()
        };
        decoded2.apply_to_state(&mut applied);
        assert_eq!(applied.model_hash, ped_state_1.model_hash);
        assert!((applied.pos.x - 103.75).abs() < 0.01);
        assert_eq!(applied.health, 72);
    }

    #[test]
    fn veh_keyframe_delta_and_large_teleport_fallback() {
        let veh_1 = VehicleState {
            model_hash: 0x3D45_E1E6_9EC0_9232,
            pos: Vec3::new(-500.0, 1200.0, 20.0),
            vel: Vec3::new(25.0, 10.0, 0.0),
            rot: Vec3::new(2.5, -1.0, 88.0),
            heading: 88.0,
            steering_angle: -18.0,
            engine_health: 950.5,
            body_health: 880.25,
            engine_on: true,
            siren_on: false,
            flags: 0x0010,
            ..Default::default()
        };
        let snap1 = QuantizedVehSnapshot::from_state(&veh_1).unwrap();

        let kf = encode_veh_delta(7, 1, 10, &snap1, None);
        assert!(kf.is_keyframe());
        let decoded1 = decode_veh_delta(&kf, None).unwrap();
        assert_eq!(decoded1, snap1);

        // Small step + steering change.
        let mut veh_2 = veh_1.clone();
        veh_2.pos = Vec3::new(-498.5, 1201.0, 20.0);
        veh_2.steering_angle = 12.0;
        let snap2 = QuantizedVehSnapshot::from_state(&veh_2).unwrap();
        let d2 = encode_veh_delta(7, 1, 11, &snap2, Some((10, &snap1)));
        assert_eq!(d2.mask, veh_mask::POS | veh_mask::STEERING);
        assert_eq!(d2.payload.len(), 7);
        assert_eq!(decode_veh_delta(&d2, Some(&decoded1)).unwrap(), snap2);

        // Large jump (> 256 m) automatically uses POS | POS_ABS (12 bytes).
        let mut veh_3 = veh_1.clone();
        veh_3.pos = Vec3::new(500.0, 1200.0, 20.0);
        let snap3 = QuantizedVehSnapshot::from_state(&veh_3).unwrap();
        let d3 = encode_veh_delta(7, 1, 12, &snap3, Some((10, &snap1)));
        assert_eq!(d3.mask, veh_mask::POS | veh_mask::POS_ABS);
        assert_eq!(d3.payload.len(), 12);
        assert_eq!(decode_veh_delta(&d3, Some(&decoded1)).unwrap(), snap3);
    }

    #[test]
    fn idle_deadzone_produces_empty_delta_for_stationary_entity() {
        let base_state = VehicleState {
            pos: Vec3::new(10.0, 20.0, 30.0),
            vel: Vec3::ZERO,
            ..Default::default()
        };
        let base = QuantizedVehSnapshot::from_state(&base_state).unwrap();

        // Suspension jitter: < 2 grid units (~7.8 mm) and velocity < 0.05 m/s.
        let jitter_state = VehicleState {
            pos: Vec3::new(10.0 + 0.007, 20.0 - 0.007, 30.0),
            vel: Vec3::new(0.01, -0.02, 0.01),
            ..Default::default()
        };
        let jitter = QuantizedVehSnapshot::from_state(&jitter_state).unwrap();
        let delta = encode_veh_delta(1, 1, 2, &jitter, Some((1, &base)));
        assert!(delta.is_empty_delta());
        assert_eq!(delta.mask, 0);
        assert!(delta.payload.is_empty());
        assert_eq!(decode_veh_delta(&delta, Some(&base)).unwrap(), base);
    }

    #[test]
    fn decode_rejects_missing_baseline_and_malformed_payloads() {
        let s1 = QuantizedPedSnapshot::from_state(&PedState::default()).unwrap();
        let mut s2 = s1.clone();
        s2.health = 50;
        let delta = encode_ped_delta(1, 1, 2, &s2, Some((1, &s1)));

        assert_eq!(
            decode_ped_delta(&delta, None),
            Err(DeltaError::MissingBaseline { expected: 1 })
        );

        let mut truncated = delta.clone();
        truncated.payload.pop();
        assert!(matches!(
            decode_ped_delta(&truncated, Some(&s1)),
            Err(DeltaError::TruncatedPayload { .. })
        ));

        let mut trailing = delta.clone();
        trailing.payload.push(0xFF);
        assert_eq!(
            decode_ped_delta(&trailing, Some(&s1)),
            Err(DeltaError::TrailingBytes { remaining: 1 })
        );

        let mut bad_mask = delta.clone();
        bad_mask.mask |= 1 << 15;
        assert_eq!(
            decode_ped_delta(&bad_mask, Some(&s1)),
            Err(DeltaError::UnknownMaskBits {
                mask: bad_mask.mask
            })
        );

        assert_eq!(
            decode_veh_delta(&delta, None),
            Err(DeltaError::EntityKindMismatch {
                expected: EntityKind::Vehicle,
                actual: EntityKind::Ped,
            })
        );

        let bad_state = PedState {
            pos: Vec3::new(f32::NAN, 0.0, 0.0),
            ..Default::default()
        };
        assert_eq!(
            QuantizedPedSnapshot::from_state(&bad_state),
            Err(DeltaError::NonFiniteFloat)
        );
    }

    #[test]
    fn delta_history_enforces_keyframe_interval_and_supports_skipped_ticks() {
        let mut sender_hist = DeltaHistory::<QuantizedPedSnapshot>::new();
        let mut viewer_hist = DeltaHistory::<QuantizedPedSnapshot>::new();

        for seq in 0u32..45 {
            let state = PedState {
                pos: Vec3::new(seq as f32 * 0.5, 0.0, 10.0),
                vel: Vec3::new(10.0, 0.0, 0.0),
                ..Default::default()
            };
            let snap = QuantizedPedSnapshot::from_state(&state).unwrap();
            let emit_kf = sender_hist.should_emit_keyframe(seq);
            assert_eq!(emit_kf, seq % KEYFRAME_INTERVAL == 0, "seq={seq}");

            let delta = if emit_kf {
                encode_ped_delta(99, 1, seq, &snap, None)
            } else {
                encode_ped_delta(99, 1, seq, &snap, sender_hist.current_keyframe())
            };
            sender_hist.record(seq, snap.clone(), emit_kf);

            // Simulate a 4 Hz viewer receiving keyframes plus every 5th tick only.
            if emit_kf || seq % 5 == 0 {
                let base = if delta.is_keyframe() {
                    None
                } else {
                    viewer_hist.get(delta.baseline_seq)
                };
                let decoded = decode_ped_delta(&delta, base).unwrap();
                assert_eq!(decoded, snap);
                viewer_hist.record(seq, decoded, delta.is_keyframe());
            }
        }

        // Old non-keyframe slot outside capacity 32 was evicted, while recent slots exist.
        assert!(sender_hist.get(1).is_none());
        assert!(sender_hist.get(44).is_some());
        assert_eq!(sender_hist.current_keyframe().map(|(s, _)| s), Some(40));
    }
}
